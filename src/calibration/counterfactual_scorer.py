"""
CounterfactualConsistencyScorer — Component 5 of behavioral fidelity.

Purpose: validate that the simulator respects causal ordering correctly.
A well-calibrated simulator should produce consistent counterfactuals:
"if I boost clarity at node X by +2, does the drop-off at X decrease AND
does downstream engagement improve proportionally?"

If clarity boost at X only helps X but has no downstream effect, the cascade
logic is broken.  If a drop-off reduction at a mid-funnel node produces MORE
completions at the terminal node, the causal chain is intact.

Scoring methodology:
  1. Take the current journey_results (baseline).
  2. Identify the worst-performing node N* (highest drop-off rate).
  3. Apply a synthetic +2.0 clarity offset boost at N* → rerun sim (async).
  4. Measure the counterfactual effect:
       - Drop-off delta at N*: should decrease (directional correctness)
       - Downstream completion delta: should increase proportionally
  5. Score = 0.5 × I(direction_correct) + 0.5 × magnitude_score
       where direction_correct = 1 if both conditions satisfied,
       and magnitude_score = min(1, downstream_Δ / expected_Δ)

This is a "causal plausibility" test — we don't require exact magnitudes,
only directional consistency.

The score is Component 5 of BehavioralFidelityScorer.  We add a 10% weight
allocated from the existing 4 components (hold-out shrinks from 15% to 10%,
and the 5% gap goes to counterfactual).

API:
    scorer = CounterfactualConsistencyScorer()
    result = await scorer.score(
        simulation_orchestrator=orch,
        dag_flow=dag_flow,
        target_group=tg,
        num_personas=10,
        current_params=params,
        simulated_metrics=sim_metrics,
        product_domain="fintech",
        country="IN",
    )
    # result.consistency_score ∈ [0, 1]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Boost applied to the worst-performing node for the counterfactual test
_CLARITY_BOOST = 2.0
_TRUST_BOOST = 1.5

# Minimum drop-off rate at the target node to bother testing
_MIN_DROP_OFF_FOR_TEST = 20.0  # %

# How much downstream completion should improve per pp of drop-off reduction
# A reasonable causal expectation: each pp reduction in a mid-funnel drop → ~0.5pp more completions
_EXPECTED_DOWNSTREAM_RATIO = 0.4


@dataclass
class CounterfactualResult:
    """Result of one counterfactual ablation test."""
    target_node: str
    baseline_drop_off_pct: float
    counterfactual_drop_off_pct: float
    drop_off_delta_pct: float          # baseline - counterfactual (positive = improved)

    baseline_completion_pct: float
    counterfactual_completion_pct: float
    completion_delta_pct: float        # counterfactual - baseline (positive = improved)

    direction_correct: bool            # True if drop-off decreased AND completion increased
    magnitude_score: float             # 0-1: how close to expected downstream ratio
    consistency_score: float           # composite: 0.5 × direction + 0.5 × magnitude

    num_journeys: int = 0
    error: Optional[str] = None


@dataclass
class CounterfactualReport:
    overall_consistency_score: float    # mean across tested nodes
    results: List[CounterfactualResult] = field(default_factory=list)
    n_tested: int = 0
    narrative: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_consistency_score": round(self.overall_consistency_score, 4),
            "n_tested": self.n_tested,
            "narrative": self.narrative,
            "results": [
                {
                    "target_node": r.target_node,
                    "baseline_drop_off_pct": round(r.baseline_drop_off_pct, 1),
                    "counterfactual_drop_off_pct": round(r.counterfactual_drop_off_pct, 1),
                    "drop_off_delta_pct": round(r.drop_off_delta_pct, 1),
                    "baseline_completion_pct": round(r.baseline_completion_pct, 1),
                    "counterfactual_completion_pct": round(r.counterfactual_completion_pct, 1),
                    "completion_delta_pct": round(r.completion_delta_pct, 1),
                    "direction_correct": r.direction_correct,
                    "magnitude_score": round(r.magnitude_score, 3),
                    "consistency_score": round(r.consistency_score, 3),
                    "error": r.error,
                }
                for r in self.results
            ],
        }


class CounterfactualConsistencyScorer:
    """
    Validates causal propagation correctness via synthetic offset ablation.

    Runs a mini-simulation with a synthetic +2 clarity boost at the
    worst-performing node, then checks whether:
      1. Drop-off at that node decreases (directional causal response)
      2. Terminal completion rate increases proportionally (cascade intact)

    Designed to be called once per calibration run, NOT on every iteration —
    it requires an additional simulation pass (expensive).  Call after
    convergence, not inside the loop.
    """

    async def score(
        self,
        simulation_orchestrator,
        dag_flow,
        target_group: str,
        num_personas: int,
        current_params,
        simulated_metrics: Dict[str, Any],
        product_domain: str = "fintech",
        country: str = "IN",
    ) -> CounterfactualReport:
        """
        Run counterfactual test and return a CounterfactualReport.

        Identifies the top 1 worst-performing node (highest simulated drop-off
        above threshold), applies +2 clarity boost, re-simulates with reduced
        persona count (10 min), then computes directional consistency.
        """
        # Find worst-performing node above drop-off threshold
        target_node = self._find_target_node(simulated_metrics)
        if target_node is None:
            return CounterfactualReport(
                overall_consistency_score=0.0,
                narrative="No node with sufficient drop-off rate found for counterfactual test.",
            )

        baseline_drop = simulated_metrics[target_node].drop_off_rate_pct
        baseline_completion = self._compute_completion_rate(simulated_metrics)

        # Build counterfactual params with clarity + trust boost at target node
        cf_params = current_params.model_copy(deep=True)
        node_offsets = dict(cf_params.scoring_anchor_offsets.get(target_node, {}))
        node_offsets["clarity_offset"] = node_offsets.get("clarity_offset", 0.0) + _CLARITY_BOOST
        node_offsets["trust_offset"]   = node_offsets.get("trust_offset", 0.0) + _TRUST_BOOST
        cf_params.scoring_anchor_offsets[target_node] = node_offsets

        # Run counterfactual simulation (smaller N for speed)
        cf_num_personas = max(10, min(num_personas, 20))
        try:
            cf_results = await simulation_orchestrator.run(
                dag_flow=dag_flow,
                target_group=target_group,
                num_personas=cf_num_personas,
                product_domain=product_domain,
                country=country,
                calibration_params=cf_params.model_dump(),
            )
        except Exception as e:
            logger.warning("Counterfactual simulation failed: %s", e)
            return CounterfactualReport(
                overall_consistency_score=0.0,
                narrative=f"Counterfactual simulation failed: {e}",
            )

        # Extract metrics from counterfactual run
        from src.calibration.metrics_extractor import SimulatedMetricsExtractor
        cf_extractor = SimulatedMetricsExtractor()
        journey_results = cf_results if isinstance(cf_results, list) else cf_results.get("journey_results", [])
        cf_metrics = cf_extractor.extract(journey_results)

        cf_drop = cf_metrics.get(target_node, None)
        if cf_drop is None:
            return CounterfactualReport(
                overall_consistency_score=0.0,
                narrative=f"Target node '{target_node}' not visited in counterfactual run.",
            )

        cf_drop_pct = cf_drop.drop_off_rate_pct
        cf_completion = self._compute_completion_rate(cf_metrics)

        drop_delta = baseline_drop - cf_drop_pct      # positive = improved
        completion_delta = cf_completion - baseline_completion  # positive = improved

        direction_correct = (drop_delta > 0) and (completion_delta >= 0)

        # Magnitude score: how close is the downstream improvement to expectation?
        if drop_delta > 0:
            expected_completion_delta = drop_delta * _EXPECTED_DOWNSTREAM_RATIO
            magnitude_score = min(1.0, completion_delta / max(expected_completion_delta, 0.5))
            magnitude_score = max(0.0, magnitude_score)
        else:
            magnitude_score = 0.0

        consistency_score = 0.5 * float(direction_correct) + 0.5 * magnitude_score

        result = CounterfactualResult(
            target_node=target_node,
            baseline_drop_off_pct=round(baseline_drop, 1),
            counterfactual_drop_off_pct=round(cf_drop_pct, 1),
            drop_off_delta_pct=round(drop_delta, 1),
            baseline_completion_pct=round(baseline_completion, 1),
            counterfactual_completion_pct=round(cf_completion, 1),
            completion_delta_pct=round(completion_delta, 1),
            direction_correct=direction_correct,
            magnitude_score=round(magnitude_score, 3),
            consistency_score=round(consistency_score, 3),
            num_journeys=len(journey_results),
        )

        narrative = self._build_narrative(result)

        logger.info(
            "Counterfactual consistency: node=%s baseline_drop=%.1f%% cf_drop=%.1f%% "
            "direction=%s magnitude=%.2f score=%.2f",
            target_node, baseline_drop, cf_drop_pct,
            "OK" if direction_correct else "FAIL",
            magnitude_score, consistency_score,
        )

        return CounterfactualReport(
            overall_consistency_score=round(consistency_score, 4),
            results=[result],
            n_tested=1,
            narrative=narrative,
        )

    def _find_target_node(self, simulated_metrics: Dict[str, Any]) -> Optional[str]:
        """Find the worst-performing non-terminal node above the test threshold."""
        candidates = [
            (nid, m.drop_off_rate_pct)
            for nid, m in simulated_metrics.items()
            if hasattr(m, "drop_off_rate_pct") and m.drop_off_rate_pct >= _MIN_DROP_OFF_FOR_TEST
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda x: x[1])[0]

    def _compute_completion_rate(self, metrics: Dict[str, Any]) -> float:
        """Approximate completion rate: fraction of personas that reached terminal nodes."""
        if not metrics:
            return 0.0
        # Use the node with the lowest reached count as proxy for terminal
        min_reached = min(
            (m.sample_size for m in metrics.values() if hasattr(m, "sample_size") and m.sample_size > 0),
            default=0,
        )
        max_reached = max(
            (m.sample_size for m in metrics.values() if hasattr(m, "sample_size")),
            default=1,
        )
        if max_reached == 0:
            return 0.0
        return min_reached / max_reached * 100.0

    def _build_narrative(self, r: CounterfactualResult) -> str:
        parts = [
            f"Counterfactual test: +{_CLARITY_BOOST} clarity / +{_TRUST_BOOST} trust boost at '{r.target_node}'."
        ]
        if r.direction_correct:
            parts.append(
                f"Causal response CORRECT: drop-off reduced by {r.drop_off_delta_pct:.1f}pp, "
                f"completion increased by {r.completion_delta_pct:.1f}pp. "
                f"Cascade propagation intact."
            )
        else:
            parts.append(
                f"Causal response INCORRECT: drop-off Δ={r.drop_off_delta_pct:.1f}pp, "
                f"completion Δ={r.completion_delta_pct:.1f}pp. "
                f"Cascade propagation may be broken — upstream fix not reflected downstream."
            )
        parts.append(f"Consistency score: {r.consistency_score:.0%}.")
        return " ".join(parts)


# Singleton
counterfactual_scorer = CounterfactualConsistencyScorer()
