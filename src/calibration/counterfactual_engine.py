"""
CounterfactualEngine — answers "what if you fix this screen?"

For each calibrated node with a meaningful offset, it:
  1. Zeros that node's scoring_anchor_offsets and emotion_context_hint
     (equivalent to: this screen's friction is now resolved)
  2. Runs a simulation with the patched params
  3. Computes the drop-off delta vs the baseline
  4. Projects the completion rate lift across the full funnel

The engine never modifies real CalibrationParams — it works on deep copies.

Output per node:
  {
    "node_id": "registration_intro",
    "current_drop_off_pct": 33.0,
    "predicted_drop_off_pct": 14.0,
    "drop_off_lift_pp": 19.0,          # percentage points recovered at this node
    "completion_rate_current": 40.0,
    "completion_rate_predicted": 51.0,
    "completion_lift_pp": 11.0,
    "confidence": "high",
    "is_structural_gap": False,
    "recommendation": "Show indicative premium before asking for personal details."
  }

Usage:
  engine = CounterfactualEngine(simulation_orchestrator)
  report = await engine.run(dag_config_path, dag_flow, target_group, num_personas)
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Minimum absolute offset magnitude to bother running a counterfactual.
# Offsets smaller than this have negligible effect — skip them.
_MIN_OFFSET_MAGNITUDE = 0.15

# Fraction of drop-off reduction expected to translate to completion lift.
# Not every recovered drop-off reaches the terminal node — some will drop later.
# Conservative estimate: 60% of recovered users complete the flow.
_FUNNEL_PROPAGATION = 0.60


class CounterfactualEngine:

    def __init__(self, simulation_orchestrator):
        self._orch = simulation_orchestrator

    async def run(
        self,
        dag_config_path: str,
        dag_flow,
        target_group: str,
        num_personas: int,
        baseline_journey_results: List[Dict[str, Any]],
        baseline_completion_pct: float,
        calibration_params,          # CalibrationParams object
        structural_gap_ids: Optional[List[str]] = None,
    ) -> "CounterfactualReport":
        """
        Run counterfactual simulations for all calibrated nodes.

        baseline_journey_results: the already-completed simulation run
            (we extract per-node drop-off rates from this rather than re-running)
        """
        from src.calibration.metrics_extractor import SimulatedMetricsExtractor
        extractor = SimulatedMetricsExtractor()

        baseline_metrics = extractor.extract(baseline_journey_results)
        gaps = set(structural_gap_ids or [])

        node_results: List[Dict[str, Any]] = []

        for node_id, offsets in calibration_params.scoring_anchor_offsets.items():
            # Check if this offset is large enough to matter
            max_offset = max(abs(v) for v in offsets.values())
            if max_offset < _MIN_OFFSET_MAGNITUDE:
                continue

            is_gap = node_id in gaps
            current_drop = (
                baseline_metrics[node_id].drop_off_rate_pct
                if node_id in baseline_metrics else 0.0
            )

            if is_gap:
                # Structural gap: can't simulate counterfactual — estimate only
                node_results.append(self._estimate_gap_counterfactual(
                    node_id, current_drop, offsets, baseline_completion_pct,
                    calibration_params
                ))
                continue

            # Run a real counterfactual simulation with this node's offset zeroed
            patched_params = self._zero_node(calibration_params, node_id)
            cf_journeys = await self._run_sim(
                dag_flow, target_group, num_personas, patched_params
            )
            cf_metrics = extractor.extract(cf_journeys)

            cf_drop = (
                cf_metrics[node_id].drop_off_rate_pct
                if node_id in cf_metrics else current_drop
            )
            cf_completions = sum(1 for jr in cf_journeys if jr.get("completed_flow"))
            cf_completion_pct = (cf_completions / len(cf_journeys) * 100.0) if cf_journeys else baseline_completion_pct

            drop_lift = current_drop - cf_drop
            completion_lift = cf_completion_pct - baseline_completion_pct

            recommendation = self._recommend(node_id, offsets, calibration_params)

            node_results.append({
                "node_id": node_id,
                "current_drop_off_pct": round(current_drop, 1),
                "predicted_drop_off_pct": round(cf_drop, 1),
                "drop_off_lift_pp": round(drop_lift, 1),
                "completion_rate_current": round(baseline_completion_pct, 1),
                "completion_rate_predicted": round(cf_completion_pct, 1),
                "completion_lift_pp": round(completion_lift, 1),
                "confidence": "high" if max_offset >= 0.5 else "moderate",
                "is_structural_gap": False,
                "recommendation": recommendation,
                "offset_magnitude": round(max_offset, 2),
            })

        # Sort by completion lift descending — biggest wins first
        node_results.sort(key=lambda x: x.get("completion_lift_pp", 0), reverse=True)

        # Combined lift: if ALL issues fixed (independent assumption — optimistic)
        combined_completion = self._combined_lift(baseline_completion_pct, node_results)

        return CounterfactualReport(
            baseline_completion_pct=round(baseline_completion_pct, 1),
            max_achievable_completion_pct=round(combined_completion, 1),
            max_lift_pp=round(combined_completion - baseline_completion_pct, 1),
            node_counterfactuals=node_results,
            priority_order=[r["node_id"] for r in node_results],
        )

    def _zero_node(self, params, node_id: str):
        """Return a deep copy of CalibrationParams with node_id's offsets zeroed."""
        patched = params.model_copy(deep=True)
        patched.scoring_anchor_offsets.pop(node_id, None)
        patched.emotion_context_hints.pop(node_id, None)
        return patched

    async def _run_sim(self, dag_flow, target_group, num_personas, params):
        """Run one simulation with patched params."""
        from src.core.langgraph_orchestrator import SimulationOrchestrator
        orch = self._orch if self._orch else SimulationOrchestrator()
        state = await orch.run_state(
            simulation_id=uuid.uuid4().hex,
            flow=dag_flow,
            target_group=target_group,
            num_personas=num_personas,
            calibration_params=params.model_dump(),
        )
        return state.get("journey_results", [])

    def _estimate_gap_counterfactual(
        self, node_id, current_drop, offsets, baseline_completion_pct, params
    ) -> Dict[str, Any]:
        """Produce an estimated (not simulated) counterfactual for structural gap nodes."""
        max_offset = max(abs(v) for v in offsets.values())
        # For gaps, estimate: each 0.5 trust offset unit ≈ 8pp drop-off reduction
        # Conservative based on observed calibration behaviour
        estimated_drop_lift = min(current_drop * 0.5, max_offset * 8.0)
        estimated_completion_lift = estimated_drop_lift * _FUNNEL_PROPAGATION

        recommendation = self._recommend(node_id, offsets, params)

        return {
            "node_id": node_id,
            "current_drop_off_pct": round(current_drop, 1),
            "predicted_drop_off_pct": round(max(0, current_drop - estimated_drop_lift), 1),
            "drop_off_lift_pp": round(estimated_drop_lift, 1),
            "completion_rate_current": round(baseline_completion_pct, 1),
            "completion_rate_predicted": round(baseline_completion_pct + estimated_completion_lift, 1),
            "completion_lift_pp": round(estimated_completion_lift, 1),
            "confidence": "estimated",
            "is_structural_gap": True,
            "recommendation": recommendation,
            "offset_magnitude": round(max_offset, 2),
            "note": "Structural gap — estimated lift, not simulated. Run live calibration for exact numbers.",
        }

    def _recommend(self, node_id: str, offsets: Dict, params) -> str:
        """Generate a plain-English fix recommendation from the offsets + emotion hints."""
        trust = offsets.get("trust_offset", 0.0)
        value = offsets.get("value_offset", 0.0)
        clarity = offsets.get("clarity_offset", 0.0)

        # Pull friction themes from emotion context hint if available
        hint = params.emotion_context_hints.get(node_id, "")
        friction_snippet = ""
        if "friction" in hint.lower():
            for line in hint.split("\n"):
                if "friction" in line.lower() or "common" in line.lower():
                    friction_snippet = line.strip().lstrip("  ")
                    break

        # Determine dominant anchor
        dominant = max(
            [("trust", abs(trust)), ("value", abs(value)), ("clarity", abs(clarity))],
            key=lambda x: x[1]
        )[0]
        direction = "positive" if (trust + value + clarity) > 0 else "negative"

        if dominant == "trust" and direction == "negative":
            base = f"Build trust signals on '{node_id}' — real users are more sceptical here than the screen suggests."
        elif dominant == "trust" and direction == "positive":
            base = f"The '{node_id}' screen over-corrects for trust — it may be over-engineering reassurance signals."
        elif dominant == "value" and direction == "negative":
            base = f"Strengthen value communication on '{node_id}' — users don't feel the benefit justifies the ask."
        elif dominant == "clarity" and direction == "negative":
            base = f"Improve clarity on '{node_id}' — users are confused about what's being asked or what happens next."
        else:
            base = f"Recalibrate friction on '{node_id}'."

        if friction_snippet:
            return f"{base} Specific friction: {friction_snippet}"
        return base

    def _combined_lift(self, baseline: float, results: List[Dict]) -> float:
        """Estimate combined completion rate if all issues fixed (independent nodes assumption)."""
        # Treat each lift as independent — multiply survival rates
        # P(complete | all fixed) ≈ P(complete | baseline) × ∏(1 - drop_after_fix_i / 100)
        # Simplified: additive lifts with 70% correlation discount
        total_lift = sum(r.get("completion_lift_pp", 0) for r in results if not r.get("is_structural_gap"))
        # Discount for correlation between nodes — fixing upstream helps downstream
        discounted_lift = total_lift * 0.75
        return min(95.0, baseline + discounted_lift)


class CounterfactualReport:

    def __init__(
        self,
        baseline_completion_pct: float,
        max_achievable_completion_pct: float,
        max_lift_pp: float,
        node_counterfactuals: List[Dict],
        priority_order: List[str],
    ):
        self.baseline_completion_pct = baseline_completion_pct
        self.max_achievable_completion_pct = max_achievable_completion_pct
        self.max_lift_pp = max_lift_pp
        self.node_counterfactuals = node_counterfactuals
        self.priority_order = priority_order

    def to_dict(self) -> dict:
        return {
            "baseline_completion_pct": self.baseline_completion_pct,
            "max_achievable_completion_pct": self.max_achievable_completion_pct,
            "max_lift_pp": self.max_lift_pp,
            "node_counterfactuals": self.node_counterfactuals,
            "priority_order": self.priority_order,
        }

    def summary_line(self) -> str:
        if not self.node_counterfactuals:
            return "No calibrated nodes with significant friction identified."
        top = self.node_counterfactuals[0]
        return (
            f"Highest impact fix: '{top['node_id']}' "
            f"(predicted +{top['completion_lift_pp']}pp completion). "
            f"If all issues resolved: {self.baseline_completion_pct}% → "
            f"{self.max_achievable_completion_pct}% (+{self.max_lift_pp}pp)."
        )
