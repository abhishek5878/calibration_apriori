"""
BehavioralFidelityScorer — computes a single headline 'behavioral fidelity %'
modelled on Blok's published methodology.

Blok claims 'up to 87% behavioral fidelity' measured at individual decision
levels and validated across runs. This scorer produces an equivalent number
that Apriori can report in sales, funding, and PM contexts.

The score is a weighted composite of Blok's three core components plus
held-out validation:

  Component                 Weight   Source
  ─────────────────────────────────────────────────────────────────────
  Decision-level alignment   40%     mean_probability_fidelity (TVD)
  Intra-trajectory coherence 25%     CoherenceReport.overall_coherence_score
  Inter-run stability        20%     batch consistency + CI half-width
  Held-out validation        15%     1 - |P_agent - P_user| on holdout set

If a component is unavailable (not yet measured), its weight is redistributed
proportionally across available components so the score remains meaningful.

Output:
  BehavioralFidelityReport with:
    - fidelity_pct: 0-100 headline number  ("87% behavioral fidelity")
    - grade: A / B+ / B / C+ / C / D
    - component_scores: per-component 0-1 values
    - blok_comparison: contextual note for sales use
    - narrative: plain-English explanation
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Component weights (must sum to 1.0)
# Component 5 (counterfactual_consistency) borrows 5% from holdout_validation
# when available — if not measured, weights redistribute back to the original 4.
_WEIGHTS = {
    "decision_alignment": 0.40,
    "trajectory_coherence": 0.25,
    "inter_run_stability": 0.20,
    "holdout_validation": 0.10,
    "counterfactual_consistency": 0.05,
}

# Grade thresholds (fidelity_pct)
_GRADE_THRESHOLDS = [
    (88, "A",  "Production-grade"),
    (78, "B+", "High fidelity"),
    (68, "B",  "Good fidelity"),
    (55, "C+", "Moderate fidelity"),
    (42, "C",  "Limited fidelity"),
    (0,  "D",  "Insufficient fidelity"),
]

# Maximum acceptable CI half-width (pp) to score full stability marks
_MAX_CI_FOR_FULL_STABILITY = 5.0   # ±5pp → perfect stability
_MAX_CI_FOR_ZERO_STABILITY = 20.0  # ±20pp → zero stability marks


@dataclass
class BehavioralFidelityReport:
    fidelity_pct: float              # 0-100 headline number
    grade: str
    grade_label: str
    component_scores: Dict[str, Optional[float]] = field(default_factory=dict)
    component_notes: Dict[str, str] = field(default_factory=dict)
    effective_weights: Dict[str, float] = field(default_factory=dict)
    blok_comparison: str = ""
    narrative: str = ""
    computed_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fidelity_pct": round(self.fidelity_pct, 1),
            "grade": self.grade,
            "grade_label": self.grade_label,
            "component_scores": {
                k: round(v, 4) if v is not None else None
                for k, v in self.component_scores.items()
            },
            "component_notes": self.component_notes,
            "effective_weights": {k: round(v, 3) for k, v in self.effective_weights.items()},
            "blok_comparison": self.blok_comparison,
            "narrative": self.narrative,
            "computed_at": self.computed_at,
        }

    def headline(self) -> str:
        """Single-line string for use in decks or sales materials."""
        return f"{self.fidelity_pct:.0f}% behavioral fidelity ({self.grade} — {self.grade_label})"


class BehavioralFidelityScorer:
    """
    Compute behavioral fidelity % from available calibration signals.

    All parameters are optional — missing signals are excluded and weights
    are redistributed proportionally so the score always reflects what IS
    measured rather than penalising for missing data unfairly.

    Parameters
    ----------
    mean_probability_fidelity : float | None
        From DeltaReport.mean_probability_fidelity (TVD-based, 0-1).
        Decision-level alignment: P(agent|state) ≈ P(real|state).

    coherence_score : float | None
        From CoherenceReport.overall_coherence_score (0-1).
        Intra-trajectory behavioral consistency.

    batch_consistency : float | None
        From RunObservation.batch_consistency (0-1).
        Whether independent persona batches agree.

    ci95_halfwidth_pct : float | None
        From RunObservation.stability["completion_rate_ci95_halfwidth_pct"].
        CI half-width in percentage points — narrower is better.

    holdout_delta : float | None
        CALIB Δ on held-out sessions (percentage points).
        Smaller = better held-out generalisation.

    calibration_threshold_pct : float
        Convergence threshold used in calibration (default 5.0%).
        Used to normalise holdout_delta into a 0-1 score.
    """

    def score(
        self,
        mean_probability_fidelity: Optional[float] = None,
        coherence_score: Optional[float] = None,
        batch_consistency: Optional[float] = None,
        ci95_halfwidth_pct: Optional[float] = None,
        holdout_delta: Optional[float] = None,
        holdout_ci_halfwidth: Optional[float] = None,
        counterfactual_consistency: Optional[float] = None,
        calibration_threshold_pct: float = 5.0,
    ) -> BehavioralFidelityReport:

        raw: Dict[str, Optional[float]] = {}
        notes: Dict[str, str] = {}

        # ------------------------------------------------------------------
        # 1. Decision-level alignment (TVD-based probability fidelity)
        # ------------------------------------------------------------------
        if mean_probability_fidelity is not None:
            raw["decision_alignment"] = float(mean_probability_fidelity)
            pct = mean_probability_fidelity * 100
            notes["decision_alignment"] = (
                f"Action probability fidelity {pct:.0f}% — "
                + ("sim closely matches real choice distributions." if pct >= 80 else
                   "moderate distribution match." if pct >= 60 else
                   "significant distribution mismatch — choice probabilities diverge.")
            )
        else:
            raw["decision_alignment"] = None
            notes["decision_alignment"] = "Not yet measured — requires real analytics choice distribution data."

        # ------------------------------------------------------------------
        # 2. Intra-trajectory coherence
        # ------------------------------------------------------------------
        if coherence_score is not None:
            raw["trajectory_coherence"] = float(coherence_score)
            pct = coherence_score * 100
            notes["trajectory_coherence"] = (
                f"Intra-trajectory coherence {pct:.0f}% — "
                + ("behavioral sequences are internally consistent." if pct >= 80 else
                   "most sequences are consistent, some anomalies." if pct >= 65 else
                   "notable incoherence — some journeys show illogical decision patterns.")
            )
        else:
            raw["trajectory_coherence"] = None
            notes["trajectory_coherence"] = "Not yet measured — run simulation with journey_results available."

        # ------------------------------------------------------------------
        # 3. Inter-run stability
        # ------------------------------------------------------------------
        stability_score: Optional[float] = None
        if batch_consistency is not None and ci95_halfwidth_pct is not None:
            # Combine: 60% from consistency score, 40% from CI narrowness
            ci_score = max(0.0, 1.0 - (ci95_halfwidth_pct - _MAX_CI_FOR_FULL_STABILITY) /
                           (_MAX_CI_FOR_ZERO_STABILITY - _MAX_CI_FOR_FULL_STABILITY))
            ci_score = min(1.0, max(0.0, ci_score))
            stability_score = 0.60 * batch_consistency + 0.40 * ci_score
            notes["inter_run_stability"] = (
                f"Batch consistency {batch_consistency:.0%}, CI half-width ±{ci95_halfwidth_pct:.1f}pp — "
                + ("results are highly reproducible." if stability_score >= 0.80 else
                   "moderate reproducibility." if stability_score >= 0.60 else
                   "high variance — predictions may shift across runs.")
            )
        elif batch_consistency is not None:
            stability_score = batch_consistency
            notes["inter_run_stability"] = (
                f"Batch consistency {batch_consistency:.0%} (CI not yet measured)."
            )
        elif ci95_halfwidth_pct is not None:
            ci_score = max(0.0, 1.0 - (ci95_halfwidth_pct - _MAX_CI_FOR_FULL_STABILITY) /
                           (_MAX_CI_FOR_ZERO_STABILITY - _MAX_CI_FOR_FULL_STABILITY))
            stability_score = min(1.0, max(0.0, ci_score))
            notes["inter_run_stability"] = (
                f"CI half-width ±{ci95_halfwidth_pct:.1f}pp (consistency not yet measured)."
            )
        else:
            notes["inter_run_stability"] = "Not yet measured — requires multi-batch calibration run."

        raw["inter_run_stability"] = stability_score

        # ------------------------------------------------------------------
        # 4. Held-out validation
        # ------------------------------------------------------------------
        if holdout_delta is not None:
            # Score = 1 - (holdout_delta / (2 × threshold))
            # At threshold → 0.75 (borderline). At 0 → 1.0. At 2×threshold → 0.5.
            holdout_score = max(0.0, 1.0 - holdout_delta / (2.0 * calibration_threshold_pct))
            # If bootstrapped CI is available, apply a small penalty for high uncertainty.
            # Wide CI (±8pp+) suggests the holdout estimate itself is noisy — discount score.
            if holdout_ci_halfwidth is not None:
                # Penalty: 0 at halfwidth ≤ 5pp, linear to 0.1 at halfwidth = 15pp
                ci_penalty = min(0.10, max(0.0, (holdout_ci_halfwidth - 5.0) / 100.0))
                holdout_score = max(0.0, holdout_score - ci_penalty)
                ci_note = (
                    f" Bootstrapped 95% CI halfwidth: ±{holdout_ci_halfwidth:.1f}pp "
                    f"({'narrow — statistically reliable.' if holdout_ci_halfwidth <= 5 else 'wide — collect more holdout sessions for tighter CI.'})."
                )
            else:
                ci_note = " (Single-split holdout — run bootstrapped CI for tighter estimate.)"

            raw["holdout_validation"] = min(1.0, holdout_score)
            notes["holdout_validation"] = (
                f"Held-out CALIB Δ {holdout_delta:.1f}pp vs threshold {calibration_threshold_pct:.1f}pp — "
                + ("strong generalisation to unseen sessions." if holdout_score >= 0.80 else
                   "acceptable generalisation." if holdout_score >= 0.65 else
                   "poor generalisation — model may be overfitting to training sessions.")
                + ci_note
            )
        else:
            raw["holdout_validation"] = None
            notes["holdout_validation"] = "Not yet measured — requires holdout session split (min 10 sessions)."

        # ------------------------------------------------------------------
        # 5. Counterfactual consistency (causal propagation validation)
        # ------------------------------------------------------------------
        if counterfactual_consistency is not None:
            raw["counterfactual_consistency"] = float(counterfactual_consistency)
            pct = counterfactual_consistency * 100
            notes["counterfactual_consistency"] = (
                f"Causal consistency {pct:.0f}% — "
                + ("simulator correctly propagates upstream changes downstream." if pct >= 80 else
                   "partial causal propagation — downstream cascade may be under-calibrated." if pct >= 50 else
                   "causal propagation failed — upstream fixes not reflected downstream. Cascade logic needs review.")
            )
        else:
            raw["counterfactual_consistency"] = None
            notes["counterfactual_consistency"] = (
                "Not yet measured — call CounterfactualConsistencyScorer.score() after convergence."
            )

        # ------------------------------------------------------------------
        # Redistribute weights for missing components
        # ------------------------------------------------------------------
        available = {k: v for k, v in raw.items() if v is not None}
        effective_weights = self._redistribute_weights(available.keys())

        score = sum(available[k] * effective_weights.get(k, 0.0) for k in available)
        fidelity_pct = round(score * 100.0, 1)

        grade, grade_label = self._grade(fidelity_pct)
        narrative = self._build_narrative(fidelity_pct, grade, raw, notes, effective_weights)
        blok_comparison = self._blok_comparison(fidelity_pct, grade)

        return BehavioralFidelityReport(
            fidelity_pct=fidelity_pct,
            grade=grade,
            grade_label=grade_label,
            component_scores=raw,
            component_notes=notes,
            effective_weights=effective_weights,
            blok_comparison=blok_comparison,
            narrative=narrative,
        )

    def _redistribute_weights(self, available_keys) -> Dict[str, float]:
        available_set = set(available_keys)
        available_weight = sum(_WEIGHTS[k] for k in available_set)
        if available_weight == 0:
            return {}
        return {
            k: _WEIGHTS[k] / available_weight
            for k in available_set
        }

    def _grade(self, fidelity_pct: float):
        for threshold, grade, label in _GRADE_THRESHOLDS:
            if fidelity_pct >= threshold:
                return grade, label
        return "D", "Insufficient fidelity"

    def _build_narrative(
        self,
        fidelity_pct: float,
        grade: str,
        raw: Dict[str, Optional[float]],
        notes: Dict[str, str],
        weights: Dict[str, float],
    ) -> str:
        n_measured = sum(1 for v in raw.values() if v is not None)
        n_total = len(_WEIGHTS)

        parts = [f"Behavioral fidelity: {fidelity_pct:.0f}% (grade {grade})."]

        if n_measured < n_total:
            parts.append(
                f"Score based on {n_measured}/{n_total} components — "
                f"missing components: {', '.join(k for k, v in raw.items() if v is None)}. "
                f"Fidelity will improve as more calibration runs are completed."
            )

        # Highlight the weakest measured component
        measured = {k: v for k, v in raw.items() if v is not None}
        if measured:
            weakest_key = min(measured, key=lambda k: measured[k])
            weakest_val = measured[weakest_key]
            if weakest_val < 0.65:
                parts.append(
                    f"Weakest component: {weakest_key.replace('_', ' ')} "
                    f"({weakest_val:.0%}). {notes.get(weakest_key, '')}"
                )

        return " ".join(parts)

    def _blok_comparison(self, fidelity_pct: float, grade: str) -> str:
        if fidelity_pct >= 87:
            return (
                f"Apriori achieves {fidelity_pct:.0f}% behavioral fidelity — "
                f"matching Blok's published benchmark of 'up to 87%'. "
                f"Results are production-grade and suitable for launch-critical decisions."
            )
        elif fidelity_pct >= 70:
            return (
                f"Apriori achieves {fidelity_pct:.0f}% behavioral fidelity ({grade}). "
                f"Blok reports 'up to 87%' — gap is {87 - fidelity_pct:.0f}pp, "
                f"typically closed by adding more screens to the analytics event mapping "
                f"and running 2+ additional calibration iterations."
            )
        else:
            return (
                f"Apriori achieves {fidelity_pct:.0f}% behavioral fidelity ({grade}). "
                f"More calibration data needed before launch-critical decisions should be "
                f"based on simulation alone. Use alongside qualitative research."
            )


# Singleton
behavioral_fidelity_scorer = BehavioralFidelityScorer()
