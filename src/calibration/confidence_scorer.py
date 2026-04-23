"""
CalibrationConfidenceScorer — produces a single trust score for every simulation.

Combines five signals already computed during calibration into a 0–100 score
with a letter grade and a plain-English narrative.

Signals and weights:
  1. Holdout generalisation (30%) — does the calibration generalise beyond training sessions?
     Source: holdout_metric vs train_metric from CalibrationEngine
  2. Batch consistency     (25%) — do independent persona batches agree?
     Source: batch_consistency from _run_simulation_batched
  3. Mechanism overlap     (20%) — does the sim surface the right friction themes?
     Source: mean_mechanism_overlap from emotion_analyzer
  4. Node coverage         (15%) — what fraction of nodes are calibrated vs structural gaps?
     Source: calibrated_nodes / total_nodes
  5. Offset freshness      (10%) — how old are the calibration params?
     Source: last_calibrated_at in CalibrationConfig

Grade thresholds:
  A:  >= 88
  B+: >= 78
  B:  >= 68
  C+: >= 55
  C:  >= 42
  D:  < 42  (do not use for product decisions)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_WEIGHTS = {
    "holdout":    0.30,
    "batch":      0.25,
    "mechanism":  0.20,
    "coverage":   0.15,
    "freshness":  0.10,
}

_GRADE_THRESHOLDS = [
    (88, "A",  "Very high"),
    (78, "B+", "High"),
    (68, "B",  "Good"),
    (55, "C+", "Moderate"),
    (42, "C",  "Low"),
    (0,  "D",  "Insufficient"),
]

# If no holdout data is available (< 10 sessions), redistribute its weight
_NO_HOLDOUT_REDISTRIBUTION = {
    "batch":     0.40,
    "mechanism": 0.30,
    "coverage":  0.20,
    "freshness": 0.10,
}


class CalibrationConfidenceScorer:

    def score(
        self,
        *,
        # Holdout generalisation
        train_delta: Optional[float] = None,     # CALIB Δ on training sessions
        holdout_delta: Optional[float] = None,   # CALIB Δ on holdout sessions
        # Batch consistency
        batch_consistency: Optional[float] = None,  # [0, 1] from _run_simulation_batched
        # Mechanism overlap
        mean_mechanism_overlap: Optional[float] = None,  # [0, 1] from emotion_analyzer
        # Node coverage
        calibrated_node_ids: Optional[List[str]] = None,
        total_node_ids: Optional[List[str]] = None,
        structural_gap_ids: Optional[List[str]] = None,
        # Freshness
        last_calibrated_at: Optional[datetime] = None,
        # Context
        calibration_threshold_pct: float = 5.0,
    ) -> "CalibrationConfidenceReport":
        """
        Compute a CalibrationConfidenceReport from available signals.

        Any signal not provided is treated as neutral (0.5 raw score) with a
        note in the narrative. This allows the scorer to run even before all
        signals are available (e.g. first run, no holdout data yet).
        """
        component_scores: Dict[str, float] = {}
        component_notes: Dict[str, str] = {}
        has_holdout = holdout_delta is not None and train_delta is not None

        # ------------------------------------------------------------------
        # 1. Holdout generalisation [0, 1]
        #    Perfect: holdout_delta == train_delta (ratio = 1.0 → score = 1.0)
        #    Bad:     holdout_delta >> train_delta (overfitting)
        #    If no holdout: score = 0.5, redistribute weight
        # ------------------------------------------------------------------
        if has_holdout and train_delta > 0:
            ratio = holdout_delta / train_delta
            if ratio <= 1.0:
                holdout_score = 1.0  # holdout better than or equal to train
            elif ratio <= 1.5:
                holdout_score = 1.0 - (ratio - 1.0) * 2.0   # linear decay 1.0→0.0
            else:
                holdout_score = max(0.0, 1.0 - (ratio - 1.0))
            component_scores["holdout"] = round(holdout_score, 3)
            component_notes["holdout"] = (
                f"Holdout Δ {holdout_delta:.1f}% vs train Δ {train_delta:.1f}% "
                f"(ratio {ratio:.2f}x) — "
                + ("good generalisation." if ratio <= 1.2 else
                   "moderate overfitting — collect more sessions." if ratio <= 1.5 else
                   "significant overfitting — treat predictions with caution.")
            )
        else:
            component_scores["holdout"] = 0.5
            component_notes["holdout"] = (
                "No holdout data — fewer than 10 sessions. "
                "Collect more real analytics to enable overfitting detection."
            )

        # ------------------------------------------------------------------
        # 2. Batch consistency [0, 1]
        # ------------------------------------------------------------------
        if batch_consistency is not None:
            component_scores["batch"] = batch_consistency
            component_notes["batch"] = (
                f"Batch consistency {batch_consistency:.0%} — "
                + ("independent persona batches strongly agree." if batch_consistency >= 0.80 else
                   "moderate agreement across batches." if batch_consistency >= 0.60 else
                   "low agreement — predictions may be noisy.")
            )
        else:
            component_scores["batch"] = 0.6
            component_notes["batch"] = (
                "Batch consistency not measured (offline calibration). "
                "Run via /api/v1/calibration/run for multi-batch validation."
            )

        # ------------------------------------------------------------------
        # 3. Mechanism overlap [0, 1]
        # ------------------------------------------------------------------
        if mean_mechanism_overlap is not None:
            component_scores["mechanism"] = mean_mechanism_overlap
            component_notes["mechanism"] = (
                f"Friction theme overlap {mean_mechanism_overlap:.0%} — "
                + ("sim surfaces correct friction patterns." if mean_mechanism_overlap >= 0.60 else
                   "partial overlap — some friction themes differ from real analytics." if mean_mechanism_overlap >= 0.30 else
                   "low overlap — sim may predict correct rates for wrong reasons. "
                   "Qualitative user research recommended.")
            )
        else:
            component_scores["mechanism"] = 0.5
            component_notes["mechanism"] = (
                "Mechanism overlap not yet measured — run more calibration iterations "
                "to populate friction theme data."
            )

        # ------------------------------------------------------------------
        # 4. Node coverage [0, 1]
        #    = fraction of total nodes that have calibration data
        #    Structural gaps penalised fully; uncalibrated nodes penalised half
        # ------------------------------------------------------------------
        if total_node_ids and calibrated_node_ids is not None:
            total = len(total_node_ids)
            calibrated = len(calibrated_node_ids)
            gaps = len(structural_gap_ids or [])
            # Structural gaps count as zero coverage; uncalibrated but non-gap as half
            uncalibrated_non_gap = total - calibrated - gaps
            coverage_score = (calibrated + 0.5 * uncalibrated_non_gap) / total if total > 0 else 0.5
            component_scores["coverage"] = round(min(1.0, coverage_score), 3)
            component_notes["coverage"] = (
                f"{calibrated}/{total} nodes calibrated. "
                + (f"Structural gaps: {structural_gap_ids} — need live LLM simulation." if gaps else "")
            )
        else:
            component_scores["coverage"] = 0.5
            component_notes["coverage"] = "Node coverage not available."

        # ------------------------------------------------------------------
        # 5. Freshness [0, 1]
        #    Full score within 7 days, linear decay to 0 at 90 days
        # ------------------------------------------------------------------
        if last_calibrated_at is not None:
            age_days = (datetime.utcnow() - last_calibrated_at).days
            if age_days <= 7:
                freshness_score = 1.0
            elif age_days <= 90:
                freshness_score = 1.0 - (age_days - 7) / 83.0
            else:
                freshness_score = 0.0
            component_scores["freshness"] = round(max(0.0, freshness_score), 3)
            component_notes["freshness"] = (
                f"Calibrated {age_days} days ago — "
                + ("fresh." if age_days <= 7 else
                   "acceptable." if age_days <= 30 else
                   "ageing — recalibrate if product has changed." if age_days <= 60 else
                   "stale — recalibrate before making product decisions.")
            )
        else:
            component_scores["freshness"] = 0.3
            component_notes["freshness"] = "No calibration date recorded."

        # ------------------------------------------------------------------
        # Weighted total
        # ------------------------------------------------------------------
        weights = _NO_HOLDOUT_REDISTRIBUTION if not has_holdout else _WEIGHTS
        total_score = sum(
            component_scores.get(k, 0.5) * w
            for k, w in weights.items()
        )
        score_100 = round(total_score * 100)

        grade, label = "D", "Insufficient"
        for threshold, g, l in _GRADE_THRESHOLDS:
            if score_100 >= threshold:
                grade, label = g, l
                break

        # ------------------------------------------------------------------
        # Trusted / not-trusted node lists
        # ------------------------------------------------------------------
        trusted_nodes = list(calibrated_node_ids or [])
        untrusted_nodes = list(structural_gap_ids or [])

        # ------------------------------------------------------------------
        # Narrative
        # ------------------------------------------------------------------
        narrative = self._build_narrative(
            score_100, grade, label,
            component_scores, component_notes,
            trusted_nodes, untrusted_nodes,
            calibration_threshold_pct, train_delta,
        )

        return CalibrationConfidenceReport(
            score=score_100,
            grade=grade,
            confidence_label=label,
            component_scores=component_scores,
            component_notes=component_notes,
            trusted_nodes=trusted_nodes,
            untrusted_nodes=untrusted_nodes,
            narrative=narrative,
        )

    def _build_narrative(
        self,
        score: int,
        grade: str,
        label: str,
        component_scores: Dict[str, float],
        component_notes: Dict[str, str],
        trusted_nodes: List[str],
        untrusted_nodes: List[str],
        threshold: float,
        train_delta: Optional[float],
    ) -> str:
        parts = []

        if score >= 78:
            parts.append(
                f"Confidence {grade} ({score}/100). "
                f"Simulation predictions are reliable for product decisions."
            )
        elif score >= 55:
            parts.append(
                f"Confidence {grade} ({score}/100). "
                f"Predictions are directionally correct but treat exact numbers as estimates."
            )
        else:
            parts.append(
                f"Confidence {grade} ({score}/100). "
                f"Insufficient data for reliable predictions. "
                f"Collect more real session data before making product decisions."
            )

        if train_delta is not None:
            parts.append(
                f"Calibration error (CALIB Δ) is {train_delta:.1f}% against "
                f"a {threshold:.0f}% target."
            )

        if trusted_nodes:
            parts.append(
                f"Trust predictions for: {', '.join(trusted_nodes)}."
            )
        if untrusted_nodes:
            parts.append(
                f"Do not rely on predictions for: {', '.join(untrusted_nodes)} "
                f"(structural gaps — no real user data covers these screens)."
            )

        # Weakest signal
        weakest_key = min(component_scores, key=component_scores.get)
        parts.append(f"Biggest confidence gap: {component_notes.get(weakest_key, weakest_key)}.")

        return " ".join(parts)


class CalibrationConfidenceReport:
    """Result of a confidence scoring pass."""

    def __init__(
        self,
        score: int,
        grade: str,
        confidence_label: str,
        component_scores: Dict[str, float],
        component_notes: Dict[str, str],
        trusted_nodes: List[str],
        untrusted_nodes: List[str],
        narrative: str,
    ):
        self.score = score
        self.grade = grade
        self.confidence_label = confidence_label
        self.component_scores = component_scores
        self.component_notes = component_notes
        self.trusted_nodes = trusted_nodes
        self.untrusted_nodes = untrusted_nodes
        self.narrative = narrative

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "grade": self.grade,
            "confidence_label": self.confidence_label,
            "component_scores": self.component_scores,
            "component_notes": self.component_notes,
            "trusted_nodes": self.trusted_nodes,
            "untrusted_nodes": self.untrusted_nodes,
            "narrative": self.narrative,
        }


# Module-level singleton
confidence_scorer = CalibrationConfidenceScorer()
