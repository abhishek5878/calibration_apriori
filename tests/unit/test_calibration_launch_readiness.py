"""
Unit tests for src/calibration/launch_readiness.py

Three variants:
  1. READY — predicted >= target AND confidence >= B (78)
  2. READY_WITH_CAVEATS — predicted near target OR moderate confidence
  3. NOT_READY — predicted well below target OR confidence D
"""

import pytest

from src.calibration.confidence_scorer import CalibrationConfidenceReport
from src.calibration.counterfactual_engine import CounterfactualReport
from src.calibration.launch_readiness import LaunchReadinessReporter
from src.calibration.models import CalibrationParams


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_confidence_report(score: int = 80) -> CalibrationConfidenceReport:
    """Build a minimal CalibrationConfidenceReport with a given score."""
    from src.calibration.confidence_scorer import _GRADE_THRESHOLDS
    grade, label = "D", "Insufficient"
    for threshold, g, l in _GRADE_THRESHOLDS:
        if score >= threshold:
            grade, label = g, l
            break
    return CalibrationConfidenceReport(
        score=score,
        grade=grade,
        confidence_label=label,
        component_scores={},
        component_notes={},
        trusted_nodes=[],
        untrusted_nodes=[],
        narrative=f"Test narrative for score {score}.",
    )


def _make_cf_report(
    baseline_pct: float = 40.0,
    max_pct: float = 56.0,
    node_results=None,
) -> CounterfactualReport:
    if node_results is None:
        node_results = [
            {
                "node_id": "welcome",
                "current_drop_off_pct": 30.0,
                "predicted_drop_off_pct": 15.0,
                "drop_off_lift_pp": 15.0,
                "completion_rate_current": baseline_pct,
                "completion_rate_predicted": max_pct,
                "completion_lift_pp": 11.0,
                "confidence": "high",
                "is_structural_gap": False,
                "recommendation": "Improve trust signals on welcome screen.",
                "offset_magnitude": 0.8,
            }
        ]
    return CounterfactualReport(
        baseline_completion_pct=round(baseline_pct, 1),
        max_achievable_completion_pct=round(max_pct, 1),
        max_lift_pp=round(max_pct - baseline_pct, 1),
        node_counterfactuals=node_results,
        priority_order=[r["node_id"] for r in node_results],
    )


def _make_calibration_params(node_id: str = "welcome") -> CalibrationParams:
    return CalibrationParams(
        scoring_anchor_offsets={
            node_id: {"trust_offset": -0.8, "value_offset": -0.3, "clarity_offset": 0.0}
        },
        emotion_context_hints={
            node_id: "Users are concerned about pricing transparency. Common friction: cost.",
        },
    )


def _reporter() -> LaunchReadinessReporter:
    return LaunchReadinessReporter()


# ---------------------------------------------------------------------------
# Variant 1: READY
# ---------------------------------------------------------------------------

class TestReadyStatus:

    def test_status_is_ready_when_predicted_meets_target_and_high_confidence(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=55.0,
            target_completion_pct=50.0,
            confidence_report=_make_confidence_report(score=82),
            counterfactual_report=_make_cf_report(baseline_pct=55.0, max_pct=65.0),
            calibration_params=_make_calibration_params(),
        )
        assert result["status"] == "READY"

    def test_ready_result_has_required_keys(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=55.0,
            target_completion_pct=50.0,
            confidence_report=_make_confidence_report(score=80),
            counterfactual_report=_make_cf_report(baseline_pct=55.0, max_pct=65.0),
            calibration_params=_make_calibration_params(),
        )
        for key in ["status", "predicted_completion_pct", "target_completion_pct",
                    "gap_pp", "confidence", "blocking_issues", "if_all_fixed", "narrative"]:
            assert key in result, f"Missing key: {key}"

    def test_gap_pp_is_positive_when_predicted_above_target(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=55.0,
            target_completion_pct=45.0,
            confidence_report=_make_confidence_report(score=80),
            counterfactual_report=_make_cf_report(baseline_pct=55.0, max_pct=65.0),
            calibration_params=_make_calibration_params(),
        )
        assert result["gap_pp"] == 10.0

    def test_narrative_mentions_safe_to_launch(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=55.0,
            target_completion_pct=50.0,
            confidence_report=_make_confidence_report(score=82),
            counterfactual_report=_make_cf_report(baseline_pct=55.0, max_pct=65.0),
            calibration_params=_make_calibration_params(),
        )
        assert "safe to launch" in result["narrative"].lower()

    def test_no_target_and_high_confidence_is_ready(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=55.0,
            target_completion_pct=None,
            confidence_report=_make_confidence_report(score=82),
            counterfactual_report=_make_cf_report(baseline_pct=55.0, max_pct=65.0),
            calibration_params=_make_calibration_params(),
        )
        assert result["status"] == "READY"


# ---------------------------------------------------------------------------
# Variant 2: READY_WITH_CAVEATS
# ---------------------------------------------------------------------------

class TestReadyWithCaveatsStatus:

    def test_below_target_within_5pp_is_caveats(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=47.0,
            target_completion_pct=50.0,  # gap = -3pp (within 5pp)
            confidence_report=_make_confidence_report(score=72),
            counterfactual_report=_make_cf_report(baseline_pct=47.0, max_pct=58.0),
            calibration_params=_make_calibration_params(),
        )
        assert result["status"] == "READY_WITH_CAVEATS"

    def test_above_target_but_low_confidence_is_caveats(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=55.0,
            target_completion_pct=50.0,  # meets target
            confidence_report=_make_confidence_report(score=65),  # confidence B (< B+ 78)
            counterfactual_report=_make_cf_report(baseline_pct=55.0, max_pct=65.0),
            calibration_params=_make_calibration_params(),
        )
        assert result["status"] == "READY_WITH_CAVEATS"

    def test_blocking_issues_listed(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=47.0,
            target_completion_pct=50.0,
            confidence_report=_make_confidence_report(score=72),
            counterfactual_report=_make_cf_report(
                baseline_pct=47.0,
                max_pct=60.0,
                node_results=[{
                    "node_id": "welcome",
                    "current_drop_off_pct": 30.0,
                    "predicted_drop_off_pct": 10.0,
                    "drop_off_lift_pp": 20.0,
                    "completion_rate_current": 47.0,
                    "completion_rate_predicted": 60.0,
                    "completion_lift_pp": 13.0,
                    "confidence": "high",
                    "is_structural_gap": False,
                    "recommendation": "Add trust signals.",
                    "offset_magnitude": 0.8,
                }],
            ),
            calibration_params=_make_calibration_params(),
        )
        assert len(result["blocking_issues"]) >= 1
        assert result["blocking_issues"][0]["node_id"] == "welcome"

    def test_if_all_fixed_shows_above_target(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=47.0,
            target_completion_pct=50.0,
            confidence_report=_make_confidence_report(score=72),
            counterfactual_report=_make_cf_report(baseline_pct=47.0, max_pct=58.0),
            calibration_params=_make_calibration_params(),
        )
        assert result["if_all_fixed"]["above_target"] is True
        assert result["if_all_fixed"]["predicted_completion_pct"] >= 50.0


# ---------------------------------------------------------------------------
# Variant 3: NOT_READY
# ---------------------------------------------------------------------------

class TestNotReadyStatus:

    def test_well_below_target_is_not_ready(self):
        """NOT_READY requires gap < -5pp AND confidence < 68 (below B grade)."""
        r = _reporter()
        result = r.report(
            predicted_completion_pct=30.0,
            target_completion_pct=50.0,  # gap = -20pp
            confidence_report=_make_confidence_report(score=60),  # C+ — below B threshold 68
            counterfactual_report=_make_cf_report(baseline_pct=30.0, max_pct=42.0),
            calibration_params=_make_calibration_params(),
        )
        assert result["status"] == "NOT_READY"

    def test_grade_d_confidence_is_not_ready(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=55.0,
            target_completion_pct=50.0,
            confidence_report=_make_confidence_report(score=30),  # grade D < 42
            counterfactual_report=_make_cf_report(baseline_pct=55.0, max_pct=65.0),
            calibration_params=_make_calibration_params(),
        )
        assert result["status"] == "NOT_READY"

    def test_gap_pp_is_negative_when_below_target(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=30.0,
            target_completion_pct=50.0,
            confidence_report=_make_confidence_report(score=72),
            counterfactual_report=_make_cf_report(baseline_pct=30.0, max_pct=42.0),
            calibration_params=_make_calibration_params(),
        )
        assert result["gap_pp"] == -20.0

    def test_narrative_mentions_not_ready(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=25.0,
            target_completion_pct=50.0,
            confidence_report=_make_confidence_report(score=65),
            counterfactual_report=_make_cf_report(baseline_pct=25.0, max_pct=40.0),
            calibration_params=_make_calibration_params(),
        )
        assert "not ready" in result["narrative"].lower()

    def test_root_cause_extracted_from_pricing_hint(self):
        r = _reporter()
        params = CalibrationParams(
            scoring_anchor_offsets={
                "welcome": {"trust_offset": -0.8, "value_offset": 0.0, "clarity_offset": 0.0}
            },
            emotion_context_hints={
                "welcome": "Users worry about pricing and cost transparency.",
            },
        )
        # _root_cause is called internally; we verify blocking issues have root_cause
        result = r.report(
            predicted_completion_pct=30.0,
            target_completion_pct=50.0,
            confidence_report=_make_confidence_report(score=65),
            counterfactual_report=_make_cf_report(
                baseline_pct=30.0,
                max_pct=45.0,
                node_results=[{
                    "node_id": "welcome",
                    "current_drop_off_pct": 35.0,
                    "predicted_drop_off_pct": 15.0,
                    "drop_off_lift_pp": 20.0,
                    "completion_rate_current": 30.0,
                    "completion_rate_predicted": 45.0,
                    "completion_lift_pp": 15.0,
                    "confidence": "high",
                    "is_structural_gap": False,
                    "recommendation": "Improve pricing transparency.",
                    "offset_magnitude": 0.8,
                }],
            ),
            calibration_params=params,
        )
        blocking = result["blocking_issues"]
        assert len(blocking) >= 1
        assert blocking[0]["root_cause"] == "pricing transparency"

    def test_structural_gaps_listed_in_result(self):
        r = _reporter()
        result = r.report(
            predicted_completion_pct=30.0,
            target_completion_pct=50.0,
            confidence_report=_make_confidence_report(score=65),
            counterfactual_report=_make_cf_report(baseline_pct=30.0, max_pct=40.0),
            calibration_params=_make_calibration_params(),
            structural_gap_ids=["plan_selection", "checkout"],
        )
        assert "plan_selection" in result["structural_gaps"]
        assert "checkout" in result["structural_gaps"]
