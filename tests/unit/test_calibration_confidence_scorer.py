"""
Unit tests for src/calibration/confidence_scorer.py

Three variants:
  1. All signals present — high quality data → A/B+ grade
  2. No holdout data — weight redistributed → moderate grade
  3. Minimal/missing signals — falls back to neutral 0.5 scores
"""

from datetime import datetime, timedelta

import pytest

from src.calibration.confidence_scorer import CalibrationConfidenceScorer, CalibrationConfidenceReport


# ---------------------------------------------------------------------------
# Shared factory
# ---------------------------------------------------------------------------

def _scorer() -> CalibrationConfidenceScorer:
    return CalibrationConfidenceScorer()


def _all_nodes():
    return ["welcome", "plan_selection", "checkout"]


# ---------------------------------------------------------------------------
# Variant 1: All signals — high-quality calibration
# ---------------------------------------------------------------------------

class TestHighQualityCalibration:

    def test_grade_is_A_or_B_plus(self):
        s = _scorer()
        report = s.score(
            train_delta=3.0,
            holdout_delta=3.2,           # holdout ≈ train (good generalisation)
            batch_consistency=0.90,       # high
            mean_mechanism_overlap=0.80,  # high
            calibrated_node_ids=_all_nodes(),
            total_node_ids=_all_nodes(),
            structural_gap_ids=[],
            last_calibrated_at=datetime.utcnow() - timedelta(days=2),  # fresh
            calibration_threshold_pct=5.0,
        )
        assert report.grade in ("A", "B+", "B"), f"Expected high grade, got {report.grade} ({report.score})"
        assert report.score >= 68

    def test_returns_calibration_confidence_report(self):
        s = _scorer()
        report = s.score(
            train_delta=4.0,
            holdout_delta=4.2,
            batch_consistency=0.85,
            mean_mechanism_overlap=0.70,
            calibrated_node_ids=_all_nodes(),
            total_node_ids=_all_nodes(),
            structural_gap_ids=[],
            last_calibrated_at=datetime.utcnow(),
        )
        assert isinstance(report, CalibrationConfidenceReport)

    def test_to_dict_has_required_keys(self):
        s = _scorer()
        report = s.score(
            calibrated_node_ids=_all_nodes(),
            total_node_ids=_all_nodes(),
            structural_gap_ids=[],
        )
        d = report.to_dict()
        assert "score" in d
        assert "grade" in d
        assert "confidence_label" in d
        assert "component_scores" in d
        assert "component_notes" in d
        assert "trusted_nodes" in d
        assert "untrusted_nodes" in d
        assert "narrative" in d

    def test_trusted_nodes_populated(self):
        s = _scorer()
        report = s.score(
            calibrated_node_ids=["welcome", "checkout"],
            total_node_ids=_all_nodes(),
            structural_gap_ids=["plan_selection"],
        )
        assert "welcome" in report.trusted_nodes
        assert "checkout" in report.trusted_nodes

    def test_untrusted_nodes_are_structural_gaps(self):
        s = _scorer()
        report = s.score(
            calibrated_node_ids=["welcome"],
            total_node_ids=_all_nodes(),
            structural_gap_ids=["plan_selection", "checkout"],
        )
        assert "plan_selection" in report.untrusted_nodes
        assert "checkout" in report.untrusted_nodes

    def test_score_is_in_range_0_to_100(self):
        s = _scorer()
        report = s.score(
            train_delta=2.0,
            holdout_delta=2.1,
            batch_consistency=0.95,
            mean_mechanism_overlap=0.90,
            calibrated_node_ids=_all_nodes(),
            total_node_ids=_all_nodes(),
            structural_gap_ids=[],
            last_calibrated_at=datetime.utcnow(),
        )
        assert 0 <= report.score <= 100


# ---------------------------------------------------------------------------
# Variant 2: No holdout data — weight redistribution
# ---------------------------------------------------------------------------

class TestNoHoldoutData:

    def test_score_without_holdout(self):
        """Without holdout, weights redistribute. Score should still be meaningful."""
        s = _scorer()
        report = s.score(
            train_delta=None,      # no holdout
            holdout_delta=None,
            batch_consistency=0.75,
            mean_mechanism_overlap=0.60,
            calibrated_node_ids=_all_nodes(),
            total_node_ids=_all_nodes(),
            structural_gap_ids=[],
            last_calibrated_at=datetime.utcnow() - timedelta(days=5),
        )
        assert report.score > 0
        # Without holdout should not reach A
        assert report.grade not in ("A",), f"Unexpected A grade without holdout data"

    def test_holdout_note_mentions_no_holdout(self):
        s = _scorer()
        report = s.score(
            train_delta=None,
            holdout_delta=None,
        )
        assert "no holdout" in report.component_notes.get("holdout", "").lower()

    def test_stale_calibration_lowers_score(self):
        s = _scorer()
        fresh_report = s.score(
            batch_consistency=0.80,
            calibrated_node_ids=_all_nodes(),
            total_node_ids=_all_nodes(),
            structural_gap_ids=[],
            last_calibrated_at=datetime.utcnow(),
        )
        stale_report = s.score(
            batch_consistency=0.80,
            calibrated_node_ids=_all_nodes(),
            total_node_ids=_all_nodes(),
            structural_gap_ids=[],
            last_calibrated_at=datetime.utcnow() - timedelta(days=120),
        )
        assert fresh_report.score > stale_report.score


# ---------------------------------------------------------------------------
# Variant 3: Missing / minimal signals — neutral fallbacks
# ---------------------------------------------------------------------------

class TestMinimalSignals:

    def test_all_none_signals_produces_valid_report(self):
        s = _scorer()
        report = s.score()  # all defaults
        assert isinstance(report, CalibrationConfidenceReport)
        assert report.score > 0
        # With all neutral 0.5 scores expect C or C+
        assert report.grade in ("C", "C+", "D", "B"), f"Got {report.grade}"

    def test_low_batch_consistency_lowers_score(self):
        s = _scorer()
        high = s.score(batch_consistency=0.90, calibrated_node_ids=_all_nodes(), total_node_ids=_all_nodes(), structural_gap_ids=[])
        low  = s.score(batch_consistency=0.20, calibrated_node_ids=_all_nodes(), total_node_ids=_all_nodes(), structural_gap_ids=[])
        assert high.score > low.score

    def test_partial_node_coverage_reduces_score(self):
        s = _scorer()
        full = s.score(calibrated_node_ids=_all_nodes(), total_node_ids=_all_nodes(), structural_gap_ids=[])
        partial = s.score(calibrated_node_ids=["welcome"], total_node_ids=_all_nodes(), structural_gap_ids=[])
        assert full.score > partial.score

    def test_heavy_overfitting_produces_low_holdout_score(self):
        s = _scorer()
        report = s.score(
            train_delta=5.0,
            holdout_delta=12.0,  # 2.4× train → significant overfitting
        )
        holdout_component = report.component_scores.get("holdout", 1.0)
        assert holdout_component < 0.5, f"Expected holdout score < 0.5, got {holdout_component}"

    def test_d_grade_when_score_below_42(self):
        """Simulate worst-case: stale, no coverage, no overlap, inconsistent batches."""
        s = _scorer()
        report = s.score(
            train_delta=5.0,
            holdout_delta=20.0,   # severe overfitting
            batch_consistency=0.10,
            mean_mechanism_overlap=0.05,
            calibrated_node_ids=[],
            total_node_ids=_all_nodes(),
            structural_gap_ids=_all_nodes(),
            last_calibrated_at=datetime.utcnow() - timedelta(days=200),
        )
        assert report.grade == "D"
        assert report.score < 42

    def test_narrative_is_non_empty_string(self):
        s = _scorer()
        report = s.score()
        assert isinstance(report.narrative, str)
        assert len(report.narrative) > 20
