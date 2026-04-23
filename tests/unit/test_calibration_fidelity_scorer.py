"""
Unit tests for src/calibration/fidelity_scorer.py

Three variants:
  1. All signals present — high quality → A/B+ grade with Blok comparison
  2. Partial signals — weights redistributed, score still valid
  3. No signals — fallback to neutral, D grade, no crash
"""

import pytest

from src.calibration.fidelity_scorer import BehavioralFidelityScorer, BehavioralFidelityReport


def _scorer():
    return BehavioralFidelityScorer()


# ---------------------------------------------------------------------------
# Variant 1: All signals — high quality
# ---------------------------------------------------------------------------

class TestAllSignalsHighQuality:

    def test_high_fidelity_score_when_all_signals_strong(self):
        s = _scorer()
        report = s.score(
            mean_probability_fidelity=0.85,  # 85% action prob match
            coherence_score=0.88,            # highly coherent journeys
            batch_consistency=0.90,
            ci95_halfwidth_pct=3.0,          # tight CI
            holdout_delta=2.5,               # 2.5pp holdout error
            calibration_threshold_pct=5.0,
        )
        assert isinstance(report, BehavioralFidelityReport)
        assert report.fidelity_pct >= 80.0
        assert report.grade in ("A", "B+", "B")

    def test_meets_blok_benchmark_at_87_pct(self):
        s = _scorer()
        report = s.score(
            mean_probability_fidelity=0.90,
            coherence_score=0.92,
            batch_consistency=0.92,
            ci95_halfwidth_pct=2.0,
            holdout_delta=1.5,
            calibration_threshold_pct=5.0,
        )
        assert report.fidelity_pct >= 87.0
        assert "matching Blok" in report.blok_comparison or "Apriori achieves" in report.blok_comparison

    def test_headline_format(self):
        s = _scorer()
        report = s.score(
            mean_probability_fidelity=0.88,
            coherence_score=0.90,
            batch_consistency=0.88,
            ci95_halfwidth_pct=2.5,
            holdout_delta=2.0,
        )
        headline = report.headline()
        assert "%" in headline
        assert "behavioral fidelity" in headline

    def test_all_four_component_scores_populated(self):
        s = _scorer()
        report = s.score(
            mean_probability_fidelity=0.85,
            coherence_score=0.80,
            batch_consistency=0.85,
            ci95_halfwidth_pct=4.0,
            holdout_delta=3.0,
        )
        assert report.component_scores["decision_alignment"] is not None
        assert report.component_scores["trajectory_coherence"] is not None
        assert report.component_scores["inter_run_stability"] is not None
        assert report.component_scores["holdout_validation"] is not None

    def test_to_dict_has_required_keys(self):
        s = _scorer()
        report = s.score(mean_probability_fidelity=0.85, coherence_score=0.80)
        d = report.to_dict()
        for key in ["fidelity_pct", "grade", "grade_label", "component_scores",
                    "component_notes", "effective_weights", "blok_comparison",
                    "narrative", "computed_at"]:
            assert key in d

    def test_effective_weights_sum_to_one(self):
        s = _scorer()
        report = s.score(
            mean_probability_fidelity=0.85,
            coherence_score=0.80,
            batch_consistency=0.85,
            ci95_halfwidth_pct=3.0,
            holdout_delta=2.5,
        )
        total_weight = sum(report.effective_weights.values())
        assert abs(total_weight - 1.0) < 0.001

    def test_fidelity_pct_in_range_0_to_100(self):
        s = _scorer()
        report = s.score(
            mean_probability_fidelity=0.95,
            coherence_score=0.95,
            batch_consistency=0.95,
            ci95_halfwidth_pct=1.0,
            holdout_delta=1.0,
        )
        assert 0.0 <= report.fidelity_pct <= 100.0


# ---------------------------------------------------------------------------
# Variant 2: Partial signals — weight redistribution
# ---------------------------------------------------------------------------

class TestPartialSignals:

    def test_two_signals_produce_valid_score(self):
        s = _scorer()
        report = s.score(
            mean_probability_fidelity=0.80,
            coherence_score=0.75,
        )
        assert isinstance(report, BehavioralFidelityReport)
        assert report.fidelity_pct > 0
        assert len(report.effective_weights) == 2  # only 2 components

    def test_effective_weights_redistribute_to_sum_one(self):
        s = _scorer()
        report = s.score(
            batch_consistency=0.80,
            holdout_delta=3.0,
        )
        total = sum(report.effective_weights.values())
        assert abs(total - 1.0) < 0.001

    def test_missing_components_noted_in_narrative(self):
        s = _scorer()
        report = s.score(
            batch_consistency=0.80,   # only one signal
        )
        assert "missing" in report.narrative.lower()

    def test_none_components_excluded_from_score(self):
        s = _scorer()
        report_full = s.score(
            mean_probability_fidelity=0.80,
            coherence_score=0.80,
            batch_consistency=0.80,
            ci95_halfwidth_pct=3.0,
            holdout_delta=3.0,
        )
        report_partial = s.score(
            mean_probability_fidelity=0.80,
        )
        # Partial scores can't be directly compared, but both should be valid
        assert 0.0 <= report_full.fidelity_pct <= 100.0
        assert 0.0 <= report_partial.fidelity_pct <= 100.0

    def test_batch_only_plus_ci_combines_to_stability(self):
        s = _scorer()
        report_both = s.score(batch_consistency=0.85, ci95_halfwidth_pct=3.0)
        report_one  = s.score(batch_consistency=0.85)
        # Both should have inter_run_stability populated
        assert report_both.component_scores["inter_run_stability"] is not None
        assert report_one.component_scores["inter_run_stability"] is not None

    def test_wide_ci_lowers_stability_score(self):
        s = _scorer()
        narrow = s.score(batch_consistency=0.85, ci95_halfwidth_pct=2.0)
        wide   = s.score(batch_consistency=0.85, ci95_halfwidth_pct=18.0)
        narrow_stab = narrow.component_scores["inter_run_stability"]
        wide_stab   = wide.component_scores["inter_run_stability"]
        assert narrow_stab > wide_stab

    def test_grade_d_for_single_very_low_signal(self):
        s = _scorer()
        report = s.score(
            mean_probability_fidelity=0.05,   # terrible
        )
        assert report.grade == "D"


# ---------------------------------------------------------------------------
# Variant 3: No signals — graceful fallback
# ---------------------------------------------------------------------------

class TestNoSignals:

    def test_no_signals_returns_valid_report(self):
        s = _scorer()
        report = s.score()
        assert isinstance(report, BehavioralFidelityReport)
        assert report.fidelity_pct == 0.0

    def test_no_signals_grade_is_d(self):
        s = _scorer()
        report = s.score()
        assert report.grade == "D"

    def test_no_signals_effective_weights_empty(self):
        s = _scorer()
        report = s.score()
        assert report.effective_weights == {}

    def test_all_component_notes_have_not_measured_text(self):
        s = _scorer()
        report = s.score()
        for key, note in report.component_notes.items():
            assert "not yet measured" in note.lower(), f"Component {key} note missing 'not yet measured': {note}"

    def test_blok_comparison_present_even_with_no_data(self):
        s = _scorer()
        report = s.score()
        assert isinstance(report.blok_comparison, str)
        assert len(report.blok_comparison) > 20
