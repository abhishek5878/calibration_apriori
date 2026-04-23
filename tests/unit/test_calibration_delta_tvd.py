"""
Unit tests for TVD-based probability fidelity in delta_computer.py

Three variants:
  1. Matching distributions → fidelity ≈ 1.0
  2. Opposite distributions → fidelity ≈ 0.0
  3. Missing or single-choice data → returns None gracefully
"""

import pytest

from src.calibration.delta_computer import (
    _compute_probability_fidelity,
    compute_node_deltas,
    build_delta_report,
)
from src.calibration.models import RealNodeMetrics, SimulatedNodeMetrics


# ---------------------------------------------------------------------------
# _compute_probability_fidelity unit tests
# ---------------------------------------------------------------------------

class TestComputeProbabilityFidelity:

    def test_identical_distributions_return_one(self):
        real = {"Gold": 0.5, "Silver": 0.3, "DROP_OFF": 0.2}
        sim  = {"Gold": 0.5, "Silver": 0.3, "DROP_OFF": 0.2}
        result = _compute_probability_fidelity(real, sim)
        assert result == 1.0

    def test_opposite_distributions_return_near_zero(self):
        # All real users chose Gold; sim predicts all chose Silver
        real = {"Gold": 1.0, "Silver": 0.0}
        sim  = {"Gold": 0.0, "Silver": 1.0}
        result = _compute_probability_fidelity(real, sim)
        # TVD = 0.5 * (|1-0| + |0-1|) = 1.0 → fidelity = 0.0
        assert result == pytest.approx(0.0, abs=0.001)

    def test_partial_mismatch_between_zero_and_one(self):
        real = {"Gold": 0.6, "Silver": 0.4}
        sim  = {"Gold": 0.4, "Silver": 0.6}
        result = _compute_probability_fidelity(real, sim)
        # TVD = 0.5 * (|0.6-0.4| + |0.4-0.6|) = 0.2 → fidelity = 0.8
        assert result == pytest.approx(0.8, abs=0.001)

    def test_empty_real_distribution_returns_none(self):
        assert _compute_probability_fidelity({}, {"Gold": 0.5, "Silver": 0.5}) is None

    def test_empty_sim_distribution_returns_none(self):
        assert _compute_probability_fidelity({"Gold": 0.5, "Silver": 0.5}, {}) is None

    def test_single_choice_returns_none(self):
        # Only one action possible — TVD is trivially 0 regardless of matching
        assert _compute_probability_fidelity({"Gold": 1.0}, {"Gold": 1.0}) is None

    def test_missing_action_in_sim_handled(self):
        # Sim never observed "Platinum" — treats as 0.0
        real = {"Gold": 0.5, "Silver": 0.3, "Platinum": 0.2}
        sim  = {"Gold": 0.5, "Silver": 0.5}
        result = _compute_probability_fidelity(real, sim)
        assert result is not None
        assert 0.0 <= result <= 1.0

    def test_unnormalised_distributions_normalised_internally(self):
        # Distributions sum to 2.0 — should be normalised before TVD
        real = {"Gold": 1.0, "Silver": 1.0}
        sim  = {"Gold": 1.0, "Silver": 1.0}
        result = _compute_probability_fidelity(real, sim)
        assert result == pytest.approx(1.0, abs=0.001)

    def test_result_always_between_0_and_1(self):
        import random
        rng = random.Random(42)
        for _ in range(20):
            n = rng.randint(2, 5)
            real = {f"c{i}": rng.random() for i in range(n)}
            sim  = {f"c{i}": rng.random() for i in range(n)}
            result = _compute_probability_fidelity(real, sim)
            assert result is not None
            assert 0.0 <= result <= 1.0


# ---------------------------------------------------------------------------
# Integration: probability_fidelity propagates through build_delta_report
# ---------------------------------------------------------------------------

def _make_metrics(node_id, drop_off=20.0, choice_dist=None, sample=100):
    real = RealNodeMetrics(
        node_id=node_id,
        drop_off_rate_pct=drop_off,
        choice_distribution=choice_dist or {},
        sample_size=sample,
    )
    sim = SimulatedNodeMetrics(
        node_id=node_id,
        drop_off_rate_pct=drop_off,
        choice_distribution=choice_dist or {},
        sample_size=10,
    )
    return real, sim


class TestDeltaReportProbabilityFidelity:

    def test_mean_probability_fidelity_present_when_choices_available(self):
        real_m, sim_m = _make_metrics(
            "welcome",
            choice_dist={"CONTINUE": 0.7, "DROP_OFF": 0.3},
        )
        deltas = compute_node_deltas({"welcome": real_m}, {"welcome": sim_m})
        report = build_delta_report(deltas)
        assert report.mean_probability_fidelity is not None
        assert 0.0 <= report.mean_probability_fidelity <= 1.0

    def test_mean_probability_fidelity_none_when_no_choice_data(self):
        real_m, sim_m = _make_metrics("welcome")  # empty choice_dist
        deltas = compute_node_deltas({"welcome": real_m}, {"welcome": sim_m})
        report = build_delta_report(deltas)
        assert report.mean_probability_fidelity is None

    def test_node_delta_has_probability_fidelity_field(self):
        real_m, sim_m = _make_metrics(
            "plan_selection",
            choice_dist={"Gold": 0.4, "Silver": 0.3, "Base": 0.3},
        )
        deltas = compute_node_deltas({"plan_selection": real_m}, {"plan_selection": sim_m})
        assert deltas["plan_selection"].probability_fidelity is not None

    def test_skipped_node_does_not_contribute_to_mean_fidelity(self):
        real_low, sim_low = _make_metrics(
            "low_sample",
            sample=5,  # below MIN_SAMPLE_SIZE=50
            choice_dist={"Gold": 0.5, "Silver": 0.5},
        )
        real_ok, sim_ok = _make_metrics(
            "welcome",
            sample=100,
            choice_dist={"CONTINUE": 0.8, "DROP_OFF": 0.2},
        )
        deltas = compute_node_deltas(
            {"low_sample": real_low, "welcome": real_ok},
            {"low_sample": sim_low, "welcome": sim_ok},
        )
        report = build_delta_report(deltas)
        # Only 'welcome' contributes — skipped node excluded
        assert report.mean_probability_fidelity is not None
        # Should be the fidelity for welcome (identical dists → 1.0)
        assert report.mean_probability_fidelity == pytest.approx(1.0, abs=0.001)
