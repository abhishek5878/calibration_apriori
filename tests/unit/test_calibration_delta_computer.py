"""
Unit tests for src/calibration/delta_computer.py

Three variants:
  1. Converged      — real ≈ simulated; all nodes "ok", convergence metric ≈ 0
  2. Critical delta  — large gap at one node; "critical" severity, high convergence metric
  3. Low sample size — real data below MIN_SAMPLE_SIZE threshold; node skipped
"""

from datetime import datetime

import pytest

from src.calibration.delta_computer import (
    build_delta_report,
    compute_node_deltas,
    compute_overall_convergence,
)
from src.calibration.models import RealNodeMetrics, SimulatedNodeMetrics


def _real(node_id: str, drop_pct: float, sample_size: int = 100) -> RealNodeMetrics:
    return RealNodeMetrics(
        node_id=node_id,
        drop_off_rate_pct=drop_pct,
        sample_size=sample_size,
        observed_at=datetime.utcnow(),
    )


def _sim(node_id: str, drop_pct: float, sample_size: int = 10) -> SimulatedNodeMetrics:
    return SimulatedNodeMetrics(
        node_id=node_id,
        drop_off_rate_pct=drop_pct,
        sample_size=sample_size,
    )


# ---------------------------------------------------------------------------
# Variant 1: Converged — delta is zero
# ---------------------------------------------------------------------------

class TestConverged:
    def test_all_ok_severity(self):
        real = {"n1": _real("n1", 20.0), "n2": _real("n2", 35.0)}
        sim  = {"n1": _sim("n1", 20.0),  "n2": _sim("n2", 35.0)}
        deltas = compute_node_deltas(real, sim)

        assert all(d.severity == "ok" for d in deltas.values())

    def test_convergence_metric_zero(self):
        real = {"n1": _real("n1", 20.0)}
        sim  = {"n1": _sim("n1", 20.0)}
        deltas = compute_node_deltas(real, sim)
        assert compute_overall_convergence(deltas) == 0.0

    def test_report_bias_converged(self):
        real = {"n1": _real("n1", 20.0), "n2": _real("n2", 30.0)}
        sim  = {"n1": _sim("n1", 20.0),  "n2": _sim("n2", 30.0)}
        deltas = compute_node_deltas(real, sim)
        report = build_delta_report(deltas)
        assert report.overall_bias == "converged"
        assert report.critical_nodes == []
        assert report.moderate_nodes == []


# ---------------------------------------------------------------------------
# Variant 2: Critical delta
# ---------------------------------------------------------------------------

class TestCriticalDelta:
    def test_critical_node_detected(self):
        # real drop_off=40%, sim drop_off=20% → delta=+20% → CRITICAL
        real = {"plan_selection": _real("plan_selection", 40.0)}
        sim  = {"plan_selection": _sim("plan_selection", 20.0)}
        deltas = compute_node_deltas(real, sim)

        assert deltas["plan_selection"].severity == "critical"
        assert deltas["plan_selection"].drop_off_delta_pct == pytest.approx(20.0)

    def test_positive_delta_means_sim_too_optimistic(self):
        real = {"n": _real("n", 50.0)}
        sim  = {"n": _sim("n", 10.0)}
        deltas = compute_node_deltas(real, sim)
        # Positive = real drops more than sim predicts = sim too optimistic
        assert deltas["n"].drop_off_delta_pct > 0

    def test_convergence_metric_reflects_severity(self):
        real = {"n": _real("n", 40.0)}
        sim  = {"n": _sim("n", 20.0)}
        deltas = compute_node_deltas(real, sim)
        metric = compute_overall_convergence(deltas)
        assert metric == pytest.approx(20.0)

    def test_report_lists_critical_node(self):
        real = {"n": _real("n", 40.0)}
        sim  = {"n": _sim("n", 20.0)}
        deltas = compute_node_deltas(real, sim)
        report = build_delta_report(deltas)
        assert "n" in report.critical_nodes
        assert report.overall_bias == "optimistic"  # sim under-estimates drop-off


# ---------------------------------------------------------------------------
# Variant 3: Low sample size — node skipped
# ---------------------------------------------------------------------------

class TestLowSampleSize:
    def test_node_skipped_below_threshold(self):
        real = {"n": _real("n", 40.0, sample_size=10)}  # below MIN_SAMPLE_SIZE=50
        sim  = {"n": _sim("n", 20.0)}
        deltas = compute_node_deltas(real, sim, min_sample_size=50)

        assert deltas["n"].skipped is True

    def test_skipped_node_not_in_convergence(self):
        real = {"n": _real("n", 40.0, sample_size=10)}
        sim  = {"n": _sim("n", 20.0)}
        deltas = compute_node_deltas(real, sim, min_sample_size=50)
        # With only a skipped node, convergence should be 0 (no valid nodes)
        assert compute_overall_convergence(deltas) == 0.0

    def test_skipped_node_appears_in_report(self):
        real = {"n": _real("n", 40.0, sample_size=10)}
        sim  = {"n": _sim("n", 20.0)}
        deltas = compute_node_deltas(real, sim, min_sample_size=50)
        report = build_delta_report(deltas)
        assert "n" in report.skipped_nodes
        assert "n" not in report.critical_nodes

    def test_mixed_valid_and_skipped(self):
        real = {
            "n1": _real("n1", 40.0, sample_size=200),  # valid
            "n2": _real("n2", 35.0, sample_size=5),    # skipped
        }
        sim = {
            "n1": _sim("n1", 20.0),
            "n2": _sim("n2", 30.0),
        }
        deltas = compute_node_deltas(real, sim, min_sample_size=50)
        assert deltas["n1"].skipped is False
        assert deltas["n2"].skipped is True
        # Convergence computed only from n1
        assert compute_overall_convergence(deltas) == pytest.approx(20.0)
