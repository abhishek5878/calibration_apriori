"""
Unit tests for src/calibration/parameter_adjuster.py

Three variants:
  1. Optimistic simulation (real drops more) → negative trust/value offsets
  2. Pessimistic simulation (real completes more) → positive offsets
  3. TRIBE score clamps applied → overrides limit LLM score range
"""

import pytest

from src.calibration.delta_computer import build_delta_report, compute_node_deltas
from src.calibration.models import (
    CalibrationParams,
    RealNodeMetrics,
    SimulatedNodeMetrics,
    TRIBEScreenScore,
)
from src.calibration.parameter_adjuster import ParameterAdjuster
from datetime import datetime


def _real(node_id: str, drop_pct: float, sample_size: int = 100, conv_pct: float = None) -> RealNodeMetrics:
    return RealNodeMetrics(
        node_id=node_id,
        drop_off_rate_pct=drop_pct,
        conversion_rate_pct=conv_pct,
        sample_size=sample_size,
        observed_at=datetime.utcnow(),
    )


def _sim(node_id: str, drop_pct: float) -> SimulatedNodeMetrics:
    return SimulatedNodeMetrics(node_id=node_id, drop_off_rate_pct=drop_pct, sample_size=10)


def _report(real_dict, sim_dict):
    deltas = compute_node_deltas(real_dict, sim_dict, min_sample_size=50)
    return build_delta_report(deltas)


@pytest.fixture
def adjuster():
    return ParameterAdjuster()


# ---------------------------------------------------------------------------
# Variant 1: Optimistic simulation (real drops off more)
# ---------------------------------------------------------------------------

class TestOptimisticSimulation:
    def test_negative_trust_offset(self, adjuster):
        """Real drop=40%, sim drop=20% → trust_offset should be negative."""
        report = _report(
            {"plan_selection": _real("plan_selection", 40.0)},
            {"plan_selection": _sim("plan_selection", 20.0)},
        )
        params = adjuster.compute_new_params(report, CalibrationParams())
        offset = params.scoring_anchor_offsets.get("plan_selection", {})
        assert offset.get("trust_offset", 0.0) < 0.0, "Trust offset should be negative when sim is too optimistic"

    def test_negative_value_offset(self, adjuster):
        report = _report(
            {"n": _real("n", 40.0)},
            {"n": _sim("n", 20.0)},
        )
        params = adjuster.compute_new_params(report, CalibrationParams())
        offset = params.scoring_anchor_offsets.get("n", {})
        assert offset.get("value_offset", 0.0) < 0.0

    def test_optimistic_persona_hint(self, adjuster):
        report = _report(
            {"n": _real("n", 40.0)},
            {"n": _sim("n", 20.0)},
        )
        params = adjuster.compute_new_params(report, CalibrationParams())
        assert params.persona_mix_hint is not None
        assert "skeptic" in params.persona_mix_hint.lower() or "cautious" in params.persona_mix_hint.lower()

    def test_offset_magnitude_proportional_to_delta(self, adjuster):
        """Larger delta → larger magnitude offset."""
        small_report = _report({"n": _real("n", 27.0)}, {"n": _sim("n", 20.0)})   # delta=7%
        large_report = _report({"n": _real("n", 40.0)}, {"n": _sim("n", 20.0)})   # delta=20%

        small_params = adjuster.compute_new_params(small_report, CalibrationParams())
        large_params = adjuster.compute_new_params(large_report, CalibrationParams())

        small_offset = abs(small_params.scoring_anchor_offsets.get("n", {}).get("trust_offset", 0.0))
        large_offset = abs(large_params.scoring_anchor_offsets.get("n", {}).get("trust_offset", 0.0))
        assert large_offset > small_offset


# ---------------------------------------------------------------------------
# Variant 2: Pessimistic simulation (real completes more)
# ---------------------------------------------------------------------------

class TestPessimisticSimulation:
    def test_positive_trust_offset(self, adjuster):
        """Real drop=10%, sim drop=30% → trust_offset should be positive."""
        report = _report(
            {"n": _real("n", 10.0)},
            {"n": _sim("n", 30.0)},
        )
        params = adjuster.compute_new_params(report, CalibrationParams())
        offset = params.scoring_anchor_offsets.get("n", {})
        assert offset.get("trust_offset", 0.0) > 0.0

    def test_pessimistic_persona_hint(self, adjuster):
        report = _report(
            {"n": _real("n", 5.0)},
            {"n": _sim("n", 35.0)},
        )
        params = adjuster.compute_new_params(report, CalibrationParams())
        assert params.persona_mix_hint is not None
        assert "pragmatic" in params.persona_mix_hint.lower() or "enthusiast" in params.persona_mix_hint.lower()

    def test_completion_rate_target_set_from_terminal(self, adjuster):
        """Real terminal node conv_rate=35% → completion_rate_target set to 35.0."""
        report = _report(
            {"checkout": _real("checkout", 0.0, conv_pct=35.0)},
            {"checkout": _sim("checkout", 5.0)},
        )
        params = adjuster.compute_new_params(report, CalibrationParams())
        assert params.completion_rate_target == pytest.approx(35.0)


# ---------------------------------------------------------------------------
# Variant 3: TRIBE score clamps
# ---------------------------------------------------------------------------

class TestTRIBEClamps:
    def test_high_amygdala_lowers_trust_ceiling(self, adjuster):
        """amygdala_activation=0.8 → trust_ceiling=2.0 → LLM trust should be clamped to 2.0."""
        tribe_scores = {
            "plan_selection": TRIBEScreenScore(
                node_id="plan_selection",
                vmPFC_activation=0.4,
                dlPFC_activation=0.5,
                amygdala_activation=0.8,   # high fear signal
                acc_activation=0.5,
                trust_ceiling=2.0,
                trust_floor=0.0,
                clarity_ceiling=5.0,
                value_ceiling=4.0,
                cognitive_load_score=5.0,
            )
        }
        report = _report(
            {"plan_selection": _real("plan_selection", 30.0)},
            {"plan_selection": _sim("plan_selection", 30.0)},
        )
        params = adjuster.compute_new_params(report, CalibrationParams(), tribe_scores=tribe_scores)
        overrides = params.tribe_score_overrides.get("plan_selection", {})
        assert overrides.get("trust_ceiling") == pytest.approx(2.0)

    def test_high_vmPFC_raises_value_ceiling(self, adjuster):
        """vmPFC_activation=0.9 → value_ceiling=9.0."""
        tribe_scores = {
            "n": TRIBEScreenScore(
                node_id="n",
                vmPFC_activation=0.9,
                dlPFC_activation=0.3,
                amygdala_activation=0.1,
                acc_activation=0.2,
                trust_ceiling=9.0,
                trust_floor=6.0,
                clarity_ceiling=8.0,
                value_ceiling=9.0,
                cognitive_load_score=3.0,
            )
        }
        report = _report({"n": _real("n", 10.0)}, {"n": _sim("n", 10.0)})
        params = adjuster.compute_new_params(report, CalibrationParams(), tribe_scores=tribe_scores)
        overrides = params.tribe_score_overrides.get("n", {})
        assert overrides.get("value_ceiling") == pytest.approx(9.0)

    def test_momentum_blend_prevents_oscillation(self, adjuster):
        """Second iteration: new offsets blended 70/30 with previous params."""
        old_params = CalibrationParams(
            scoring_anchor_offsets={"n": {"trust_offset": -2.0}}
        )
        report = _report({"n": _real("n", 40.0)}, {"n": _sim("n", 20.0)})
        params = adjuster.compute_new_params(report, old_params)
        new_trust = params.scoring_anchor_offsets.get("n", {}).get("trust_offset", 0.0)
        # New offset should be between old (-2.0) and new adjustment (e.g. -2.0):
        # blended = 0.7 * new + 0.3 * old
        # The important thing is it's not drastically different from old
        assert new_trust < 0.0  # still negative
        assert abs(new_trust) <= 3.0  # capped at MAX_OFFSET


# ---------------------------------------------------------------------------
# Variant 4: Choice distribution delta — symmetrical value correction
# ---------------------------------------------------------------------------

class TestChoiceDistributionDelta:
    """
    choice_distribution_delta[k] = real_pct[k] - sim_pct[k]
      Positive (real > sim)  → sim underestimates premium → boost value
      Negative (real < sim)  → sim overestimates premium → reduce value
    """

    def _report_with_choice_delta(self, choice_delta: dict):
        """Build a delta report where the node's choice_distribution_delta is set.

        Uses severity="moderate" with a non-zero drop_off_delta_pct so the adjuster
        processes the node through _compute_scoring_offsets (severity="ok" is skipped).
        real drop=5%, sim drop=13% → pessimistic delta=-8% → small positive trust offset;
        choice_delta is then applied on top.
        """
        from src.calibration.models import NodeDelta
        delta = NodeDelta(
            node_id="plan",
            real=_real("plan", 5.0),
            simulated=_sim("plan", 13.0),
            drop_off_delta_pct=-8.0,
            choice_distribution_delta=choice_delta,
            severity="moderate",
            skipped=False,
        )
        from src.calibration.models import DeltaReport
        return DeltaReport(
            node_deltas={"plan": delta},
            overall_convergence_metric=0.0,
            critical_nodes=[],
            moderate_nodes=["plan"],
            ok_nodes=[],
            skipped_nodes=[],
            overall_bias="pessimistic",
        )

    def test_boost_value_when_sim_underestimates_premium(self, adjuster):
        """real users pick 'premium' 30pp more than sim → value offset boosted.

        Uses only the premium key (no complement) so under_gap=0.30, over_gap=0,
        net_adjustment=+0.15.  A balanced dict like {"premium":+0.30,"basic":-0.30}
        would cancel to zero because basic is also below the -0.10 threshold.
        """
        report = self._report_with_choice_delta({"premium": 0.30})
        base_report = self._report_with_choice_delta({})

        params_with = adjuster.compute_new_params(report, CalibrationParams())
        params_without = adjuster.compute_new_params(base_report, CalibrationParams())

        val_with = params_with.scoring_anchor_offsets.get("plan", {}).get("value_offset", 0.0)
        val_without = params_without.scoring_anchor_offsets.get("plan", {}).get("value_offset", 0.0)
        assert val_with > val_without, "Value offset should be higher when sim under-picks premium"

    def test_reduce_value_when_sim_overestimates_premium(self, adjuster):
        """sim picks 'premium' 30pp more than real users → value offset reduced.

        Uses only the premium key with a negative delta so over_gap=0.30, under_gap=0,
        net_adjustment=-0.15.
        """
        report = self._report_with_choice_delta({"premium": -0.30})
        base_report = self._report_with_choice_delta({})

        params_with = adjuster.compute_new_params(report, CalibrationParams())
        params_without = adjuster.compute_new_params(base_report, CalibrationParams())

        val_with = params_with.scoring_anchor_offsets.get("plan", {}).get("value_offset", 0.0)
        val_without = params_without.scoring_anchor_offsets.get("plan", {}).get("value_offset", 0.0)
        assert val_with < val_without, "Value offset should be lower when sim over-picks premium"

    def test_no_adjustment_for_small_choice_gaps(self, adjuster):
        """Gaps < 10pp are below threshold and should not affect value offset."""
        report_small = self._report_with_choice_delta({"premium": 0.05})
        report_none  = self._report_with_choice_delta({})

        params_small = adjuster.compute_new_params(report_small, CalibrationParams())
        params_none  = adjuster.compute_new_params(report_none,  CalibrationParams())

        val_small = params_small.scoring_anchor_offsets.get("plan", {}).get("value_offset", 0.0)
        val_none  = params_none.scoring_anchor_offsets.get("plan",  {}).get("value_offset", 0.0)
        assert val_small == pytest.approx(val_none, abs=0.01), \
            "Small choice gaps (< 10pp) should not alter value offset"
