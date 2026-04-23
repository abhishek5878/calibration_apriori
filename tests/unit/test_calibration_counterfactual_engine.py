"""
Unit tests for src/calibration/counterfactual_engine.py

Three variants:
  1. Single calibrated node with meaningful offset — runs simulation, measures lift
  2. Structural gap node — returns estimated (not simulated) counterfactual
  3. All nodes below min offset threshold — returns empty report
"""

import asyncio
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.calibration.counterfactual_engine import CounterfactualEngine, CounterfactualReport
from src.calibration.models import CalibrationParams
from tests.conftest import make_linear_dag_flow


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_calibration_params(
    trust_offset: float = -0.8,
    value_offset: float = -0.5,
    node_id: str = "welcome",
) -> CalibrationParams:
    return CalibrationParams(
        scoring_anchor_offsets={
            node_id: {
                "trust_offset": trust_offset,
                "value_offset": value_offset,
                "clarity_offset": 0.0,
            }
        },
        emotion_context_hints={
            node_id: "Users find this screen confusing. Common friction: pricing clarity.",
        },
    )


def _make_journey_results(completed: bool = True, dag=None) -> List[Dict[str, Any]]:
    if dag is None:
        dag = make_linear_dag_flow()
    node_ids = list(dag.nodes.keys())
    results = []
    for uid in ["p1", "p2"]:
        is_complete = completed or uid == "p1"
        decisions = []
        end_idx = len(node_ids) if is_complete else 1
        for i, nid in enumerate(node_ids[:end_idx]):
            decisions.append({
                "node_id": nid,
                "view_name": dag.nodes[nid].view_name,
                "node_type": dag.nodes[nid].node_type,
                "step_type": "MANDATORY",
                "selected_choice": "COMPLETE" if i == len(node_ids) - 1 else "CONTINUE",
                "decision_outcome": "COMPLETE" if i == len(node_ids) - 1 else "CONTINUE",
                "trust_score": 8, "clarity_score": 8, "value_perception_score": 8,
                "time_spent_seconds": 15, "emotional_state": "calm", "friction_points": [],
            })
        results.append({
            "persona_uuid": uid,
            "flow_id": dag.flow_id,
            "completed_flow": is_complete,
            "path_taken": node_ids[:end_idx],
            "dropped_off_at_node": None if is_complete else node_ids[0],
            "decisions": decisions,
            "total_time_seconds": 45,
            "key_selections": {},
            "final_price_inr": None,
            "overall_monologue": "Done.",
            "drop_off_reason": None if is_complete else "Didn't trust the screen.",
            "persona": {
                "occupation": "Engineer", "age": 28, "zone": "Urban",
                "digital_literacy": 7, "monthly_income_inr": 60000,
                "behavioral_archetype": "The Pragmatist",
                "employer_type": "private", "purchasing_power_tier": "Mid",
            },
        })
    return results


def _make_mock_orchestrator(cf_journeys=None):
    """Returns an orchestrator mock whose run_state returns the given journeys."""
    orch = MagicMock()
    if cf_journeys is None:
        cf_journeys = _make_journey_results(completed=True)  # optimistic counterfactual
    orch.run_state = AsyncMock(return_value={"journey_results": cf_journeys})
    return orch


# ---------------------------------------------------------------------------
# Variant 1: Single calibrated node with meaningful offset
# ---------------------------------------------------------------------------

class TestMeaningfulOffsetNode:

    @pytest.mark.asyncio
    async def test_returns_counterfactual_report(self):
        dag = make_linear_dag_flow()
        params = _make_calibration_params(trust_offset=-0.8, node_id="welcome")
        baseline = _make_journey_results(completed=False)  # 50% completion
        baseline_pct = 50.0

        orch = _make_mock_orchestrator(cf_journeys=_make_journey_results(completed=True))  # 100% cf

        engine = CounterfactualEngine(simulation_orchestrator=orch)
        report = await engine.run(
            dag_config_path="product_flow/test/dag_config.json",
            dag_flow=dag,
            target_group="young professionals",
            num_personas=2,
            baseline_journey_results=baseline,
            baseline_completion_pct=baseline_pct,
            calibration_params=params,
            structural_gap_ids=None,
        )

        assert isinstance(report, CounterfactualReport)
        assert len(report.node_counterfactuals) >= 1

    @pytest.mark.asyncio
    async def test_positive_completion_lift_when_cf_better(self):
        dag = make_linear_dag_flow()
        params = _make_calibration_params(trust_offset=-0.8, node_id="welcome")
        baseline = _make_journey_results(completed=False)
        baseline_pct = 50.0

        # CF: all complete → lift = 100 - 50 = 50pp
        cf_journeys = _make_journey_results(completed=True)
        orch = _make_mock_orchestrator(cf_journeys=cf_journeys)

        engine = CounterfactualEngine(simulation_orchestrator=orch)
        report = await engine.run(
            dag_config_path="p", dag_flow=dag,
            target_group="t", num_personas=2,
            baseline_journey_results=baseline,
            baseline_completion_pct=baseline_pct,
            calibration_params=params,
        )

        node_cf = report.node_counterfactuals[0]
        assert node_cf["completion_lift_pp"] > 0

    @pytest.mark.asyncio
    async def test_node_marked_not_structural_gap(self):
        dag = make_linear_dag_flow()
        params = _make_calibration_params(trust_offset=-0.9, node_id="welcome")
        baseline = _make_journey_results(completed=False)
        orch = _make_mock_orchestrator()

        engine = CounterfactualEngine(simulation_orchestrator=orch)
        report = await engine.run(
            dag_config_path="p", dag_flow=dag,
            target_group="t", num_personas=2,
            baseline_journey_results=baseline,
            baseline_completion_pct=50.0,
            calibration_params=params,
            structural_gap_ids=[],
        )

        assert not report.node_counterfactuals[0]["is_structural_gap"]

    @pytest.mark.asyncio
    async def test_recommendation_is_non_empty(self):
        dag = make_linear_dag_flow()
        params = _make_calibration_params(trust_offset=-0.8, node_id="welcome")
        orch = _make_mock_orchestrator()

        engine = CounterfactualEngine(simulation_orchestrator=orch)
        report = await engine.run(
            dag_config_path="p", dag_flow=dag,
            target_group="t", num_personas=2,
            baseline_journey_results=_make_journey_results(completed=False),
            baseline_completion_pct=50.0,
            calibration_params=params,
        )

        assert isinstance(report.node_counterfactuals[0]["recommendation"], str)
        assert len(report.node_counterfactuals[0]["recommendation"]) > 10

    @pytest.mark.asyncio
    async def test_max_achievable_pct_gte_baseline(self):
        dag = make_linear_dag_flow()
        params = _make_calibration_params(trust_offset=-0.8, node_id="welcome")
        orch = _make_mock_orchestrator(cf_journeys=_make_journey_results(completed=True))

        engine = CounterfactualEngine(simulation_orchestrator=orch)
        report = await engine.run(
            dag_config_path="p", dag_flow=dag,
            target_group="t", num_personas=2,
            baseline_journey_results=_make_journey_results(completed=False),
            baseline_completion_pct=50.0,
            calibration_params=params,
        )

        assert report.max_achievable_completion_pct >= report.baseline_completion_pct


# ---------------------------------------------------------------------------
# Variant 2: Structural gap node — estimated counterfactual only
# ---------------------------------------------------------------------------

class TestStructuralGapNode:

    @pytest.mark.asyncio
    async def test_gap_node_marked_structural(self):
        dag = make_linear_dag_flow()
        params = _make_calibration_params(trust_offset=-0.8, node_id="welcome")
        orch = MagicMock()
        orch.run_state = AsyncMock()  # should NOT be called for gap nodes

        engine = CounterfactualEngine(simulation_orchestrator=orch)
        report = await engine.run(
            dag_config_path="p", dag_flow=dag,
            target_group="t", num_personas=2,
            baseline_journey_results=_make_journey_results(completed=False),
            baseline_completion_pct=50.0,
            calibration_params=params,
            structural_gap_ids=["welcome"],  # mark as gap
        )

        gap_result = next((r for r in report.node_counterfactuals if r["node_id"] == "welcome"), None)
        assert gap_result is not None
        assert gap_result["is_structural_gap"] is True
        assert gap_result["confidence"] == "estimated"

    @pytest.mark.asyncio
    async def test_gap_node_does_not_call_simulation(self):
        dag = make_linear_dag_flow()
        params = _make_calibration_params(trust_offset=-0.8, node_id="welcome")
        orch = MagicMock()
        orch.run_state = AsyncMock()

        engine = CounterfactualEngine(simulation_orchestrator=orch)
        await engine.run(
            dag_config_path="p", dag_flow=dag,
            target_group="t", num_personas=2,
            baseline_journey_results=_make_journey_results(completed=False),
            baseline_completion_pct=50.0,
            calibration_params=params,
            structural_gap_ids=["welcome"],
        )

        orch.run_state.assert_not_called()

    @pytest.mark.asyncio
    async def test_gap_node_note_present(self):
        dag = make_linear_dag_flow()
        params = _make_calibration_params(trust_offset=-0.8, node_id="welcome")
        orch = MagicMock()
        orch.run_state = AsyncMock()

        engine = CounterfactualEngine(simulation_orchestrator=orch)
        report = await engine.run(
            dag_config_path="p", dag_flow=dag,
            target_group="t", num_personas=2,
            baseline_journey_results=_make_journey_results(),
            baseline_completion_pct=50.0,
            calibration_params=params,
            structural_gap_ids=["welcome"],
        )

        gap_result = next(r for r in report.node_counterfactuals if r["node_id"] == "welcome")
        assert "note" in gap_result
        assert "structural" in gap_result["note"].lower()


# ---------------------------------------------------------------------------
# Variant 3: All offsets below minimum threshold — empty report
# ---------------------------------------------------------------------------

class TestBelowThresholdOffsets:

    @pytest.mark.asyncio
    async def test_tiny_offset_skipped(self):
        """Offset = 0.05 < _MIN_OFFSET_MAGNITUDE (0.15) → no counterfactuals run."""
        dag = make_linear_dag_flow()
        params = CalibrationParams(
            scoring_anchor_offsets={
                "welcome": {"trust_offset": 0.05, "value_offset": 0.0, "clarity_offset": 0.0}
            },
        )
        orch = MagicMock()
        orch.run_state = AsyncMock()

        engine = CounterfactualEngine(simulation_orchestrator=orch)
        report = await engine.run(
            dag_config_path="p", dag_flow=dag,
            target_group="t", num_personas=2,
            baseline_journey_results=_make_journey_results(),
            baseline_completion_pct=50.0,
            calibration_params=params,
        )

        assert report.node_counterfactuals == []
        assert report.max_lift_pp == 0.0
        orch.run_state.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_offsets_produces_zero_lift(self):
        dag = make_linear_dag_flow()
        params = CalibrationParams()  # no offsets at all
        orch = MagicMock()
        orch.run_state = AsyncMock()

        engine = CounterfactualEngine(simulation_orchestrator=orch)
        report = await engine.run(
            dag_config_path="p", dag_flow=dag,
            target_group="t", num_personas=2,
            baseline_journey_results=_make_journey_results(),
            baseline_completion_pct=60.0,
            calibration_params=params,
        )

        assert report.node_counterfactuals == []
        assert report.max_achievable_completion_pct == report.baseline_completion_pct

    def test_summary_line_with_no_results(self):
        report = CounterfactualReport(
            baseline_completion_pct=60.0,
            max_achievable_completion_pct=60.0,
            max_lift_pp=0.0,
            node_counterfactuals=[],
            priority_order=[],
        )
        assert "No calibrated nodes" in report.summary_line()

    def test_to_dict_structure(self):
        report = CounterfactualReport(
            baseline_completion_pct=50.0,
            max_achievable_completion_pct=65.0,
            max_lift_pp=15.0,
            node_counterfactuals=[{"node_id": "welcome", "completion_lift_pp": 15.0}],
            priority_order=["welcome"],
        )
        d = report.to_dict()
        assert d["baseline_completion_pct"] == 50.0
        assert d["max_achievable_completion_pct"] == 65.0
        assert d["max_lift_pp"] == 15.0
        assert len(d["node_counterfactuals"]) == 1
        assert d["priority_order"] == ["welcome"]
