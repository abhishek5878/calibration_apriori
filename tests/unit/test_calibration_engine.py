"""
Unit tests for src/calibration/calibration_engine.py

Three variants:
  1. Converges in iteration 1  — delta < threshold → engine stops immediately
  2. Converges in iteration 3  — delta decreases 15% → 8% → 4.5% → stops
  3. Max iterations reached    — never converges, final params saved anyway

All mocking follows project conventions:
  - analytics connectors mocked as AsyncMock returning synthetic RawAnalyticsEvent lists
  - simulation_orchestrator mocked (AsyncMock)
  - TRIBEScorer mocked — TRIBE model never loaded
  - CalibrationConfigStore mocked to avoid filesystem I/O
"""

import asyncio
from datetime import datetime
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.calibration.models import (
    AnalyticsSourceConfig,
    CalibrationConfig,
    CalibrationParams,
    RawAnalyticsEvent,
)
from tests.conftest import make_linear_dag_flow


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_config(flow_id: str = "test_flow", max_iter: int = 5, threshold: float = 5.0) -> CalibrationConfig:
    return CalibrationConfig(
        flow_id=flow_id,
        analytics_sources=[
            AnalyticsSourceConfig(
                source_type="csv",
                credentials={"file_path": "/fake/events.csv"},
                date_range_days=30,
            )
        ],
        event_node_mapping={"welcome_viewed": "welcome", "plan_viewed": "plan_selection", "checkout_viewed": "checkout"},
        max_iterations=max_iter,
        convergence_threshold_pct=threshold,
        min_sample_size=2,  # low threshold so synthetic events pass
    )


def _make_analytics_events() -> List[RawAnalyticsEvent]:
    """Synthetic events: user u1 visits welcome → plan_selection, user u2 only visits welcome."""
    base = datetime(2026, 1, 1, 10, 0, 0)
    from datetime import timedelta
    return [
        RawAnalyticsEvent(event_name="welcome_viewed", user_id="u1", timestamp=base, source="csv"),
        RawAnalyticsEvent(event_name="plan_viewed",    user_id="u1", timestamp=base + timedelta(seconds=30), source="csv"),
        RawAnalyticsEvent(event_name="checkout_viewed", user_id="u1", timestamp=base + timedelta(seconds=90), source="csv"),
        RawAnalyticsEvent(event_name="welcome_viewed", user_id="u2", timestamp=base, source="csv"),
        # u2 drops off at welcome → welcome has 50% drop-off rate (1/2 users)
    ]


def _make_journey_results_optimistic() -> List[Dict[str, Any]]:
    """Simulation: both personas complete (0% drop-off) — too optimistic vs real 50%."""
    from tests.conftest import make_linear_dag_flow
    dag = make_linear_dag_flow()
    node_ids = list(dag.nodes.keys())

    results = []
    for uid in ["p1", "p2"]:
        decisions = []
        for nid in node_ids:
            decisions.append({
                "node_id": nid,
                "view_name": dag.nodes[nid].view_name,
                "node_type": dag.nodes[nid].node_type,
                "step_type": "MANDATORY",
                "selected_choice": "CONTINUE" if nid != node_ids[-1] else "COMPLETE",
                "decision_outcome": "CONTINUE" if nid != node_ids[-1] else "COMPLETE",
                "trust_score": 8, "clarity_score": 8, "value_perception_score": 8,
                "time_spent_seconds": 15, "emotional_state": "calm", "friction_points": [],
            })
        results.append({
            "persona_uuid": uid,
            "flow_id": dag.flow_id,
            "completed_flow": True,
            "path_taken": node_ids,
            "dropped_off_at_node": None,
            "decisions": decisions,
            "total_time_seconds": 45,
            "key_selections": {},
            "final_price_inr": None,
            "overall_monologue": "Completed.",
            "drop_off_reason": None,
            "persona": {"occupation": "Engineer", "age": 28, "zone": "Urban", "digital_literacy": 7,
                        "monthly_income_inr": 60000, "behavioral_archetype": "The Pragmatist",
                        "employer_type": "private", "purchasing_power_tier": "Mid"},
        })
    return results


def _make_journey_results_converged() -> List[Dict[str, Any]]:
    """
    Simulation matches real: 1 out of 2 personas drops at welcome (50% drop-off = real).
    """
    results = _make_journey_results_optimistic()
    # Make second persona drop off at welcome
    results[1]["completed_flow"] = False
    results[1]["dropped_off_at_node"] = "welcome"
    results[1]["decisions"] = [results[1]["decisions"][0]]  # only welcome node
    results[1]["decisions"][0]["selected_choice"] = "DROP_OFF"
    results[1]["decisions"][0]["decision_outcome"] = "DROP_OFF"
    return results


# ---------------------------------------------------------------------------
# Helper: collect all streaming events from the engine
# ---------------------------------------------------------------------------

async def _collect_events(engine, dag_config_path, dag_flow, orchestrator, target_group, **kwargs):
    events = []
    async for ev in engine.run_calibration(
        dag_config_path=dag_config_path,
        dag_flow=dag_flow,
        simulation_orchestrator=orchestrator,
        target_group=target_group,
        **kwargs,
    ):
        events.append(ev)
    return events


_STUB_STABILITY = {
    "completion_rate_mean_pct": 50.0,
    "completion_rate_std_pct": 0.0,
    "completion_rate_ci95_halfwidth_pct": 0.0,
    "ci95_lower": 50.0,
    "ci95_upper": 50.0,
    "n_batches": 3,
}


def _make_batched_return(journey_fn):
    """Wrap a journey_results list into the (journeys, sim_metrics, consistency, stability) tuple
    that _run_simulation_batched now returns. consistency=1.0 means always update."""
    from src.calibration.metrics_extractor import SimulatedMetricsExtractor
    extractor = SimulatedMetricsExtractor()

    async def _batched(*args, **kwargs):
        results = await journey_fn() if asyncio.iscoroutinefunction(journey_fn) else journey_fn()
        metrics = extractor.extract(results)
        return results, metrics, 1.0, _STUB_STABILITY

    return _batched


def _make_batched_side_effect(fn):
    """Wrap a side_effect coroutine into the _run_simulation_batched return shape."""
    from src.calibration.metrics_extractor import SimulatedMetricsExtractor
    extractor = SimulatedMetricsExtractor()

    async def _batched(*args, **kwargs):
        results = await fn(*args, **kwargs)
        metrics = extractor.extract(results)
        return results, metrics, 1.0, _STUB_STABILITY

    return _batched


# ---------------------------------------------------------------------------
# Variant 1: Converges in iteration 1
# ---------------------------------------------------------------------------

class TestConvergesIter1:
    @pytest.mark.asyncio
    async def test_emits_converged_event(self):
        from src.calibration.calibration_engine import CalibrationEngine

        config = _make_config(max_iter=5, threshold=5.0)
        dag = make_linear_dag_flow()

        engine = CalibrationEngine()

        # Mock all I/O
        with (
            patch.object(engine._config_store, "load", return_value=config),
            patch.object(engine._config_store, "save"),
            patch.object(engine._config_store, "save_run_result"),
            patch.object(engine, "_fetch_all_analytics", new=AsyncMock(return_value=_make_analytics_events())),
            patch.object(engine, "_run_simulation_batched",
                         new=_make_batched_return(lambda: _make_journey_results_converged())),
        ):
            events = await _collect_events(
                engine,
                dag_config_path="product_flow/test/dag_config.json",
                dag_flow=dag,
                orchestrator=None,
                target_group="test users",
                num_personas=2,
            )

        event_types = [e.type for e in events]
        assert "calibration_started" in event_types
        assert "analytics_fetched" in event_types
        assert "simulation_complete" in event_types
        assert "delta_computed" in event_types
        # With converged simulation, should stop after 1 iteration
        assert "converged" in event_types
        assert "max_iterations_reached" not in event_types

    @pytest.mark.asyncio
    async def test_no_params_update_when_converged(self):
        from src.calibration.calibration_engine import CalibrationEngine

        config = _make_config(max_iter=5, threshold=5.0)
        dag = make_linear_dag_flow()
        engine = CalibrationEngine()
        save_mock = MagicMock()

        with (
            patch.object(engine._config_store, "load", return_value=config),
            patch.object(engine._config_store, "save", save_mock),
            patch.object(engine._config_store, "save_run_result"),
            patch.object(engine, "_fetch_all_analytics", new=AsyncMock(return_value=_make_analytics_events())),
            patch.object(engine, "_run_simulation_batched",
                         new=_make_batched_return(lambda: _make_journey_results_converged())),
        ):
            await _collect_events(engine, "p", dag, None, "test")

        # save() should NOT be called (converged immediately, params not updated)
        save_mock.assert_not_called()


# ---------------------------------------------------------------------------
# Variant 2: Converges in iteration 3
# ---------------------------------------------------------------------------

class TestConvergesIter3:
    @pytest.mark.asyncio
    async def test_iterates_until_convergence(self):
        from src.calibration.calibration_engine import CalibrationEngine

        config = _make_config(max_iter=5, threshold=5.0)
        dag = make_linear_dag_flow()
        engine = CalibrationEngine()

        # First 2 iterations: optimistic (high delta). Third: converged.
        # We mock _run_simulation_batched directly (returns journeys, metrics, consistency).
        from src.calibration.metrics_extractor import SimulatedMetricsExtractor
        _extractor = SimulatedMetricsExtractor()
        call_count = 0

        async def mock_batched(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            results = (
                _make_journey_results_optimistic() if call_count < 3
                else _make_journey_results_converged()
            )
            return results, _extractor.extract(results), 1.0, _STUB_STABILITY

        with (
            patch.object(engine._config_store, "load", return_value=config),
            patch.object(engine._config_store, "save"),
            patch.object(engine._config_store, "save_run_result"),
            patch.object(engine, "_fetch_all_analytics", new=AsyncMock(return_value=_make_analytics_events())),
            patch.object(engine, "_run_simulation_batched", new=mock_batched),
        ):
            events = await _collect_events(engine, "p", dag, None, "test")

        assert call_count == 3
        event_types = [e.type for e in events]
        assert "converged" in event_types
        # Should have 3 simulation_complete events
        assert sum(1 for e in events if e.type == "simulation_complete") == 3

    @pytest.mark.asyncio
    async def test_params_saved_on_non_converged_iterations(self):
        from src.calibration.calibration_engine import CalibrationEngine

        config = _make_config(max_iter=5, threshold=5.0)
        dag = make_linear_dag_flow()
        engine = CalibrationEngine()
        from src.calibration.metrics_extractor import SimulatedMetricsExtractor
        _extractor = SimulatedMetricsExtractor()
        save_mock = MagicMock()
        call_count = 0

        async def mock_batched(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            results = (
                _make_journey_results_converged() if call_count >= 3
                else _make_journey_results_optimistic()
            )
            return results, _extractor.extract(results), 1.0, _STUB_STABILITY

        with (
            patch.object(engine._config_store, "load", return_value=config),
            patch.object(engine._config_store, "save", save_mock),
            patch.object(engine._config_store, "save_run_result"),
            patch.object(engine, "_fetch_all_analytics", new=AsyncMock(return_value=_make_analytics_events())),
            patch.object(engine, "_run_simulation_batched", new=mock_batched),
        ):
            await _collect_events(engine, "p", dag, None, "test")

        # save() called once per non-converged iteration (2 times: iter 1 and 2)
        assert save_mock.call_count == 2


# ---------------------------------------------------------------------------
# Variant 3: Max iterations reached without convergence
# ---------------------------------------------------------------------------

class TestMaxIterationsReached:
    @pytest.mark.asyncio
    async def test_emits_max_iterations_event(self):
        from src.calibration.calibration_engine import CalibrationEngine

        config = _make_config(max_iter=3, threshold=5.0)
        dag = make_linear_dag_flow()
        engine = CalibrationEngine()

        from src.calibration.metrics_extractor import SimulatedMetricsExtractor
        _extractor = SimulatedMetricsExtractor()
        _results = _make_journey_results_optimistic()
        _metrics = _extractor.extract(_results)

        async def _always_optimistic(*a, **kw):
            return _results, _metrics, 1.0, _STUB_STABILITY

        with (
            patch.object(engine._config_store, "load", return_value=config),
            patch.object(engine._config_store, "save"),
            patch.object(engine._config_store, "save_run_result"),
            patch.object(engine, "_fetch_all_analytics", new=AsyncMock(return_value=_make_analytics_events())),
            patch.object(engine, "_run_simulation_batched", new=_always_optimistic),
        ):
            events = await _collect_events(engine, "p", dag, None, "test")

        event_types = [e.type for e in events]
        assert "max_iterations_reached" in event_types
        assert "converged" not in event_types
        assert sum(1 for e in events if e.type == "simulation_complete") == 3

    @pytest.mark.asyncio
    async def test_ga_escape_triggered_after_two_epoch_plateaus(self):
        """
        In auto mode (iteration > 2 → epoch mode), when epoch_calibrator.step()
        returns plateau_detected=True for 2 consecutive iterations, the engine
        should emit ga_generation_complete with status="escape_started".
        """
        from src.calibration.calibration_engine import CalibrationEngine
        from src.calibration.models import EpochRecord
        from src.calibration.metrics_extractor import SimulatedMetricsExtractor
        from unittest.mock import patch

        config = _make_config(max_iter=8, threshold=5.0)
        dag = make_linear_dag_flow()
        engine = CalibrationEngine()
        _extractor = SimulatedMetricsExtractor()
        _results = _make_journey_results_optimistic()
        _metrics = _extractor.extract(_results)

        async def _always_optimistic(*a, **kw):
            return _results, _metrics, 1.0, _STUB_STABILITY

        plateau_record = EpochRecord(
            epoch=3, loss=25.0, prev_loss=25.0, delta_loss=0.0,
            learning_rate=0.08, plateau_detected=True,
        )

        with (
            patch.object(engine._config_store, "load", return_value=config),
            patch.object(engine._config_store, "save"),
            patch.object(engine._config_store, "save_run_result"),
            patch.object(engine, "_fetch_all_analytics", new=AsyncMock(return_value=_make_analytics_events())),
            patch.object(engine, "_run_simulation_batched", new=_always_optimistic),
            # Epoch calibrator always reports plateau
            patch("src.calibration.calibration_engine.epoch_calibrator") as mock_epoch,
        ):
            mock_epoch.reset.return_value = None
            mock_epoch.step.return_value = (_make_journey_results_optimistic, plateau_record)
            # Make step return a valid CalibrationParams as first element
            mock_epoch.step.return_value = (CalibrationParams(), plateau_record)

            events = await _collect_events(
                engine, "p", dag, None, "test",
                mode="auto",
                num_personas=2,
            )

        ga_events = [e for e in events if e.type == "ga_generation_complete"]
        assert len(ga_events) >= 1, "Expected at least one ga_generation_complete event"
        escape_started = [e for e in ga_events if e.data.get("status") == "escape_started"]
        assert len(escape_started) >= 1, "Expected ga_generation_complete with status=escape_started"
        assert escape_started[0].data["consecutive_plateaus"] == 2
        assert escape_started[0].data["population_size"] == 3

    @pytest.mark.asyncio
    async def test_converged_false_in_run_record(self):
        from src.calibration.calibration_engine import CalibrationEngine
        from src.calibration.metrics_extractor import SimulatedMetricsExtractor
        from src.calibration.models import CalibrationRun

        config = _make_config(max_iter=2, threshold=5.0)
        dag = make_linear_dag_flow()
        engine = CalibrationEngine()
        saved_runs = []
        _extractor = SimulatedMetricsExtractor()
        _results = _make_journey_results_optimistic()
        _metrics = _extractor.extract(_results)

        async def _always_optimistic(*a, **kw):
            return _results, _metrics, 1.0, _STUB_STABILITY

        def capture_run(path, run):
            saved_runs.append(run)

        with (
            patch.object(engine._config_store, "load", return_value=config),
            patch.object(engine._config_store, "save"),
            patch.object(engine._config_store, "save_run_result", side_effect=capture_run),
            patch.object(engine, "_fetch_all_analytics", new=AsyncMock(return_value=_make_analytics_events())),
            patch.object(engine, "_run_simulation_batched", new=_always_optimistic),
        ):
            await _collect_events(engine, "p", dag, None, "test")

        assert all(not run.converged for run in saved_runs)
        assert len(saved_runs) == 2  # one per iteration
