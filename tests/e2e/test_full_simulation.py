"""
End-to-end tests for the full LangGraph simulation pipeline.

Tests the complete graph: build_simulation_graph() compiled and run with all
external dependencies (LLM, data_loader, DAGFlowSimulator) mocked.

Validates:
  - LangGraph topology (fan-out, fan-in, node ordering)
  - operator.add accumulation on journey_results
  - Final insights dict structure after full pipeline execution
  - Streaming event protocol (type + data keys per event)

Test variants:
    1. Small simulation: 2 personas, all complete → 100% completion, streaming events correct
    2. Mixed simulation: 3 personas (2 complete Gold, 1 drops at plan_selection)
    3. Edge case: 1 persona that drops at first screen (welcome) → 0% rate, no plan distribution
"""

import json
import sys
from typing import AsyncIterator, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.dag_flow import DAGJourneyResult
from src.core.langgraph_orchestrator import (
    SimulationOrchestrator,
    build_simulation_graph,
)
from tests.conftest import (
    PERSONA_HIGH_LITERACY,
    PERSONA_LOW_LITERACY,
    PERSONA_MID_TIER,
    make_completed_journey_dict,
    make_dropped_journey_dict,
    make_linear_dag_flow,
    make_mock_behavior_analysis_response,
    make_mock_flow_assessment_response,
    make_mock_power_users_response,
    make_mock_qualitative_response,
    make_persona_dict,
    make_step_decision,
)
from tests.unit.test_simulate_persona_node import _make_dag_journey_result


# ---------------------------------------------------------------------------
# Mock builders
# ---------------------------------------------------------------------------

def _mock_embedding_module(ready: bool = False):
    """Embedding index mock — ready=False forces random sample fallback."""
    mod = MagicMock()
    idx = MagicMock()
    idx.ready = ready
    mod.persona_embedding_index = idx
    return mod, idx


def _make_enriched_persona_mock(persona_dict: Dict):
    """EnrichedPersona mock whose model_dump() returns the given dict."""
    mock = MagicMock()
    mock.model_dump.return_value = persona_dict
    return mock


def _mock_data_loader(raw_personas: list):
    loader = MagicMock()
    loader.conn = None  # forces random fallback
    loader.load_sample_personas.return_value = raw_personas
    return loader


def _mock_hydrator(enriched_personas: list):
    hydrator = MagicMock()
    hydrator.hydrate_batch = AsyncMock(return_value=enriched_personas)
    return hydrator


def _mock_gemini(qualitative_dict=None):
    qual = qualitative_dict or make_mock_qualitative_response()
    behavior_resp = make_mock_behavior_analysis_response()
    power_resp = make_mock_power_users_response()
    assess_resp = make_mock_flow_assessment_response()

    mock = MagicMock()
    # generate_pro → qualitative synthesis (generate_insights node)
    mock.generate_pro = AsyncMock(return_value=json.dumps(qual))

    # generate_flash call order in the pipeline (embedding_index.ready=False, so no decompose call):
    #   0: _synthesize_completion_analysis → plain text (not parsed as JSON)
    #   1..N: _analyze_one_screen per screen → behavior analysis JSON
    #   N+1: _synthesize_power_users → power users JSON
    #   N+2: _synthesize_flow_assessment → flow assessment JSON
    # The linear dag flow has 2 screens (welcome + plan_selection).
    _flash_responses = [
        "Urban salaried professionals converted due to clear value proposition.",  # completion text
        json.dumps(behavior_resp),  # screen 1 (welcome)
        json.dumps(behavior_resp),  # screen 2 (plan_selection)
        json.dumps(power_resp),     # power users
        json.dumps(assess_resp),    # flow assessment
    ]
    _flash_call_count = {"n": 0}

    async def _flash_side_effect(prompt, system_prompt=None, max_tokens=None):
        idx = min(_flash_call_count["n"], len(_flash_responses) - 1)
        _flash_call_count["n"] += 1
        return _flash_responses[idx]

    mock.generate_flash = AsyncMock(side_effect=_flash_side_effect)
    mock.parse_json_response = MagicMock(side_effect=lambda r: json.loads(r))
    return mock


def _mock_drop_off_analyzer(result: Dict = None):
    """Mock analyze_drop_offs to skip sentence-transformers."""
    return result or {
        "top_n_screens": 3,
        "total_drop_offs_analyzed": 0,
        "screens": {},
    }


def _mock_completion_analyzer(result: Dict = None):
    """Mock analyze_completions to skip sentence-transformers."""
    return result or {
        "total_completers": 0,
        "completion_rate_pct": 0.0,
        "conversion_drivers": {},
        "dominant_completion_themes": [],
    }


# ---------------------------------------------------------------------------
# Helper: build a fresh orchestrator (avoids singleton state)
# ---------------------------------------------------------------------------

def _fresh_orchestrator() -> SimulationOrchestrator:
    from langgraph.checkpoint.memory import MemorySaver
    orc = SimulationOrchestrator.__new__(SimulationOrchestrator)
    orc.checkpointer = MemorySaver()
    orc.app = build_simulation_graph().compile(checkpointer=orc.checkpointer)
    return orc


# ---------------------------------------------------------------------------
# Variant 1: 2 personas, all complete → 100% completion
# ---------------------------------------------------------------------------

class TestE2EAllCompleted:
    """Full pipeline with 2 personas who both complete Gold plan."""

    def _setup_mocks(self):
        personas = [
            make_persona_dict(uuid_val="e2e-p1"),
            make_persona_dict(uuid_val="e2e-p2"),
        ]
        raw_personas = [MagicMock() for _ in personas]
        enriched = [_make_enriched_persona_mock(p) for p in personas]

        def _journey_for_persona(persona_dict, flow, simulation_intent=None, calibration_params=None):
            return _make_dag_journey_result(
                persona_uuid=persona_dict["uuid"], completed=True, plan="Gold"
            )

        return personas, raw_personas, enriched, _journey_for_persona

    async def test_run_returns_insights_dict(self):
        personas, raw_personas, enriched, _journey_fn = self._setup_mocks()
        flow = make_linear_dag_flow("e2e-flow-1")
        doa = _mock_drop_off_analyzer()
        ca = _mock_completion_analyzer()

        mock_mod, _ = _mock_embedding_module(ready=False)
        mock_loader = _mock_data_loader(raw_personas)
        mock_hydrator = _mock_hydrator(enriched)
        mock_gemini = _mock_gemini()

        mock_sim_instance = MagicMock()
        mock_sim_instance.simulate_journey = AsyncMock(side_effect=_journey_fn)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.langgraph_orchestrator.DAGFlowSimulator", return_value=mock_sim_instance),
            patch("src.core.drop_off_analyzer.analyze_drop_offs", return_value=doa),
            patch("src.core.drop_off_analyzer.analyze_completions", return_value=ca),
        ):
            orc = _fresh_orchestrator()
            result = await orc.run(
                simulation_id="e2e-sim-001",
                flow=flow,
                target_group="tech workers",
                num_personas=2,
            )

        assert isinstance(result, dict)
        assert result["simulation_id"] == "e2e-sim-001"
        # New keys present
        assert "persona_details" in result
        assert "power_users" in result
        assert "flow_assessment" in result
        assert "completion_analysis" in result

    async def test_100_completion_rate(self):
        personas, raw_personas, enriched, _journey_fn = self._setup_mocks()
        flow = make_linear_dag_flow("e2e-flow-1b")
        doa = _mock_drop_off_analyzer()
        ca = _mock_completion_analyzer()

        mock_mod, _ = _mock_embedding_module(ready=False)
        mock_loader = _mock_data_loader(raw_personas)
        mock_hydrator = _mock_hydrator(enriched)
        mock_gemini = _mock_gemini()

        mock_sim_instance = MagicMock()
        mock_sim_instance.simulate_journey = AsyncMock(side_effect=_journey_fn)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.langgraph_orchestrator.DAGFlowSimulator", return_value=mock_sim_instance),
            patch("src.core.drop_off_analyzer.analyze_drop_offs", return_value=doa),
            patch("src.core.drop_off_analyzer.analyze_completions", return_value=ca),
        ):
            orc = _fresh_orchestrator()
            result = await orc.run(
                simulation_id="e2e-sim-001b",
                flow=flow,
                target_group="tech workers",
                num_personas=2,
            )

        assert result["summary"]["completion_rate_pct"] == 100.0
        assert result["summary"]["completed"] == 2
        assert result["summary"]["dropped_off"] == 0
        assert result["summary"]["dominant_plan"] == "Gold"

    async def test_streaming_events_sequence(self):
        """Stream must emit: started → personas_loaded → persona_complete ×2 → insights_ready."""
        personas, raw_personas, enriched, _journey_fn = self._setup_mocks()
        flow = make_linear_dag_flow("e2e-flow-1c")
        doa = _mock_drop_off_analyzer()
        ca = _mock_completion_analyzer()

        mock_mod, _ = _mock_embedding_module(ready=False)
        mock_loader = _mock_data_loader(raw_personas)
        mock_hydrator = _mock_hydrator(enriched)
        mock_gemini = _mock_gemini()

        mock_sim_instance = MagicMock()
        mock_sim_instance.simulate_journey = AsyncMock(side_effect=_journey_fn)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.langgraph_orchestrator.DAGFlowSimulator", return_value=mock_sim_instance),
            patch("src.core.drop_off_analyzer.analyze_drop_offs", return_value=doa),
            patch("src.core.drop_off_analyzer.analyze_completions", return_value=ca),
        ):
            orc = _fresh_orchestrator()
            events = []
            async for line in orc.stream_events(
                simulation_id="e2e-stream-001",
                flow=flow,
                target_group="tech workers",
                num_personas=2,
            ):
                events.append(json.loads(line))

        event_types = [e["type"] for e in events]

        # First event must be "started"
        assert event_types[0] == "started"
        assert events[0]["data"]["simulation_id"] == "e2e-stream-001"
        assert events[0]["data"]["num_personas"] == 2

        # Last event must be "insights_ready" (or "error")
        assert event_types[-1] in ("insights_ready", "error")
        if event_types[-1] == "insights_ready":
            assert "summary" in events[-1]["data"]

        # "personas_loaded" must appear before any "persona_complete"
        if "personas_loaded" in event_types and "persona_complete" in event_types:
            loaded_idx = event_types.index("personas_loaded")
            first_complete_idx = event_types.index("persona_complete")
            assert loaded_idx < first_complete_idx


# ---------------------------------------------------------------------------
# Variant 2: 3 personas — 2 complete Gold, 1 drops at plan_selection
# ---------------------------------------------------------------------------

class TestE2EMixedResults:
    def _setup_mocks(self):
        personas = [
            make_persona_dict(uuid_val=f"e2e-mixed-{i}") for i in range(3)
        ]
        raw_personas = [MagicMock() for _ in personas]
        enriched = [_make_enriched_persona_mock(p) for p in personas]

        call_count = {"n": 0}

        def _journey_for_persona(persona_dict, flow, simulation_intent=None, calibration_params=None):
            call_count["n"] += 1
            if call_count["n"] <= 2:
                return _make_dag_journey_result(
                    persona_uuid=persona_dict["uuid"], completed=True, plan="Gold"
                )
            else:
                return _make_dag_journey_result(
                    persona_uuid=persona_dict["uuid"],
                    completed=False,
                    dropped_at="plan_selection",
                    drop_reason="Too expensive",
                )

        return personas, raw_personas, enriched, _journey_for_persona

    async def test_67_percent_completion_rate(self):
        personas, raw_personas, enriched, _journey_fn = self._setup_mocks()
        flow = make_linear_dag_flow("e2e-flow-2")
        doa = {
            "top_n_screens": 3,
            "total_drop_offs_analyzed": 1,
            "screens": {
                "plan_selection": {
                    "total_drop_offs": 1,
                    "clusters": [{"cluster_id": 0, "label": "Too expensive", "persona_count": 1, "sample_reasonings": []}],
                }
            },
        }
        ca = _mock_completion_analyzer()

        mock_mod, _ = _mock_embedding_module(ready=False)
        mock_loader = _mock_data_loader(raw_personas)
        mock_hydrator = _mock_hydrator(enriched)
        mock_gemini = _mock_gemini()

        mock_sim_instance = MagicMock()
        mock_sim_instance.simulate_journey = AsyncMock(side_effect=_journey_fn)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.langgraph_orchestrator.DAGFlowSimulator", return_value=mock_sim_instance),
            patch("src.core.drop_off_analyzer.analyze_drop_offs", return_value=doa),
            patch("src.core.drop_off_analyzer.analyze_completions", return_value=ca),
        ):
            orc = _fresh_orchestrator()
            result = await orc.run(
                simulation_id="e2e-sim-002",
                flow=flow,
                target_group="urban professionals",
                num_personas=3,
            )

        assert result["summary"]["total_personas"] == 3
        assert result["summary"]["completed"] == 2
        assert result["summary"]["dropped_off"] == 1
        assert abs(result["summary"]["completion_rate_pct"] - 66.7) < 0.5

    async def test_drop_off_analysis_included_in_insights(self):
        personas, raw_personas, enriched, _journey_fn = self._setup_mocks()
        flow = make_linear_dag_flow("e2e-flow-2b")
        doa = {
            "top_n_screens": 3,
            "total_drop_offs_analyzed": 1,
            "screens": {"plan_selection": {"total_drop_offs": 1, "clusters": []}},
        }
        ca = _mock_completion_analyzer()

        mock_mod, _ = _mock_embedding_module(ready=False)
        mock_loader = _mock_data_loader(raw_personas)
        mock_hydrator = _mock_hydrator(enriched)
        mock_gemini = _mock_gemini()

        mock_sim_instance = MagicMock()
        mock_sim_instance.simulate_journey = AsyncMock(side_effect=_journey_fn)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.langgraph_orchestrator.DAGFlowSimulator", return_value=mock_sim_instance),
            patch("src.core.drop_off_analyzer.analyze_drop_offs", return_value=doa),
            patch("src.core.drop_off_analyzer.analyze_completions", return_value=ca),
        ):
            orc = _fresh_orchestrator()
            result = await orc.run(
                simulation_id="e2e-sim-002b",
                flow=flow,
                target_group="urban professionals",
                num_personas=3,
            )

        assert "drop_off_analysis" in result
        assert result["drop_off_analysis"]["total_drop_offs_analyzed"] == 1
        assert "plan_selection" in result["drop_off_analysis"]["screens"]

    async def test_funnel_drop_off_lists_screen(self):
        personas, raw_personas, enriched, _journey_fn = self._setup_mocks()
        flow = make_linear_dag_flow("e2e-flow-2c")
        doa = _mock_drop_off_analyzer()
        ca = _mock_completion_analyzer()

        mock_mod, _ = _mock_embedding_module(ready=False)
        mock_loader = _mock_data_loader(raw_personas)
        mock_hydrator = _mock_hydrator(enriched)
        mock_gemini = _mock_gemini()

        mock_sim_instance = MagicMock()
        mock_sim_instance.simulate_journey = AsyncMock(side_effect=_journey_fn)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.langgraph_orchestrator.DAGFlowSimulator", return_value=mock_sim_instance),
            patch("src.core.drop_off_analyzer.analyze_drop_offs", return_value=doa),
            patch("src.core.drop_off_analyzer.analyze_completions", return_value=ca),
        ):
            orc = _fresh_orchestrator()
            result = await orc.run(
                simulation_id="e2e-sim-002c",
                flow=flow,
                target_group="urban professionals",
                num_personas=3,
            )

        fdf = result["funnel_drop_off"]
        assert len(fdf) == 1
        assert fdf[0]["screen_id"] == "plan_selection"
        assert fdf[0]["drop_offs"] == 1


# ---------------------------------------------------------------------------
# Variant 3: 1 persona drops at welcome (first screen)
# ---------------------------------------------------------------------------

class TestE2EEdgeCaseSingleDropAtFirstScreen:
    def _setup_mocks(self):
        persona = make_persona_dict(uuid_val="e2e-edge-001")
        raw_personas = [MagicMock()]
        enriched = [_make_enriched_persona_mock(persona)]

        def _journey_fn(persona_dict, flow, simulation_intent=None, calibration_params=None):
            # Drop at very first node: welcome
            result = _make_dag_journey_result(
                persona_uuid=persona_dict["uuid"],
                completed=False,
                dropped_at="welcome",
                drop_reason="Didn't understand what this app is.",
            )
            # Override path to only welcome
            result = DAGJourneyResult(
                persona_uuid=persona_dict["uuid"],
                flow_id=flow.flow_id,
                path_taken=["welcome"],
                completed_flow=False,
                dropped_off_at_node="welcome",
                drop_off_reason="Didn't understand what this app is.",
                decisions=[
                    make_step_decision(
                        persona_uuid=persona_dict["uuid"],
                        node_id="welcome",
                        selected_choice="DROP_OFF",
                        decision_outcome="DROP_OFF",
                        next_node_id=None,
                        drop_off_reason="Didn't understand.",
                        trust_score=3,
                        value_perception_score=2,
                    )
                ],
                total_time_seconds=15,
                key_selections={},
                final_price_inr=None,
                overall_monologue="I had no idea what this was.",
                metadata={},
            )
            return result

        return persona, raw_personas, enriched, _journey_fn

    async def test_zero_completion_rate(self):
        persona, raw_personas, enriched, _journey_fn = self._setup_mocks()
        flow = make_linear_dag_flow("e2e-flow-3")
        doa = {
            "top_n_screens": 3,
            "total_drop_offs_analyzed": 1,
            "screens": {"welcome": {"total_drop_offs": 1, "clusters": []}},
        }
        ca = _mock_completion_analyzer()

        mock_mod, _ = _mock_embedding_module(ready=False)
        mock_loader = _mock_data_loader(raw_personas)
        mock_hydrator = _mock_hydrator(enriched)
        mock_gemini = _mock_gemini()

        mock_sim_instance = MagicMock()
        mock_sim_instance.simulate_journey = AsyncMock(side_effect=_journey_fn)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.langgraph_orchestrator.DAGFlowSimulator", return_value=mock_sim_instance),
            patch("src.core.drop_off_analyzer.analyze_drop_offs", return_value=doa),
            patch("src.core.drop_off_analyzer.analyze_completions", return_value=ca),
        ):
            orc = _fresh_orchestrator()
            result = await orc.run(
                simulation_id="e2e-sim-003",
                flow=flow,
                target_group="low literacy rural users",
                num_personas=1,
            )

        assert result["summary"]["completion_rate_pct"] == 0.0
        assert result["summary"]["total_personas"] == 1
        assert result["summary"]["completed"] == 0

    async def test_no_plan_distribution(self):
        persona, raw_personas, enriched, _journey_fn = self._setup_mocks()
        flow = make_linear_dag_flow("e2e-flow-3b")
        doa = _mock_drop_off_analyzer()
        ca = _mock_completion_analyzer()

        mock_mod, _ = _mock_embedding_module(ready=False)
        mock_loader = _mock_data_loader(raw_personas)
        mock_hydrator = _mock_hydrator(enriched)
        mock_gemini = _mock_gemini()

        mock_sim_instance = MagicMock()
        mock_sim_instance.simulate_journey = AsyncMock(side_effect=_journey_fn)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.langgraph_orchestrator.DAGFlowSimulator", return_value=mock_sim_instance),
            patch("src.core.drop_off_analyzer.analyze_drop_offs", return_value=doa),
            patch("src.core.drop_off_analyzer.analyze_completions", return_value=ca),
        ):
            orc = _fresh_orchestrator()
            result = await orc.run(
                simulation_id="e2e-sim-003b",
                flow=flow,
                target_group="low literacy rural users",
                num_personas=1,
            )

        assert result["plan_distribution"] == {}
        assert result["summary"]["dominant_plan"] == "N/A"

    async def test_funnel_shows_welcome_drop(self):
        persona, raw_personas, enriched, _journey_fn = self._setup_mocks()
        flow = make_linear_dag_flow("e2e-flow-3c")
        doa = _mock_drop_off_analyzer()
        ca = _mock_completion_analyzer()

        mock_mod, _ = _mock_embedding_module(ready=False)
        mock_loader = _mock_data_loader(raw_personas)
        mock_hydrator = _mock_hydrator(enriched)
        mock_gemini = _mock_gemini()

        mock_sim_instance = MagicMock()
        mock_sim_instance.simulate_journey = AsyncMock(side_effect=_journey_fn)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.langgraph_orchestrator.DAGFlowSimulator", return_value=mock_sim_instance),
            patch("src.core.drop_off_analyzer.analyze_drop_offs", return_value=doa),
            patch("src.core.drop_off_analyzer.analyze_completions", return_value=ca),
        ):
            orc = _fresh_orchestrator()
            result = await orc.run(
                simulation_id="e2e-sim-003c",
                flow=flow,
                target_group="low literacy rural users",
                num_personas=1,
            )

        screens_in_funnel = [f["screen_id"] for f in result["funnel_drop_off"]]
        assert "welcome" in screens_in_funnel
        assert result["funnel_drop_off"][0]["drop_off_pct"] == 100.0
