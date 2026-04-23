"""
Unit tests for analyze_user_behavior LangGraph node.

Node: analyze_user_behavior
Role: For each screen in the flow, aggregate behavioral data from journey_results
      (trust/clarity/value scores, monologues, friction points, drop-off clusters)
      and call generate_flash() to produce per-screen usability research findings.
      Returns early (empty dict) when flow has no nodes or journey_results is empty.

Input shape (SimulationState subset used):
    state["flow"].nodes              — Dict[str, DAGNode]
    state["journey_results"]         — List[Dict]
    state["drop_off_analysis"]       — Dict (screens with clusters)
    state["completion_analysis"]     — Dict (conversion_drivers per screen)

Output shape:
    {
        "behavior_analysis": {
            "<screen_id>": {
                "primary_task": str,
                "task_success_rate": float,
                "behavioral_observations": [str],
                "confusion_signals": [str],
                "decision_drivers": [str],
                "verbatim_reactions": [str],
                "segment_differences": [str],
                "screen_verdict": str,
            }
            # OR on LLM failure:
            "<screen_id>": {"analysis_error": str}
        }
    }

Test variants:
    1. No nodes in flow → {"behavior_analysis": {}} (no LLM)
    2. No journey results → {"behavior_analysis": {}} (no LLM)
    3. Two screens, LLM succeeds for both → valid JSON parsed per screen
    4. LLM fails for one screen → per-screen fallback, other screen still succeeds
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.dag_flow import DAGFlow, DAGNode, DAGChoice
from src.core.langgraph_orchestrator import analyze_user_behavior
from tests.conftest import (
    make_linear_dag_flow,
    make_journey_results,
    make_completed_journey_dict,
    make_dropped_journey_dict,
    make_mock_behavior_analysis_response,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_state(
    flow=None,
    journey_results=None,
    drop_off_analysis=None,
    completion_analysis=None,
) -> dict:
    return {
        "simulation_id": "sim-behavior-test",
        "flow": flow or make_linear_dag_flow("behavior-flow"),
        "target_group": "urban tech workers",
        "num_personas": 5,
        "max_concurrent": 3,
        "expected_completion_rate_pct": None,
        "simulation_intent": None,
        "personas": [],
        "journey_results": journey_results if journey_results is not None else make_journey_results(n_completed=3, n_dropped=2),
        "drop_off_analysis": drop_off_analysis or {
            "top_n_screens": 3,
            "total_drop_offs_analyzed": 2,
            "screens": {
                "plan_selection": {
                    "total_drop_offs": 2,
                    "clusters": [{"cluster_id": 0, "label": "Price too high", "persona_count": 2, "sample_reasonings": ["Too expensive"]}],
                }
            },
        },
        "completion_analysis": completion_analysis or {
            "total_completers": 3,
            "completion_rate_pct": 60.0,
            "conversion_drivers": {},
            "dominant_completion_themes": [],
        },
        "behavior_analysis": {},
        "insights": {},
    }


def _empty_flow_state() -> dict:
    flow = DAGFlow(
        flow_id="empty-flow",
        flow_name="Empty Flow",
        start_node_id="nonexistent",
        nodes={},
    )
    return _build_state(flow=flow)


# ---------------------------------------------------------------------------
# Variant 1: No nodes in flow → returns empty behavior_analysis immediately
# ---------------------------------------------------------------------------

class TestNoNodes:
    async def test_empty_flow_returns_empty_behavior_analysis(self):
        state = _empty_flow_state()
        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await analyze_user_behavior(state)

        assert "behavior_analysis" in output
        assert output["behavior_analysis"] == {}

    async def test_llm_not_called_when_no_nodes(self):
        state = _empty_flow_state()
        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            await analyze_user_behavior(state)

        mock_gemini.generate_flash.assert_not_called()


# ---------------------------------------------------------------------------
# Variant 2: No journey results → returns empty behavior_analysis immediately
# ---------------------------------------------------------------------------

class TestNoJourneyResults:
    async def test_empty_journey_returns_empty_behavior_analysis(self):
        state = _build_state(journey_results=[])
        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await analyze_user_behavior(state)

        assert output["behavior_analysis"] == {}

    async def test_llm_not_called_when_no_journeys(self):
        state = _build_state(journey_results=[])
        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            await analyze_user_behavior(state)

        mock_gemini.generate_flash.assert_not_called()


# ---------------------------------------------------------------------------
# Variant 3: Two screens succeed, valid JSON parsed
# ---------------------------------------------------------------------------

class TestTwoScreensLLMSucceeds:
    async def test_behavior_analysis_has_all_screen_ids(self):
        state = _build_state()
        resp = make_mock_behavior_analysis_response()

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value=json.dumps(resp))
        mock_gemini.parse_json_response = MagicMock(side_effect=lambda r: json.loads(r))

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await analyze_user_behavior(state)

        ba = output["behavior_analysis"]
        flow_node_ids = set(make_linear_dag_flow("behavior-flow").nodes.keys())
        assert set(ba.keys()) == flow_node_ids

    async def test_each_screen_has_required_keys(self):
        state = _build_state()
        resp = make_mock_behavior_analysis_response()

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value=json.dumps(resp))
        mock_gemini.parse_json_response = MagicMock(side_effect=lambda r: json.loads(r))

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await analyze_user_behavior(state)

        for screen_id, data in output["behavior_analysis"].items():
            if "analysis_error" not in data:
                assert "primary_task" in data
                assert "task_success_rate" in data
                assert "behavioral_observations" in data
                assert "screen_verdict" in data

    async def test_llm_called_once_per_screen(self):
        state = _build_state()
        resp = make_mock_behavior_analysis_response()
        flow = make_linear_dag_flow("behavior-flow")
        n_screens = len(flow.nodes)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value=json.dumps(resp))
        mock_gemini.parse_json_response = MagicMock(side_effect=lambda r: json.loads(r))

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            await analyze_user_behavior(state)

        assert mock_gemini.generate_flash.call_count == n_screens

    async def test_task_success_rate_present(self):
        state = _build_state()
        resp = make_mock_behavior_analysis_response()

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value=json.dumps(resp))
        mock_gemini.parse_json_response = MagicMock(side_effect=lambda r: json.loads(r))

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await analyze_user_behavior(state)

        for screen_id, data in output["behavior_analysis"].items():
            if "analysis_error" not in data:
                assert isinstance(data["task_success_rate"], (int, float))


# ---------------------------------------------------------------------------
# Variant 4: LLM fails for one screen, succeeds for the other
# ---------------------------------------------------------------------------

class TestPerScreenFallbackOnLLMError:
    async def test_failed_screen_gets_analysis_error_key(self):
        state = _build_state()
        good_resp = make_mock_behavior_analysis_response()
        flow_nodes = list(make_linear_dag_flow("behavior-flow").nodes.keys())

        call_count = {"n": 0}

        async def _flaky(prompt, system_prompt=None, max_tokens=None):
            call_count["n"] += 1
            # Fail on the first screen's call
            if flow_nodes[0] in prompt:
                raise RuntimeError("LLM timeout")
            return json.dumps(good_resp)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(side_effect=_flaky)
        mock_gemini.parse_json_response = MagicMock(side_effect=lambda r: json.loads(r))

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await analyze_user_behavior(state)

        ba = output["behavior_analysis"]
        # At least one screen should have succeeded
        succeeded = [sid for sid, d in ba.items() if "analysis_error" not in d]
        failed = [sid for sid, d in ba.items() if "analysis_error" in d]
        assert len(failed) >= 1
        assert len(succeeded) >= 1

    async def test_all_screens_fail_still_returns_dict(self):
        """Even if all LLM calls fail, node returns dict with error keys — never raises."""
        state = _build_state()

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(side_effect=RuntimeError("All LLM down"))
        mock_gemini.parse_json_response = MagicMock()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await analyze_user_behavior(state)

        ba = output["behavior_analysis"]
        assert isinstance(ba, dict)
        for screen_id, data in ba.items():
            assert "analysis_error" in data
