"""
Unit tests for MultiFlowOrchestrator.

Covers:
  1. Single flow — all per-flow events emitted, comparison_ready skipped
  2. Two flows, LLM succeeds — comparison_ready emitted with winner/scorecards/etc.
  3. LLM fails for comparison synthesis — programmatic fallback comparison_ready emitted

Mocking strategy:
  - simulation_orchestrator.load_personas — patched on the module instance
  - simulation_orchestrator.stream_events — patched as async generator
  - gemini_client.generate_pro / parse_json_response — patched for LLM comparison
  - DAG config loading (path.read_text / dag_flow_from_dict) — patched to avoid disk I/O
"""

import json
import sys
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Pre-mock the embedding_index module so the transitive import chain doesn't
# try to load the 300MB npy files when we import multiflow_orchestrator.
_stub_embed_mod = MagicMock()
_stub_embed_mod.persona_embedding_index = MagicMock()
_stub_embed_mod.persona_embedding_index.ready = False
sys.modules.setdefault("src.data.embedding_index", _stub_embed_mod)

from src.core.multiflow_orchestrator import MultiFlowOrchestrator, _synthesize_comparison  # noqa: E402
from tests.conftest import make_linear_dag_flow  # noqa: E402


# ---------------------------------------------------------------------------
# Test data helpers
# ---------------------------------------------------------------------------

def _make_persona(i: int = 0) -> Dict:
    return {
        "uuid": f"p-{i:04d}",
        "occupation": "Software Engineer",
        "age": 28 + i,
        "zone": "Urban",
        "digital_literacy": 7,
        "monthly_income_inr": 80000,
        "behavioral_archetype": "The Pragmatist",
        "employer_type": "Private Sector",
        "purchasing_power_tier": "Mid",
    }


def _make_insights(completion_rate: float = 60.0, flow_id: str = "flow_0") -> Dict:
    """Minimal insights dict that mirrors what insights_ready emits."""
    return {
        "simulation_id": f"sim-{flow_id}",
        "flow_id": flow_id,
        "flow_name": "Test Flow",
        "summary": {
            "total_personas": 5,
            "completed": int(5 * completion_rate / 100),
            "dropped_off": 5 - int(5 * completion_rate / 100),
            "completion_rate_pct": completion_rate,
            "avg_time_to_complete_seconds": 120,
            "dominant_plan": "Gold",
            "dominant_plan_pct": 60.0,
        },
        "plan_distribution": {"Gold": {"count": 3, "pct": 60.0}},
        "addon_adoption": {
            "with_addon": {"count": 2, "pct": 40.0},
            "skipped": {"count": 1, "pct": 20.0},
        },
        "funnel_drop_off": [{"screen_id": "plan_selection", "drop_offs": 2, "drop_off_pct": 40.0}],
        "top_friction_points": [{"friction": "price too high", "frequency": 3}],
        "screen_metrics": {
            "welcome": {"avg_trust": 7.0, "avg_clarity": 6.5, "avg_value": 6.0, "avg_time_s": 15, "sample_size": 5},
            "plan_selection": {"avg_trust": 5.5, "avg_clarity": 5.0, "avg_value": 5.5, "avg_time_s": 45, "sample_size": 5},
        },
        "segment_analysis": {"summary": "Urban professionals convert well."},
        "flow_assessment": {"overall_verdict": "Decent flow with friction at plan selection."},
        "drop_off_analysis": {},
        "playbook_insights": {},
        "completion_analysis": {},
        "power_users": {},
        "persona_details": [],
    }


def _make_inner_events(insights: Dict, flow_id: str = "flow_0") -> List[str]:
    """Simulate the NDJSON lines that stream_events yields for one flow."""
    lines = [
        json.dumps({"type": "started", "data": {"simulation_id": "sim", "flow_id": flow_id}}) + "\n",
        json.dumps({"type": "personas_loaded", "data": {"count": 5}}) + "\n",
        json.dumps({
            "type": "persona_complete",
            "data": {
                "persona_uuid": "p-0001",
                "completed": True,
                "plan": "Gold",
                "addon": "",
                "total_time_seconds": 120,
                "path_taken": ["welcome", "plan_selection", "checkout"],
                "drop_off_at": None,
            },
        }) + "\n",
        json.dumps({"type": "insights_ready", "data": insights}) + "\n",
    ]
    return lines


async def _async_lines(lines: List[str]):
    """Async generator that yields a list of lines."""
    for line in lines:
        yield line


# ---------------------------------------------------------------------------
# Variant 1: Single flow — comparison_ready NOT emitted
# ---------------------------------------------------------------------------

class TestSingleFlow:
    """With only one flow, multiflow_orchestrator should NOT emit comparison_ready."""

    @pytest.fixture
    def orchestrator(self):
        return MultiFlowOrchestrator()

    async def _collect_events(self, orchestrator, flows, personas):
        dag_flow = make_linear_dag_flow("flow_0")
        insights = _make_insights(60.0, "flow_0")
        inner_lines = _make_inner_events(insights, "flow_0")

        mock_sim = MagicMock()
        mock_sim.load_personas = AsyncMock(return_value=personas)
        mock_sim.stream_events = MagicMock(return_value=_async_lines(inner_lines))

        with (
            patch("src.core.multiflow_orchestrator.simulation_orchestrator", mock_sim),
            patch("src.core.multiflow_orchestrator.dag_flow_from_dict", return_value=dag_flow),
            patch("pathlib.Path.read_text", return_value=json.dumps({"flow_id": "flow_0", "flow_name": "Test", "start_node_id": "welcome", "nodes": {}})),
            patch("pathlib.Path.exists", return_value=True),
        ):
            events = []
            async for line in orchestrator.stream_events(
                flows=flows,
                target_group="urban tech workers",
                num_personas=5,
            ):
                events.append(json.loads(line.strip()))
            return events

    async def test_multiflow_started_emitted(self, orchestrator):
        personas = [_make_persona(i) for i in range(5)]
        flows = [{"dag_config_path": "product_flow/flow1/dag_config.json", "flow_label": "Flow A", "expected_completion_rate_pct": None}]
        events = await self._collect_events(orchestrator, flows, personas)
        types = [e["type"] for e in events]
        assert "multiflow_started" in types

    async def test_personas_loaded_emitted_once(self, orchestrator):
        personas = [_make_persona(i) for i in range(5)]
        flows = [{"dag_config_path": "product_flow/flow1/dag_config.json", "flow_label": "Flow A", "expected_completion_rate_pct": None}]
        events = await self._collect_events(orchestrator, flows, personas)
        personas_loaded = [e for e in events if e["type"] == "personas_loaded"]
        assert len(personas_loaded) == 1
        assert personas_loaded[0]["data"]["count"] == 5

    async def test_flow_insights_ready_emitted(self, orchestrator):
        personas = [_make_persona(i) for i in range(5)]
        flows = [{"dag_config_path": "product_flow/flow1/dag_config.json", "flow_label": "Flow A", "expected_completion_rate_pct": None}]
        events = await self._collect_events(orchestrator, flows, personas)
        fir = [e for e in events if e["type"] == "flow_insights_ready"]
        assert len(fir) == 1
        assert fir[0]["data"]["flow_id"] == "flow_0"

    async def test_comparison_ready_NOT_emitted_for_single_flow(self, orchestrator):
        personas = [_make_persona(i) for i in range(5)]
        flows = [{"dag_config_path": "product_flow/flow1/dag_config.json", "flow_label": "Flow A", "expected_completion_rate_pct": None}]
        events = await self._collect_events(orchestrator, flows, personas)
        types = [e["type"] for e in events]
        assert "comparison_ready" not in types

    async def test_persona_complete_tagged_with_flow_id(self, orchestrator):
        personas = [_make_persona(i) for i in range(5)]
        flows = [{"dag_config_path": "product_flow/flow1/dag_config.json", "flow_label": "Flow A", "expected_completion_rate_pct": None}]
        events = await self._collect_events(orchestrator, flows, personas)
        pc_events = [e for e in events if e["type"] == "persona_complete"]
        assert len(pc_events) >= 1
        for pc in pc_events:
            assert pc["data"]["flow_id"] == "flow_0"


# ---------------------------------------------------------------------------
# Variant 2: Two flows, LLM comparison succeeds → comparison_ready emitted
# ---------------------------------------------------------------------------

class TestTwoFlowsLLMSucceeds:
    """With two flows and a working LLM, comparison_ready should be emitted."""

    def _make_comparison_response(self, comparison_id: str) -> Dict:
        return {
            "comparison_id": comparison_id,
            "flows_compared": [
                {"flow_id": "flow_0", "flow_name": "Flow A"},
                {"flow_id": "flow_1", "flow_name": "Flow B"},
            ],
            "winner": {
                "flow_id": "flow_0",
                "flow_name": "Flow A",
                "primary_reason": "Higher completion rate and better trust scores.",
            },
            "scorecards": {
                "flow_0": {"completion_rate_pct": 60.0, "avg_time_to_complete_seconds": 120, "dominant_plan": "Gold", "avg_trust": 6.5, "avg_clarity": 5.75, "avg_value": 5.75, "top_drop_off_screen": "plan_selection", "addon_adoption_pct": 40.0},
                "flow_1": {"completion_rate_pct": 40.0, "avg_time_to_complete_seconds": 150, "dominant_plan": "Gold", "avg_trust": 5.5, "avg_clarity": 5.0, "avg_value": 5.0, "top_drop_off_screen": "plan_selection", "addon_adoption_pct": 20.0},
            },
            "dimension_comparisons": [
                {"dimension": "Completion Rate", "values": {"flow_0": "60%", "flow_1": "40%"}, "winner": "flow_0", "insight": "Flow A converts 20pp higher."}
            ],
            "segment_winners": [],
            "where_each_excels": {"flow_0": ["Higher trust"], "flow_1": ["Faster completion"]},
            "where_each_falls_short": {"flow_0": ["Price friction"], "flow_1": ["Low clarity"]},
            "cross_pollination": {"flow_0": ["Borrow Flow B's speed tricks."]},
            "recommendation": "Ship Flow A for urban users.",
        }

    async def _collect_events(self, orchestrator=None):
        if orchestrator is None:
            orchestrator = MultiFlowOrchestrator()

        personas = [_make_persona(i) for i in range(5)]
        flow_a_insights = _make_insights(60.0, "flow_0")
        flow_b_insights = _make_insights(40.0, "flow_1")
        dag_flow = make_linear_dag_flow()

        call_index = {"n": 0}

        def _side_effect_stream_events(**kwargs):
            idx = call_index["n"]
            call_index["n"] += 1
            inner = _make_inner_events(flow_a_insights if idx == 0 else flow_b_insights)
            return _async_lines(inner)

        mock_sim = MagicMock()
        mock_sim.load_personas = AsyncMock(return_value=personas)
        mock_sim.stream_events = MagicMock(side_effect=_side_effect_stream_events)

        captured_comparison_id = {}

        async def _fake_generate_pro(prompt, max_tokens=None):
            # Extract comparison_id from prompt
            import re
            m = re.search(r'"comparison_id":\s*"([^"]+)"', prompt)
            if m:
                captured_comparison_id["id"] = m.group(1)
            resp = self._make_comparison_response(captured_comparison_id.get("id", "test-id"))
            return json.dumps(resp)

        mock_gemini = MagicMock()
        mock_gemini.generate_pro = AsyncMock(side_effect=_fake_generate_pro)
        mock_gemini.parse_json_response = MagicMock(side_effect=lambda r: json.loads(r))

        flows = [
            {"dag_config_path": "product_flow/flow1/dag_config.json", "flow_label": "Flow A", "expected_completion_rate_pct": None},
            {"dag_config_path": "product_flow/flow2/dag_config.json", "flow_label": "Flow B", "expected_completion_rate_pct": None},
        ]

        with (
            patch("src.core.multiflow_orchestrator.simulation_orchestrator", mock_sim),
            patch("src.core.multiflow_orchestrator.gemini_client", mock_gemini),
            patch("src.core.multiflow_orchestrator.dag_flow_from_dict", return_value=dag_flow),
            patch("pathlib.Path.read_text", return_value=json.dumps({"flow_id": "f", "flow_name": "T", "start_node_id": "welcome", "nodes": {}})),
            patch("pathlib.Path.exists", return_value=True),
        ):
            events = []
            async for line in orchestrator.stream_events(
                flows=flows,
                target_group="urban tech workers",
                num_personas=5,
            ):
                events.append(json.loads(line.strip()))
            return events

    async def test_comparison_ready_is_emitted(self):
        events = await self._collect_events()
        types = [e["type"] for e in events]
        assert "comparison_ready" in types

    async def test_comparison_ready_has_winner(self):
        events = await self._collect_events()
        cr = next(e for e in events if e["type"] == "comparison_ready")
        assert "winner" in cr["data"]
        assert "flow_id" in cr["data"]["winner"]

    async def test_comparison_ready_has_scorecards_for_both_flows(self):
        events = await self._collect_events()
        cr = next(e for e in events if e["type"] == "comparison_ready")
        scorecards = cr["data"].get("scorecards", {})
        assert "flow_0" in scorecards
        assert "flow_1" in scorecards

    async def test_two_flow_insights_ready_emitted(self):
        events = await self._collect_events()
        fir = [e for e in events if e["type"] == "flow_insights_ready"]
        assert len(fir) == 2
        flow_ids = {e["data"]["flow_id"] for e in fir}
        assert flow_ids == {"flow_0", "flow_1"}

    async def test_load_personas_called_once(self):
        orchestrator = MultiFlowOrchestrator()
        personas = [_make_persona(i) for i in range(5)]
        dag_flow = make_linear_dag_flow()
        call_index = {"n": 0}

        def _side_effect(**kwargs):
            idx = call_index["n"]
            call_index["n"] += 1
            return _async_lines(_make_inner_events(_make_insights(60.0 if idx == 0 else 40.0)))

        mock_sim = MagicMock()
        mock_sim.load_personas = AsyncMock(return_value=personas)
        mock_sim.stream_events = MagicMock(side_effect=_side_effect)

        mock_gemini = MagicMock()
        mock_gemini.generate_pro = AsyncMock(return_value=json.dumps({"comparison_id": "x", "flows_compared": [], "winner": {}, "scorecards": {}, "dimension_comparisons": [], "segment_winners": [], "where_each_excels": {}, "where_each_falls_short": {}, "cross_pollination": {}, "recommendation": "test"}))
        mock_gemini.parse_json_response = MagicMock(side_effect=lambda r: json.loads(r))

        flows = [
            {"dag_config_path": "p/flow1/dag_config.json", "flow_label": "A", "expected_completion_rate_pct": None},
            {"dag_config_path": "p/flow2/dag_config.json", "flow_label": "B", "expected_completion_rate_pct": None},
        ]

        with (
            patch("src.core.multiflow_orchestrator.simulation_orchestrator", mock_sim),
            patch("src.core.multiflow_orchestrator.gemini_client", mock_gemini),
            patch("src.core.multiflow_orchestrator.dag_flow_from_dict", return_value=dag_flow),
            patch("pathlib.Path.read_text", return_value="{}"),
            patch("pathlib.Path.exists", return_value=True),
        ):
            async for _ in orchestrator.stream_events(flows=flows, target_group="test", num_personas=5):
                pass

        mock_sim.load_personas.assert_called_once()

    async def test_flow_started_emitted_for_each_flow(self):
        events = await self._collect_events()
        fs = [e for e in events if e["type"] == "flow_started"]
        assert len(fs) == 2
        indices = [e["data"]["flow_index"] for e in fs]
        assert 0 in indices and 1 in indices


# ---------------------------------------------------------------------------
# Variant 3: LLM fails for comparison → programmatic fallback
# ---------------------------------------------------------------------------

class TestComparisonLLMFallback:
    """When _synthesize_comparison's LLM call fails, a programmatic scorecard is emitted."""

    async def _collect_events(self):
        orchestrator = MultiFlowOrchestrator()
        personas = [_make_persona(i) for i in range(5)]
        dag_flow = make_linear_dag_flow()
        call_index = {"n": 0}

        def _side_effect(**kwargs):
            idx = call_index["n"]
            call_index["n"] += 1
            rate = 60.0 if idx == 0 else 40.0
            return _async_lines(_make_inner_events(_make_insights(rate)))

        mock_sim = MagicMock()
        mock_sim.load_personas = AsyncMock(return_value=personas)
        mock_sim.stream_events = MagicMock(side_effect=_side_effect)

        mock_gemini = MagicMock()
        mock_gemini.generate_pro = AsyncMock(side_effect=RuntimeError("LLM service unavailable"))
        mock_gemini.parse_json_response = MagicMock()

        flows = [
            {"dag_config_path": "p/flow1/dag_config.json", "flow_label": "Flow A", "expected_completion_rate_pct": None},
            {"dag_config_path": "p/flow2/dag_config.json", "flow_label": "Flow B", "expected_completion_rate_pct": None},
        ]

        with (
            patch("src.core.multiflow_orchestrator.simulation_orchestrator", mock_sim),
            patch("src.core.multiflow_orchestrator.gemini_client", mock_gemini),
            patch("src.core.multiflow_orchestrator.dag_flow_from_dict", return_value=dag_flow),
            patch("pathlib.Path.read_text", return_value="{}"),
            patch("pathlib.Path.exists", return_value=True),
        ):
            events = []
            async for line in orchestrator.stream_events(flows=flows, target_group="test", num_personas=5):
                events.append(json.loads(line.strip()))
            return events

    async def test_comparison_ready_still_emitted_on_llm_failure(self):
        events = await self._collect_events()
        types = [e["type"] for e in events]
        assert "comparison_ready" in types

    async def test_fallback_comparison_has_winner(self):
        events = await self._collect_events()
        cr = next(e for e in events if e["type"] == "comparison_ready")
        assert "winner" in cr["data"]
        # Programmatic winner should be flow_0 (higher completion rate: 60%)
        assert cr["data"]["winner"]["flow_id"] == "flow_0"

    async def test_fallback_comparison_has_scorecards(self):
        events = await self._collect_events()
        cr = next(e for e in events if e["type"] == "comparison_ready")
        scorecards = cr["data"].get("scorecards", {})
        assert len(scorecards) == 2
        for fid in ["flow_0", "flow_1"]:
            assert fid in scorecards
            assert "completion_rate_pct" in scorecards[fid]

    async def test_fallback_has_comparison_id(self):
        events = await self._collect_events()
        cr = next(e for e in events if e["type"] == "comparison_ready")
        assert "comparison_id" in cr["data"]
        assert cr["data"]["comparison_id"]  # non-empty string

    async def test_no_error_event_emitted_for_llm_fallback(self):
        """LLM fallback is handled gracefully — no error event should be emitted."""
        events = await self._collect_events()
        error_events = [e for e in events if e["type"] == "error"]
        assert len(error_events) == 0


# ---------------------------------------------------------------------------
# _synthesize_comparison unit tests (pure function)
# ---------------------------------------------------------------------------

class TestSynthesizeComparison:
    def _make_flow_insights_list(self) -> List[Dict]:
        return [
            {"flow_id": "flow_0", "flow_name": "Flow A", "insights": _make_insights(62.0, "flow_0")},
            {"flow_id": "flow_1", "flow_name": "Flow B", "insights": _make_insights(44.0, "flow_1")},
        ]

    async def test_returns_dict_on_llm_success(self):
        flow_list = self._make_flow_insights_list()
        resp = {"comparison_id": "cid", "flows_compared": [], "winner": {"flow_id": "flow_0", "flow_name": "Flow A", "primary_reason": "best"}, "scorecards": {}, "dimension_comparisons": [], "segment_winners": [], "where_each_excels": {}, "where_each_falls_short": {}, "cross_pollination": {}, "recommendation": "Ship A."}

        mock_gemini = MagicMock()
        mock_gemini.generate_pro = AsyncMock(return_value=json.dumps(resp))
        mock_gemini.parse_json_response = MagicMock(side_effect=lambda r: json.loads(r))

        with patch("src.core.multiflow_orchestrator.gemini_client", mock_gemini):
            result = await _synthesize_comparison(flow_list, "cid")

        assert isinstance(result, dict)
        assert result["winner"]["flow_id"] == "flow_0"

    async def test_fallback_on_llm_failure_picks_highest_completion(self):
        flow_list = self._make_flow_insights_list()

        mock_gemini = MagicMock()
        mock_gemini.generate_pro = AsyncMock(side_effect=RuntimeError("timeout"))
        mock_gemini.parse_json_response = MagicMock()

        with patch("src.core.multiflow_orchestrator.gemini_client", mock_gemini):
            result = await _synthesize_comparison(flow_list, "cid")

        assert result["winner"]["flow_id"] == "flow_0"  # 62% > 44%

    async def test_fallback_scorecards_populated(self):
        flow_list = self._make_flow_insights_list()

        mock_gemini = MagicMock()
        mock_gemini.generate_pro = AsyncMock(side_effect=RuntimeError("timeout"))
        mock_gemini.parse_json_response = MagicMock()

        with patch("src.core.multiflow_orchestrator.gemini_client", mock_gemini):
            result = await _synthesize_comparison(flow_list, "cid")

        assert "flow_0" in result["scorecards"]
        assert "flow_1" in result["scorecards"]
        assert result["scorecards"]["flow_0"]["completion_rate_pct"] == 62.0
