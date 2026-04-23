"""
Unit tests for generate_insights LangGraph node.

Node: generate_insights
Role: Two-phase synthesis:
  1. Quantitative metrics (deterministic, no LLM)
  2. Qualitative synthesis via LLM (mocked in unit tests)
Assembles final insights dict.

Input shape (SimulationState subset used):
    state["journey_results"]              — List[Dict]
    state["flow"]                         — DAGFlow
    state["simulation_id"]                — str
    state["drop_off_analysis"]            — Dict (from previous node)
    state["expected_completion_rate_pct"] — Optional[float]

Output shape:
    {
        "insights": {
            "simulation_id": str,
            "flow_id": str,
            "flow_name": str,
            "generated_at": str (ISO),
            "summary": {...},
            "sample_quality": {...},
            "plan_distribution": {...},
            "addon_adoption": {...},
            "funnel_drop_off": [...],
            "top_friction_points": [...],
            "screen_metrics": {...},
            "executive_summary": str,
            "design_recommendations": [...],
            "behavioral_insights": [...],
            "segment_analysis": {...},
            "persona_journeys": [...],
            "drop_off_analysis": {...},
        }
    }

Test variants:
    1. All 5 completed (Gold) → 100% completion, qualitative synthesized from mock LLM
    2. All 3 dropped → 0% completion, qualitative fallback (LLM raises, graceful degradation)
    3. Mixed 3+2 with expected_completion_rate_pct=80 → calibration note in prompt, both phases work
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.langgraph_orchestrator import generate_insights
from tests.conftest import (
    make_completed_journey_dict,
    make_completion_analysis,
    make_dropped_journey_dict,
    make_journey_results,
    make_linear_dag_flow,
    make_mock_flow_assessment_response,
    make_mock_power_users_response,
    make_mock_qualitative_response,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _build_state(
    journey_results,
    flow=None,
    simulation_id: str = "sim-insights-test",
    expected_completion_rate_pct=None,
    drop_off_analysis=None,
    behavior_analysis=None,
    completion_analysis=None,
):
    return {
        "simulation_id": simulation_id,
        "flow": flow or make_linear_dag_flow(),
        "target_group": "test group",
        "num_personas": len(journey_results),
        "max_concurrent": 3,
        "expected_completion_rate_pct": expected_completion_rate_pct,
        "simulation_intent": None,
        "personas": [],
        "journey_results": journey_results,
        "drop_off_analysis": drop_off_analysis or {
            "top_n_screens": 3,
            "total_drop_offs_analyzed": 0,
            "screens": {},
        },
        "completion_analysis": completion_analysis or {},
        "behavior_analysis": behavior_analysis or {},
        "insights": {},
    }


def _mock_gemini_qualitative(qualitative_dict=None):
    """Return a mock gemini_client that returns valid qualitative JSON."""
    mock = MagicMock()
    qual = qualitative_dict or make_mock_qualitative_response()
    power = make_mock_power_users_response()
    assess = make_mock_flow_assessment_response()
    mock.generate_pro = AsyncMock(return_value=json.dumps(qual))
    # generate_flash is called for _synthesize_power_users and _synthesize_flow_assessment
    _flash_responses = [json.dumps(power), json.dumps(assess)]
    _flash_call_count = {"n": 0}

    async def _flash_side_effect(prompt, system_prompt=None, max_tokens=None):
        idx = _flash_call_count["n"] % len(_flash_responses)
        _flash_call_count["n"] += 1
        return _flash_responses[idx]

    mock.generate_flash = AsyncMock(side_effect=_flash_side_effect)
    mock.parse_json_response = MagicMock(side_effect=lambda r: json.loads(r))
    return mock


# ---------------------------------------------------------------------------
# Variant 1: All 5 completed, Gold plan
# ---------------------------------------------------------------------------

class TestAllCompletedInsights:
    async def test_insights_key_present(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(5)]
        state = _build_state(results)
        mock_gemini = _mock_gemini_qualitative()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        assert "insights" in output

    async def test_required_top_level_keys(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(5)]
        state = _build_state(results, simulation_id="sim-full")
        mock_gemini = _mock_gemini_qualitative()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        ins = output["insights"]
        required_keys = {
            "simulation_id", "flow_id", "flow_name", "generated_at",
            "summary", "sample_quality", "plan_distribution", "addon_adoption",
            "funnel_drop_off", "top_friction_points", "screen_metrics",
            "executive_summary", "usability_findings", "behavioral_insights",
            "segment_analysis", "persona_journeys", "user_mental_models",
            "drop_off_analysis", "behavior_analysis",
            "completion_analysis", "power_users", "flow_assessment", "persona_details",
        }
        assert required_keys.issubset(set(ins.keys()))

    async def test_simulation_id_matches(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(5)]
        state = _build_state(results, simulation_id="sim-id-check")
        mock_gemini = _mock_gemini_qualitative()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        assert output["insights"]["simulation_id"] == "sim-id-check"

    async def test_100_percent_completion_rate(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(5)]
        state = _build_state(results)
        mock_gemini = _mock_gemini_qualitative()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        assert output["insights"]["summary"]["completion_rate_pct"] == 100.0
        assert output["insights"]["summary"]["completed"] == 5
        assert output["insights"]["summary"]["dropped_off"] == 0

    async def test_drop_off_analysis_propagated(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(5)]
        custom_doa = {"top_n_screens": 3, "total_drop_offs_analyzed": 0, "screens": {"fake": {}}}
        state = _build_state(results, drop_off_analysis=custom_doa)
        mock_gemini = _mock_gemini_qualitative()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        assert output["insights"]["drop_off_analysis"] == custom_doa

    async def test_behavior_analysis_propagated(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(5)]
        from tests.conftest import make_behavior_analysis
        custom_behavior = make_behavior_analysis()
        state = _build_state(results, behavior_analysis=custom_behavior)
        mock_gemini = _mock_gemini_qualitative()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        assert output["insights"]["behavior_analysis"] == custom_behavior

    async def test_qualitative_fields_from_mock_llm(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(5)]
        state = _build_state(results)
        qual = make_mock_qualitative_response()
        mock_gemini = _mock_gemini_qualitative(qual)

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        ins = output["insights"]
        assert ins["executive_summary"] == qual["executive_summary"]
        assert len(ins["usability_findings"]) == 1
        assert ins["usability_findings"][0]["severity"] == "critical"


# ---------------------------------------------------------------------------
# Variant 2: All 3 dropped → LLM fails → graceful degradation
# ---------------------------------------------------------------------------

class TestAllDroppedGracefulDegradation:
    async def test_insights_still_returned_when_llm_fails(self):
        results = [make_dropped_journey_dict() for _ in range(3)]
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_pro = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
        mock_gemini.generate_flash = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
        mock_gemini.parse_json_response = MagicMock(side_effect=RuntimeError("LLM unavailable"))

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        assert "insights" in output
        ins = output["insights"]
        assert ins["summary"]["completion_rate_pct"] == 0.0
        assert ins["summary"]["dropped_off"] == 3

    async def test_fallback_executive_summary_contains_count(self):
        results = [make_dropped_journey_dict() for _ in range(3)]
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_pro = AsyncMock(side_effect=RuntimeError("LLM down"))
        mock_gemini.generate_flash = AsyncMock(side_effect=RuntimeError("LLM down"))
        mock_gemini.parse_json_response = MagicMock(side_effect=RuntimeError("LLM down"))

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        summary = output["insights"]["executive_summary"]
        assert "3" in summary  # persona count
        assert "0.0%" in summary  # completion rate

    async def test_fallback_empty_usability_findings(self):
        results = [make_dropped_journey_dict() for _ in range(3)]
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_pro = AsyncMock(side_effect=RuntimeError("LLM down"))
        mock_gemini.generate_flash = AsyncMock(side_effect=RuntimeError("LLM down"))
        mock_gemini.parse_json_response = MagicMock(side_effect=RuntimeError("LLM down"))

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        assert output["insights"]["usability_findings"] == []
        assert output["insights"]["behavioral_insights"] == []


# ---------------------------------------------------------------------------
# Variant 3: Mixed 3+2 with expected_completion_rate_pct baseline
# ---------------------------------------------------------------------------

class TestMixedWithBaselineCalibration:
    async def test_60_percent_completion_rate(self):
        results = make_journey_results(n_completed=3, n_dropped=2)
        state = _build_state(results, expected_completion_rate_pct=80.0)
        mock_gemini = _mock_gemini_qualitative()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        assert output["insights"]["summary"]["completion_rate_pct"] == 60.0

    async def test_usability_findings_list_of_dicts(self):
        results = make_journey_results(n_completed=3, n_dropped=2)
        state = _build_state(results, expected_completion_rate_pct=45.0)
        qual = make_mock_qualitative_response()
        mock_gemini = _mock_gemini_qualitative(qual)

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        findings = output["insights"]["usability_findings"]
        assert isinstance(findings, list)
        for finding in findings:
            assert isinstance(finding, dict)
            assert "severity" in finding
            assert finding["severity"] in ("critical", "major", "minor")

    async def test_generated_at_is_iso_string(self):
        results = make_journey_results(n_completed=3, n_dropped=2)
        state = _build_state(results)
        mock_gemini = _mock_gemini_qualitative()

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        from datetime import datetime
        generated_at = output["insights"]["generated_at"]
        assert isinstance(generated_at, str)
        # Should be parseable as ISO datetime
        dt = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
        assert dt.year >= 2024

    async def test_segment_analysis_structure(self):
        results = make_journey_results(n_completed=3, n_dropped=2)
        state = _build_state(results, expected_completion_rate_pct=80.0)
        qual = make_mock_qualitative_response()
        mock_gemini = _mock_gemini_qualitative(qual)

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        sa = output["insights"]["segment_analysis"]
        assert "summary" in sa
        assert "high_propensity_segment" in sa
        assert "low_propensity_segment" in sa

    async def test_persona_journeys_list_of_dicts(self):
        results = make_journey_results(n_completed=3, n_dropped=2)
        state = _build_state(results)
        qual = make_mock_qualitative_response()
        mock_gemini = _mock_gemini_qualitative(qual)

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await generate_insights(state)

        journeys = output["insights"]["persona_journeys"]
        assert isinstance(journeys, list)
        for j in journeys:
            assert "persona_type" in j
            assert "plan_chosen" in j
            assert "key_decision_moment" in j
            assert "emotional_arc" in j
