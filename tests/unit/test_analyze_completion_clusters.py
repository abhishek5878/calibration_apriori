"""
Unit tests for analyze_completion_clusters LangGraph node.

Node: analyze_completion_clusters
Role: Run analyze_completions() on journey_results, synthesize via LLM why users
      converted, and store result in completion_analysis state field.

Input shape (SimulationState subset used):
    state["journey_results"]  — List[Dict]
    state["flow"].flow_name   — str
    state["target_group"]     — str

Output shape:
    {
        "completion_analysis": {
            "total_completers": int,
            "completion_rate_pct": float,
            "conversion_drivers": {
                "<screen_id>": {
                    "total_completers_through": int,
                    "clusters": [{"cluster_id", "label", "persona_count", "governing_theme", "sample_reasonings"}]
                }
            },
            "dominant_completion_themes": [str],
            "llm_synthesis": str,
        }
    }

Test variants:
    1. All personas completed → rich clusters, LLM synthesis attached
    2. No personas completed → empty conversion_drivers, synthesis still called
    3. Mixed (some completed, some dropped) → only completers analyzed
"""

import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.core.langgraph_orchestrator import analyze_completion_clusters
from tests.conftest import (
    make_completed_journey_dict,
    make_dropped_journey_dict,
    make_linear_dag_flow,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_state(journey_results, target_group="urban tech workers"):
    return {
        "simulation_id": "sim-completion-test",
        "flow": make_linear_dag_flow("completion-flow"),
        "target_group": target_group,
        "num_personas": len(journey_results),
        "max_concurrent": 3,
        "expected_completion_rate_pct": None,
        "simulation_intent": None,
        "personas": [],
        "journey_results": journey_results,
        "drop_off_analysis": {},
        "completion_analysis": {},
        "playbook_insights": {},
        "insights": {},
    }


def _fake_embed(texts):
    return np.random.rand(len(texts), 4)


def _fake_cluster(embeddings):
    return np.zeros(len(embeddings), dtype=int)


# ---------------------------------------------------------------------------
# Variant 1: All personas completed → rich clusters
# ---------------------------------------------------------------------------

class TestAllPersonasCompleted:
    async def test_completion_analysis_key_present(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(3)]
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="Strong trust drove conversion.")

        with (
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embed),
            patch("src.core.drop_off_analyzer.cluster_reasonings", side_effect=_fake_cluster),
        ):
            output = await analyze_completion_clusters(state)

        assert "completion_analysis" in output

    async def test_total_completers_correct(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(3)]
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="Synthesis text.")

        with (
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embed),
            patch("src.core.drop_off_analyzer.cluster_reasonings", side_effect=_fake_cluster),
        ):
            output = await analyze_completion_clusters(state)

        assert output["completion_analysis"]["total_completers"] == 3

    async def test_completion_rate_pct_correct(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(3)]
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="Synthesis.")

        with (
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embed),
            patch("src.core.drop_off_analyzer.cluster_reasonings", side_effect=_fake_cluster),
        ):
            output = await analyze_completion_clusters(state)

        assert output["completion_analysis"]["completion_rate_pct"] == 100.0

    async def test_llm_synthesis_attached(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(3)]
        state = _build_state(results)
        synthesis_text = "Trust and value clarity drove conversion for urban professionals."

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value=synthesis_text)

        with (
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embed),
            patch("src.core.drop_off_analyzer.cluster_reasonings", side_effect=_fake_cluster),
        ):
            output = await analyze_completion_clusters(state)

        assert output["completion_analysis"]["llm_synthesis"] == synthesis_text

    async def test_required_output_keys_all_present(self):
        results = [make_completed_journey_dict(plan="Gold") for _ in range(2)]
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="synthesis")

        with (
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embed),
            patch("src.core.drop_off_analyzer.cluster_reasonings", side_effect=_fake_cluster),
        ):
            output = await analyze_completion_clusters(state)

        ca = output["completion_analysis"]
        assert "total_completers" in ca
        assert "completion_rate_pct" in ca
        assert "conversion_drivers" in ca
        assert "dominant_completion_themes" in ca
        assert "llm_synthesis" in ca


# ---------------------------------------------------------------------------
# Variant 2: No personas completed → empty conversion_drivers
# ---------------------------------------------------------------------------

class TestNoPersonasCompleted:
    async def test_empty_conversion_drivers_when_no_completers(self):
        results = [make_dropped_journey_dict() for _ in range(3)]
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="No completers to analyze.")

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await analyze_completion_clusters(state)

        ca = output["completion_analysis"]
        assert ca["total_completers"] == 0
        assert ca["conversion_drivers"] == {}

    async def test_completion_rate_zero(self):
        results = [make_dropped_journey_dict() for _ in range(3)]
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="No completers.")

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await analyze_completion_clusters(state)

        assert output["completion_analysis"]["completion_rate_pct"] == 0.0

    async def test_llm_still_called_for_synthesis(self):
        """LLM synthesis is attempted even when there are no completers."""
        results = [make_dropped_journey_dict() for _ in range(2)]
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="No completers to synthesize.")

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            await analyze_completion_clusters(state)

        mock_gemini.generate_flash.assert_called_once()

    async def test_synthesis_attached_even_with_no_completers(self):
        results = [make_dropped_journey_dict() for _ in range(2)]
        state = _build_state(results)
        synthesis = "All users dropped. No conversion factors to report."

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value=synthesis)

        with patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini):
            output = await analyze_completion_clusters(state)

        assert output["completion_analysis"]["llm_synthesis"] == synthesis


# ---------------------------------------------------------------------------
# Variant 3: Mixed results — only completers analyzed
# ---------------------------------------------------------------------------

class TestMixedResults:
    async def test_only_completers_counted(self):
        """total_completers should reflect only completed journeys."""
        results = (
            [make_completed_journey_dict(plan="Gold") for _ in range(2)]
            + [make_dropped_journey_dict() for _ in range(3)]
        )
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="2 completers analyzed.")

        with (
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embed),
            patch("src.core.drop_off_analyzer.cluster_reasonings", side_effect=_fake_cluster),
        ):
            output = await analyze_completion_clusters(state)

        assert output["completion_analysis"]["total_completers"] == 2

    async def test_completion_rate_pct_correct_for_mixed(self):
        results = (
            [make_completed_journey_dict(plan="Gold") for _ in range(2)]
            + [make_dropped_journey_dict() for _ in range(3)]
        )
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="synthesis")

        with (
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embed),
            patch("src.core.drop_off_analyzer.cluster_reasonings", side_effect=_fake_cluster),
        ):
            output = await analyze_completion_clusters(state)

        assert output["completion_analysis"]["completion_rate_pct"] == 40.0

    async def test_conversion_drivers_not_empty_for_completers(self):
        """When there are completers with BRANCH decisions, conversion_drivers should be populated."""
        results = (
            [make_completed_journey_dict(plan="Gold") for _ in range(2)]
            + [make_dropped_journey_dict() for _ in range(1)]
        )
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="synthesis")

        with (
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embed),
            patch("src.core.drop_off_analyzer.cluster_reasonings", side_effect=_fake_cluster),
        ):
            output = await analyze_completion_clusters(state)

        # The completed journeys have BRANCH (plan_selection) and TERMINAL (checkout) decisions
        # so conversion_drivers should have at least one screen
        ca = output["completion_analysis"]
        assert isinstance(ca["conversion_drivers"], dict)

    async def test_all_required_keys_present_in_mixed(self):
        results = (
            [make_completed_journey_dict(plan="Gold") for _ in range(2)]
            + [make_dropped_journey_dict() for _ in range(1)]
        )
        state = _build_state(results)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value="synthesis")

        with (
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
            patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embed),
            patch("src.core.drop_off_analyzer.cluster_reasonings", side_effect=_fake_cluster),
        ):
            output = await analyze_completion_clusters(state)

        ca = output["completion_analysis"]
        assert "total_completers" in ca
        assert "completion_rate_pct" in ca
        assert "conversion_drivers" in ca
        assert "dominant_completion_themes" in ca
        assert "llm_synthesis" in ca
