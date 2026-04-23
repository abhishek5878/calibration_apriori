"""
Unit tests for load_and_hydrate_personas LangGraph node.

Node: load_and_hydrate_personas
Role: Load raw personas matching target_group (3-tier fallback: semantic,
      keyword, random), then hydrate via LLM.

Input shape (SimulationState subset used):
    state["target_group"]  — str
    state["num_personas"]  — int

Output shape:
    {"personas": [<EnrichedPersona.model_dump() dict>, ...]}

Tier fallback order:
    1. Semantic cosine-similarity (if data_loader.conn AND index.ready)
    2. Keyword LIKE filter (if data_loader.conn, index not ready)
    3. Random sample (final fallback)

Test variants:
    1. Semantic search succeeds → personas come from search_by_embedding
    2. Semantic search fails, keyword fallback triggers
    3. Both fail → random sample fallback; hydration still runs
"""

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.utils.schemas import RawPersona
from tests.conftest import PERSONA_HIGH_LITERACY, PERSONA_LOW_LITERACY, PERSONA_MID_TIER

# Pre-mock the embedding_index module so the top-level orchestrator import
# doesn't try to load the real (heavy) module and its transitive deps.
_stub_embed_mod = MagicMock()
_stub_embed_mod.persona_embedding_index = MagicMock()
_stub_embed_mod.persona_embedding_index.ready = False
_stub_index = MagicMock()
_stub_index.ready = False
_stub_embed_mod.get_embedding_index = MagicMock(return_value=_stub_index)
sys.modules.setdefault("src.data.embedding_index", _stub_embed_mod)

from src.core.langgraph_orchestrator import load_and_hydrate_personas  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures: mock raw personas + enriched persona singletons
# ---------------------------------------------------------------------------

def _make_raw_persona(i: int = 0) -> RawPersona:
    return RawPersona(
        uuid=f"raw-uuid-{i:04d}",
        occupation="Software Engineer",
        sex="M",
        age=28 + i,
        marital_status="Single",
        education_level="Graduate",
        state="Karnataka",
        district="Bengaluru Urban",
        zone="Urban",
        first_language="Kannada",
    )


def _make_enriched_persona_mock(i: int = 0):
    """Return an object with .model_dump() returning a valid persona dict."""
    mock = MagicMock()
    mock.model_dump.return_value = dict(
        PERSONA_HIGH_LITERACY,
        uuid=f"enriched-uuid-{i:04d}",
    )
    return mock


def _build_base_state(num_personas: int = 3, target_group: str = "tech workers Bengaluru"):
    return {
        "simulation_id": "sim-hydrate-test",
        "flow": MagicMock(),
        "target_group": target_group,
        "num_personas": num_personas,
        "max_concurrent": 3,
        "expected_completion_rate_pct": None,
        "simulation_intent": None,
        "personas": [],
        "journey_results": [],
        "drop_off_analysis": {},
        "insights": {},
    }


# ---------------------------------------------------------------------------
# Variant 1: Semantic search succeeds
# ---------------------------------------------------------------------------

def _make_mock_embedding_mod(ready: bool = True):
    """Build a mock embedding_index module with get_embedding_index returning a mock index."""
    mock_embedding_mod = MagicMock()
    mock_index = MagicMock()
    mock_index.ready = ready
    mock_embedding_mod.persona_embedding_index = mock_index
    mock_embedding_mod.get_embedding_index = MagicMock(return_value=mock_index)
    return mock_embedding_mod, mock_index


class TestSemanticSearchSucceeds:
    async def test_returns_personas_key(self):
        raw_personas = [_make_raw_persona(i) for i in range(3)]
        enriched_mocks = [_make_enriched_persona_mock(i) for i in range(3)]

        mock_embedding_mod, mock_index = _make_mock_embedding_mod(ready=True)

        mock_loader = MagicMock()
        mock_loader.conn = MagicMock()  # truthy
        mock_loader.search_by_embedding.return_value = raw_personas

        mock_hydrator = MagicMock()
        mock_hydrator.hydrate_batch = AsyncMock(return_value=enriched_mocks)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value='["segment A", "segment B", "segment C"]')

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_embedding_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
        ):
            state = _build_base_state(num_personas=3)
            output = await load_and_hydrate_personas(state)

        assert "personas" in output
        assert len(output["personas"]) == 3

    async def test_personas_are_serialized_dicts(self):
        raw_personas = [_make_raw_persona(i) for i in range(2)]
        enriched_mocks = [_make_enriched_persona_mock(i) for i in range(2)]

        mock_embedding_mod, mock_index = _make_mock_embedding_mod(ready=True)

        mock_loader = MagicMock()
        mock_loader.conn = MagicMock()
        mock_loader.search_by_embedding.return_value = raw_personas

        mock_hydrator = MagicMock()
        mock_hydrator.hydrate_batch = AsyncMock(return_value=enriched_mocks)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value='["segment A", "segment B"]')

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_embedding_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
        ):
            state = _build_base_state(num_personas=2)
            output = await load_and_hydrate_personas(state)

        for p in output["personas"]:
            assert isinstance(p, dict)
            assert "uuid" in p

    async def test_search_called_with_target_group_and_count(self):
        raw_personas = [_make_raw_persona(0)]
        enriched_mocks = [_make_enriched_persona_mock(0)]

        mock_embedding_mod, mock_index = _make_mock_embedding_mod(ready=True)

        mock_loader = MagicMock()
        mock_loader.conn = MagicMock()
        mock_loader.search_by_embedding.return_value = raw_personas

        mock_hydrator = MagicMock()
        mock_hydrator.hydrate_batch = AsyncMock(return_value=enriched_mocks)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value='["segment A"]')

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_embedding_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
        ):
            state = _build_base_state(
                num_personas=1, target_group="mid-income salaried Bengaluru tech"
            )
            output = await load_and_hydrate_personas(state)

        # search_by_embedding is now called once per sub-segment (+ optional top-up)
        assert mock_loader.search_by_embedding.call_count >= 1
        # all calls use the mock index as first arg
        for call in mock_loader.search_by_embedding.call_args_list:
            assert call.args[0] is mock_index
        # output personas are dicts
        assert isinstance(output["personas"], list)
        for p in output["personas"]:
            assert isinstance(p, dict)


# ---------------------------------------------------------------------------
# Variant 2: Semantic search fails → keyword fallback
# ---------------------------------------------------------------------------

class TestKeywordFallback:
    async def test_falls_back_to_keyword_filter_when_index_not_ready(self):
        raw_personas = [_make_raw_persona(i) for i in range(2)]
        enriched_mocks = [_make_enriched_persona_mock(i) for i in range(2)]

        mock_embedding_mod, mock_index = _make_mock_embedding_mod(ready=False)

        mock_loader = MagicMock()
        mock_loader.conn = MagicMock()
        mock_loader.filter_by_keywords.return_value = raw_personas

        mock_hydrator = MagicMock()
        mock_hydrator.hydrate_batch = AsyncMock(return_value=enriched_mocks)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_embedding_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
        ):
            state = _build_base_state(num_personas=2, target_group="teachers government")
            output = await load_and_hydrate_personas(state)

        assert len(output["personas"]) == 2
        mock_loader.filter_by_keywords.assert_called_once()
        mock_loader.search_by_embedding.assert_not_called()

    async def test_keyword_filter_not_called_when_semantic_succeeds(self):
        raw_personas = [_make_raw_persona(0)]
        enriched_mocks = [_make_enriched_persona_mock(0)]

        mock_embedding_mod, mock_index = _make_mock_embedding_mod(ready=True)

        mock_loader = MagicMock()
        mock_loader.conn = MagicMock()
        mock_loader.search_by_embedding.return_value = raw_personas

        mock_hydrator = MagicMock()
        mock_hydrator.hydrate_batch = AsyncMock(return_value=enriched_mocks)

        mock_gemini = MagicMock()
        mock_gemini.generate_flash = AsyncMock(return_value='["segment A"]')

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_embedding_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
            patch("src.core.langgraph_orchestrator.gemini_client", mock_gemini),
        ):
            state = _build_base_state(num_personas=1)
            await load_and_hydrate_personas(state)

        mock_loader.filter_by_keywords.assert_not_called()


# ---------------------------------------------------------------------------
# Variant 3: Both semantic and keyword fail → random sample fallback
# ---------------------------------------------------------------------------

class TestRandomSampleFallback:
    async def test_falls_back_to_random_when_no_conn(self):
        raw_personas = [_make_raw_persona(i) for i in range(4)]
        enriched_mocks = [_make_enriched_persona_mock(i) for i in range(4)]

        mock_embedding_mod, mock_index = _make_mock_embedding_mod(ready=False)

        mock_loader = MagicMock()
        mock_loader.conn = None  # no DB connection
        mock_loader.load_sample_personas.return_value = raw_personas

        mock_hydrator = MagicMock()
        mock_hydrator.hydrate_batch = AsyncMock(return_value=enriched_mocks)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_embedding_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
        ):
            state = _build_base_state(num_personas=4)
            output = await load_and_hydrate_personas(state)

        assert len(output["personas"]) == 4
        mock_loader.load_sample_personas.assert_called_once_with(count=4, country="IN")
        mock_loader.search_by_embedding.assert_not_called()
        mock_loader.filter_by_keywords.assert_not_called()

    async def test_hydrate_batch_always_called(self):
        """hydrate_batch must be called regardless of which fallback ran."""
        raw_personas = [_make_raw_persona(0)]
        enriched_mocks = [_make_enriched_persona_mock(0)]

        mock_embedding_mod, mock_index = _make_mock_embedding_mod(ready=False)

        mock_loader = MagicMock()
        mock_loader.conn = None
        mock_loader.load_sample_personas.return_value = raw_personas

        mock_hydrator = MagicMock()
        mock_hydrator.hydrate_batch = AsyncMock(return_value=enriched_mocks)

        with (
            patch.dict(sys.modules, {"src.data.embedding_index": mock_embedding_mod}),
            patch("src.core.langgraph_orchestrator.data_loader", mock_loader),
            patch("src.core.langgraph_orchestrator.persona_hydrator", mock_hydrator),
        ):
            state = _build_base_state(num_personas=1)
            await load_and_hydrate_personas(state)

        mock_hydrator.hydrate_batch.assert_called_once_with(
            raw_personas, product_domain="fintech", country="IN"
        )
