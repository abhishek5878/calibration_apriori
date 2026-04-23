"""
Unit tests for the analyze_drop_off_clusters LangGraph node
and the underlying drop_off_analyzer pipeline functions.

Node: analyze_drop_off_clusters
Role: Embed + cluster drop-off reasonings across all persona journeys.
      Uses sentence-transformers (mocked) and HDBSCAN.

Also tests sub-functions directly:
  extract_decision_log, find_drop_off_hotspots, cluster_reasonings,
  generate_cluster_label, analyze_drop_offs

Input shape (node):
    state["journey_results"] — List[Dict] of serialized journey results

Output shape (node):
    {
        "drop_off_analysis": {
            "top_n_screens": int,
            "total_drop_offs_analyzed": int,
            "screens": {
                "<screen_id>": {
                    "total_drop_offs": int,
                    "clusters": [
                        {
                            "cluster_id": int,
                            "label": str,
                            "persona_count": int,
                            "sample_reasonings": [str, ...]
                        }
                    ]
                }
            }
        }
    }

Test variants:
    1. No journey results → empty screens, 0 drop-offs analyzed
    2. All personas completed (0 drop-offs) → 0 analyzed, empty screens
    3. Mixed: 4 drops across 2 screens → correct hotspots, clusters per screen
"""

import numpy as np
import pytest
from unittest.mock import patch

from src.core.drop_off_analyzer import (
    extract_decision_log,
    find_drop_off_hotspots,
    cluster_reasonings,
    generate_cluster_label,
    analyze_drop_offs,
)
from src.core.langgraph_orchestrator import analyze_drop_off_clusters
from tests.conftest import (
    make_completed_journey_dict,
    make_dropped_journey_dict,
    make_journey_results,
    make_linear_dag_flow,
)


# ---------------------------------------------------------------------------
# Helper: mock embed_reasonings to return deterministic fake embeddings
# ---------------------------------------------------------------------------

def _fake_embeddings(texts):
    """Return unique fixed-dimension embeddings without running the real model."""
    rng = np.random.default_rng(42)
    return rng.random((len(texts), 32)).astype(np.float32)


# ===========================================================================
# Sub-function tests
# ===========================================================================

class TestExtractDecisionLog:
    def test_empty_results(self):
        df = extract_decision_log([])
        assert list(df.columns) == ["persona_id", "screen_id", "decision", "reasoning"]
        assert len(df) == 0

    def test_maps_drop_off_outcome(self):
        results = [make_dropped_journey_dict()]
        df = extract_decision_log(results)
        drop_rows = df[df["decision"] == "drop_off"]
        proceed_rows = df[df["decision"] == "proceed"]
        assert len(drop_rows) == 1
        assert len(proceed_rows) >= 1  # welcome screen CONTINUE

    def test_uses_drop_off_reason_as_fallback(self):
        """If reasoning is empty, drop_off_reason should be used."""
        results = [
            {
                "persona_uuid": "p-fallback",
                "decisions": [
                    {
                        "node_id": "checkout",
                        "decision_outcome": "DROP_OFF",
                        "reasoning": "",
                        "drop_off_reason": "Changed my mind at checkout",
                    }
                ],
            }
        ]
        df = extract_decision_log(results)
        row = df[df["decision"] == "drop_off"].iloc[0]
        assert row["reasoning"] == "Changed my mind at checkout"


class TestFindDropOffHotspots:
    def test_no_drops_returns_empty(self):
        results = [make_completed_journey_dict() for _ in range(3)]
        df = extract_decision_log(results)
        hotspots = find_drop_off_hotspots(df, top_n=3)
        assert hotspots.empty

    def test_returns_top_n_sorted(self):
        # 3 drops at plan_selection, 1 drop at checkout
        results = [
            make_dropped_journey_dict(drop_at_node="plan_selection") for _ in range(3)
        ] + [make_dropped_journey_dict(drop_at_node="checkout")]
        df = extract_decision_log(results)
        hotspots = find_drop_off_hotspots(df, top_n=2)

        assert len(hotspots) == 2
        assert hotspots.iloc[0]["screen_id"] == "plan_selection"
        assert hotspots.iloc[0]["drop_off_count"] == 3
        assert hotspots.iloc[1]["screen_id"] == "checkout"
        assert hotspots.iloc[1]["drop_off_count"] == 1


class TestClusterReasonings:
    def test_single_embedding_returns_zero_label(self):
        emb = np.array([[0.1, 0.2, 0.3]])
        labels = cluster_reasonings(emb)
        assert labels[0] == 0

    def test_two_similar_texts_cluster_together_or_noise(self):
        emb = np.array([[0.1, 0.2], [0.1, 0.21]])  # nearly identical
        labels = cluster_reasonings(emb)
        assert len(labels) == 2


class TestGenerateClusterLabel:
    def test_joins_up_to_three_samples(self):
        samples = ["Too expensive", "Price high", "Can't afford it", "Not worth it"]
        label = generate_cluster_label(samples)
        # Should use first 3 samples joined by " | "
        assert "Too expensive" in label
        assert "Price high" in label
        assert "Can't afford it" in label
        # 4th sample should not appear (capped at 3)
        assert "Not worth it" not in label

    def test_empty_samples_returns_empty(self):
        label = generate_cluster_label([])
        assert label == ""

    def test_truncates_long_samples(self):
        long_sample = "x" * 200
        label = generate_cluster_label([long_sample])
        assert len(label) <= 80


# ===========================================================================
# analyze_drop_offs pipeline tests
# ===========================================================================

class TestAnalyzeDropOffs:
    @patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embeddings)
    def test_variant1_no_journey_results(self, mock_embed):
        """No journey results → empty screens, 0 analyzed."""
        result = analyze_drop_offs([], top_n=3)

        assert result["top_n_screens"] == 3
        assert result["total_drop_offs_analyzed"] == 0
        assert result["screens"] == {}
        mock_embed.assert_not_called()

    @patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embeddings)
    def test_variant2_all_completed_no_drops(self, mock_embed):
        """All personas completed → 0 drop-offs analyzed, empty screens."""
        results = [make_completed_journey_dict() for _ in range(5)]
        result = analyze_drop_offs(results, top_n=3)

        assert result["total_drop_offs_analyzed"] == 0
        assert result["screens"] == {}
        mock_embed.assert_not_called()

    @patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embeddings)
    def test_variant3_mixed_drops_across_two_screens(self, mock_embed):
        """4 drops: 3 at plan_selection, 1 at checkout → 2 screens analyzed."""
        results = (
            [make_completed_journey_dict() for _ in range(3)]
            + [make_dropped_journey_dict(drop_at_node="plan_selection") for _ in range(3)]
            + [make_dropped_journey_dict(drop_at_node="checkout")]
        )
        result = analyze_drop_offs(results, top_n=3)

        # Structural checks
        assert result["top_n_screens"] == 3
        assert result["total_drop_offs_analyzed"] == 4
        assert "plan_selection" in result["screens"]
        assert "checkout" in result["screens"]

        # plan_selection screen detail
        ps = result["screens"]["plan_selection"]
        assert ps["total_drop_offs"] == 3
        assert isinstance(ps["clusters"], list)
        assert len(ps["clusters"]) >= 1

        # Each cluster has required keys
        for cluster in ps["clusters"]:
            assert "cluster_id" in cluster
            assert "label" in cluster
            assert "persona_count" in cluster
            assert "sample_reasonings" in cluster
            assert isinstance(cluster["sample_reasonings"], list)

        # checkout screen
        co = result["screens"]["checkout"]
        assert co["total_drop_offs"] == 1

        # embed was called (we had valid reasonings)
        mock_embed.assert_called()


# ===========================================================================
# Node-level tests (calls analyze_drop_off_clusters directly)
# ===========================================================================

class TestAnalyzeDropOffClustersNode:
    @patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embeddings)
    async def test_node_returns_drop_off_analysis_key(self, mock_embed):
        """Node must return dict with 'drop_off_analysis' key."""
        flow = make_linear_dag_flow()
        results = make_journey_results(n_completed=2, n_dropped=3)
        state = {
            "simulation_id": "sim-node-test",
            "flow": flow,
            "journey_results": results,
            "target_group": "test",
            "num_personas": 5,
            "max_concurrent": 3,
            "expected_completion_rate_pct": None,
            "simulation_intent": None,
            "personas": [],
            "drop_off_analysis": {},
            "insights": {},
        }

        output = await analyze_drop_off_clusters(state)

        assert "drop_off_analysis" in output
        analysis = output["drop_off_analysis"]
        assert "top_n_screens" in analysis
        assert "total_drop_offs_analyzed" in analysis
        assert "screens" in analysis

    @patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embeddings)
    async def test_node_with_empty_journey_results(self, mock_embed):
        """Node with no journeys → drop_off_analysis with 0 analyzed."""
        flow = make_linear_dag_flow()
        state = {
            "simulation_id": "sim-empty",
            "flow": flow,
            "journey_results": [],
            "target_group": "test",
            "num_personas": 0,
            "max_concurrent": 3,
            "expected_completion_rate_pct": None,
            "simulation_intent": None,
            "personas": [],
            "drop_off_analysis": {},
            "insights": {},
        }

        output = await analyze_drop_off_clusters(state)

        assert output["drop_off_analysis"]["total_drop_offs_analyzed"] == 0
        assert output["drop_off_analysis"]["screens"] == {}

    @patch("src.core.drop_off_analyzer.embed_reasonings", side_effect=_fake_embeddings)
    async def test_node_with_all_drops_single_screen(self, mock_embed):
        """5 personas all drop at plan_selection → 1 screen, 5 analyzed."""
        flow = make_linear_dag_flow()
        results = [
            make_dropped_journey_dict(
                drop_at_node="plan_selection",
                drop_reason=f"Cannot afford premium tier — persona {i}",
            )
            for i in range(5)
        ]
        state = {
            "simulation_id": "sim-all-drop",
            "flow": flow,
            "journey_results": results,
            "target_group": "test",
            "num_personas": 5,
            "max_concurrent": 3,
            "expected_completion_rate_pct": None,
            "simulation_intent": None,
            "personas": [],
            "drop_off_analysis": {},
            "insights": {},
        }

        output = await analyze_drop_off_clusters(state)

        analysis = output["drop_off_analysis"]
        assert analysis["total_drop_offs_analyzed"] == 5
        assert "plan_selection" in analysis["screens"]
        assert analysis["screens"]["plan_selection"]["total_drop_offs"] == 5
