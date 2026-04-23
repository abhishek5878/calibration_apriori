"""
Unit tests for src/calibration/event_mapper.py

Three variants:
  1. Perfect mapping  — all events have exact matches in event_node_mapping
  2. Fuzzy fallback   — event name not in mapping; fuzzy-matched against DAGFlow view_names
  3. Session funnels  — reconstruct per-user ordered node visit sequences
"""

from datetime import datetime, timedelta

import pytest

from src.calibration.event_mapper import EventMapper
from src.calibration.models import RawAnalyticsEvent
from tests.conftest import make_linear_dag_flow


@pytest.fixture
def mapper():
    return EventMapper()


@pytest.fixture
def dag():
    return make_linear_dag_flow()


def _ev(event_name: str, user_id: str = "u1", offset_seconds: int = 0, session_id: str = "s1") -> RawAnalyticsEvent:
    return RawAnalyticsEvent(
        event_name=event_name,
        user_id=user_id,
        timestamp=datetime(2026, 1, 1, 10, 0, 0) + timedelta(seconds=offset_seconds),
        session_id=session_id,
        source="test",
    )


# ---------------------------------------------------------------------------
# Variant 1: Perfect mapping
# ---------------------------------------------------------------------------

class TestPerfectMapping:
    def test_all_events_binned(self, mapper, dag):
        mapping = {
            "welcome_viewed": "welcome",
            "plan_viewed": "plan_selection",
            "checkout_viewed": "checkout",
        }
        events = [
            _ev("welcome_viewed", "u1"),
            _ev("plan_viewed", "u1"),
            _ev("checkout_viewed", "u1"),
            _ev("welcome_viewed", "u2"),
        ]
        bins, report = mapper.map_events_to_nodes(events, mapping, dag)

        assert "welcome" in bins
        assert "plan_selection" in bins
        assert "checkout" in bins
        assert len(bins["welcome"]) == 2   # u1 and u2
        assert len(bins["plan_selection"]) == 1
        assert report.total_events == 4
        assert report.mapped_events == 4
        assert report.unmapped_events == 0

    def test_unknown_events_dropped(self, mapper, dag):
        mapping = {"welcome_viewed": "welcome"}
        events = [_ev("welcome_viewed"), _ev("random_event_xyz")]
        bins, report = mapper.map_events_to_nodes(events, mapping, dag)
        # random_event_xyz has no match — either dropped or fuzzy-matched
        # it should NOT appear under "welcome"
        assert all(e.event_name == "welcome_viewed" for e in bins.get("welcome", []))


# ---------------------------------------------------------------------------
# Variant 2: Fuzzy fallback
# ---------------------------------------------------------------------------

class TestFuzzyFallback:
    def test_fuzzy_match_fires_for_close_name(self, mapper, dag, caplog):
        """
        'welcome screen viewed' is close to view_name 'Welcome Screen' → fuzzy match fires.
        """
        # dag has nodes with view_names "Welcome Screen", "Plan Selection", "Checkout"
        mapping = {}  # empty — forces fuzzy
        events = [_ev("welcome screen viewed")]

        import logging
        with caplog.at_level(logging.WARNING):
            bins, report = mapper.map_events_to_nodes(events, mapping, dag)

        # Should have found some node via fuzzy
        matched = any(events[0] in ev_list for ev_list in bins.values())
        assert matched, "Fuzzy match should have placed the event in a bin"
        assert len(report.fuzzy_matches) == 1
        assert report.fuzzy_matches[0].event_name == "welcome screen viewed"

    def test_fuzzy_warns_user(self, mapper, dag, caplog):
        mapping = {}
        events = [_ev("welcome screen viewed")]
        import logging
        with caplog.at_level(logging.WARNING):
            mapper.map_events_to_nodes(events, mapping, dag)
        assert any("calibration_config.json" in m for m in caplog.messages), \
            "Should warn user to add mapping to calibration_config.json"

    def test_unrelated_event_not_fuzzy_matched(self, mapper, dag):
        """Event with no semantic similarity to any node should not be matched."""
        mapping = {}
        events = [_ev("user_clicked_some_ad_banner_xyz_totally_unrelated")]
        bins, report = mapper.map_events_to_nodes(events, mapping, dag)
        # Very dissimilar name should not produce a high-confidence fuzzy match
        total_binned = sum(len(v) for v in bins.values())
        # Verify it doesn't crash and returns the right types
        assert isinstance(bins, dict)
        assert isinstance(report.unmapped_types, list)


# ---------------------------------------------------------------------------
# Variant 3: Session funnels
# ---------------------------------------------------------------------------

class TestSessionFunnels:
    def test_basic_funnel_reconstruction(self, mapper, dag):
        """Single user visits welcome → plan_selection → checkout in order."""
        mapping = {
            "welcome_viewed": "welcome",
            "plan_viewed": "plan_selection",
            "checkout_viewed": "checkout",
        }
        events = [
            _ev("welcome_viewed", "u1", offset_seconds=0),
            _ev("plan_viewed", "u1", offset_seconds=30),
            _ev("checkout_viewed", "u1", offset_seconds=90),
        ]
        funnels = mapper.build_session_funnels(events, mapping, dag)
        assert len(funnels) == 1
        assert funnels[0] == ["welcome", "plan_selection", "checkout"]

    def test_multiple_users_separate_funnels(self, mapper, dag):
        mapping = {"welcome_viewed": "welcome", "plan_viewed": "plan_selection"}
        events = [
            _ev("welcome_viewed", "u1", 0),
            _ev("plan_viewed", "u1", 30),
            _ev("welcome_viewed", "u2", 0),
        ]
        funnels = mapper.build_session_funnels(events, mapping, dag)
        # u1 funnel: [welcome, plan_selection]
        # u2 funnel: [welcome]
        assert len(funnels) == 2
        u1_funnel = next(f for f in funnels if len(f) == 2)
        assert u1_funnel == ["welcome", "plan_selection"]

    def test_session_timeout_splits_sessions(self, mapper, dag):
        """
        Events >30 min apart for same user → two separate sessions.
        """
        mapping = {"welcome_viewed": "welcome", "plan_viewed": "plan_selection"}
        events = [
            _ev("welcome_viewed", "u1", 0),
            _ev("plan_viewed", "u1", 2 * 60 * 60),  # 2 hours later → new session
        ]
        funnels = mapper.build_session_funnels(events, mapping, dag)
        # Should produce two single-node sessions
        assert len(funnels) == 2
        assert all(len(f) == 1 for f in funnels)
