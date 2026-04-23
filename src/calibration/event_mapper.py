"""
EventMapper — maps raw analytics event names → DAG node_ids and builds session funnels.

Two modes:
  1. Direct mapping: exact match in the event_node_mapping dict.
  2. Fuzzy fallback: difflib SequenceMatcher against DAGFlow view_names —
     warns when a match is found so the user can add it to calibration_config.json.

Session funnels reconstruct per-user ordered node_id visit sequences, which are
then used by MetricsExtractor to compute real drop-off rates per node.

map_events_to_nodes() now returns a (node_bins, MappingReport) tuple so callers
can surface diagnostic info without re-processing the events.
"""

from __future__ import annotations

import difflib
import logging
from collections import defaultdict
from datetime import timedelta
from typing import Dict, List, Optional, Tuple

from src.calibration.models import FuzzyMatchRecord, MappingReport, RawAnalyticsEvent
from src.core.dag_flow import DAGFlow

logger = logging.getLogger(__name__)

# A session ends if no events are seen for this many minutes.
SESSION_TIMEOUT_MINUTES = 30


class EventMapper:

    def map_events_to_nodes(
        self,
        events: List[RawAnalyticsEvent],
        mapping: Dict[str, str],  # event_name → node_id
        dag_flow: DAGFlow,
    ) -> Tuple[Dict[str, List[RawAnalyticsEvent]], MappingReport]:
        """
        Bin raw analytics events into per-node buckets.

        Returns:
          (node_bins, report) where:
            node_bins — {node_id: [events mapped to this node]}
            report    — MappingReport with exact/fuzzy/unmapped diagnostics
        """
        node_bins: Dict[str, List[RawAnalyticsEvent]] = defaultdict(list)

        # Pre-build fuzzy candidates: (view_name.lower(), node_id) tuples
        view_to_node: List[Tuple[str, str]] = [
            (node.view_name.lower(), nid)
            for nid, node in dag_flow.nodes.items()
        ]

        exact_types: set[str] = set()
        fuzzy_records: List[FuzzyMatchRecord] = []
        fuzzy_seen: set[str] = set()
        unmapped_types: set[str] = set()
        mapped_count = 0

        for ev in events:
            node_id = mapping.get(ev.event_name)
            if node_id:
                node_bins[node_id].append(ev)
                exact_types.add(ev.event_name)
                mapped_count += 1
                continue

            # Fuzzy fallback: try to match against view names
            fuzzy_node, confidence = self._fuzzy_match(ev.event_name, view_to_node)
            if fuzzy_node:
                node_bins[fuzzy_node].append(ev)
                mapped_count += 1
                if ev.event_name not in fuzzy_seen:
                    fuzzy_seen.add(ev.event_name)
                    fuzzy_records.append(FuzzyMatchRecord(
                        event_name=ev.event_name,
                        matched_node_id=fuzzy_node,
                        confidence=round(confidence, 3),
                    ))
                    logger.warning(
                        "EventMapper: fuzzy-matched '%s' → node '%s' (%.0f%%). "
                        "Add to calibration_config.json event_node_mapping to suppress.",
                        ev.event_name, fuzzy_node, confidence * 100,
                    )
            else:
                unmapped_types.add(ev.event_name)

        report = MappingReport(
            total_events=len(events),
            mapped_events=mapped_count,
            unmapped_events=len(events) - mapped_count,
            exact_matched_types=sorted(exact_types),
            fuzzy_matches=fuzzy_records,
            unmapped_types=sorted(unmapped_types),
            nodes_with_data=sorted(node_bins.keys()),
        )

        logger.info(
            "EventMapper: %d/%d events mapped → %d nodes "
            "(exact: %d types, fuzzy: %d types, unmapped: %d types)",
            mapped_count, len(events), len(node_bins),
            len(exact_types), len(fuzzy_records), len(unmapped_types),
        )
        return dict(node_bins), report

    def _fuzzy_match(
        self,
        event_name: str,
        view_to_node: List[Tuple[str, str]],
        threshold: float = 0.55,
    ) -> Tuple[Optional[str], float]:
        """Return (node_id, confidence) of best fuzzy view_name match, or (None, 0)."""
        cleaned = event_name.lower().replace("_", " ").replace("-", " ")
        best_score = 0.0
        best_node: Optional[str] = None
        for view_lower, nid in view_to_node:
            score = difflib.SequenceMatcher(None, cleaned, view_lower).ratio()
            if score > best_score:
                best_score = score
                best_node = nid
        if best_score >= threshold:
            return best_node, best_score
        return None, 0.0

    def build_session_funnels(
        self,
        events: List[RawAnalyticsEvent],
        mapping: Dict[str, str],
        dag_flow: DAGFlow,
    ) -> List[List[str]]:
        """
        Reconstruct per-user ordered sequences of node_ids visited.
        Returns list of per-session node_id sequences (strings only).
        """
        timed = self.build_timed_session_funnels(events, mapping, dag_flow)
        return [[node_id for node_id, _ in session] for session in timed]

    def build_timed_session_funnels(
        self,
        events: List[RawAnalyticsEvent],
        mapping: Dict[str, str],
        dag_flow: DAGFlow,
    ) -> List[List[Tuple[str, Optional[float]]]]:
        """
        Reconstruct per-user ordered sequences of (node_id, time_spent_seconds).

        time_spent_seconds is taken from the event's properties if available,
        otherwise estimated as the gap to the next event in the session.
        Used by RealMetricsExtractor for time-weighted drop-off attribution.
        """
        node_bins, _ = self.map_events_to_nodes(events, mapping, dag_flow)

        event_to_node: Dict[int, str] = {}
        for node_id, ev_list in node_bins.items():
            for ev in ev_list:
                event_to_node[id(ev)] = node_id

        user_events: Dict[str, List[RawAnalyticsEvent]] = defaultdict(list)
        for ev in events:
            if id(ev) in event_to_node:
                user_events[ev.user_id].append(ev)

        timeout = timedelta(minutes=SESSION_TIMEOUT_MINUTES)
        funnels: List[List[Tuple[str, Optional[float]]]] = []

        for user_ev_list in user_events.values():
            user_ev_list.sort(key=lambda e: e.timestamp)
            session_evs: List[RawAnalyticsEvent] = []
            prev_ts = None

            for ev in user_ev_list:
                if event_to_node.get(id(ev)) is None:
                    continue
                if prev_ts and (ev.timestamp - prev_ts) > timeout:
                    if session_evs:
                        funnels.append(self._evs_to_timed_funnel(session_evs, event_to_node))
                    session_evs = []
                session_evs.append(ev)
                prev_ts = ev.timestamp

            if session_evs:
                funnels.append(self._evs_to_timed_funnel(session_evs, event_to_node))

        logger.info(
            "build_timed_session_funnels: %d users → %d sessions",
            len(user_events),
            len(funnels),
        )
        return funnels

    def _evs_to_timed_funnel(
        self,
        evs: List[RawAnalyticsEvent],
        event_to_node: Dict[int, str],
    ) -> List[Tuple[str, Optional[float]]]:
        """Convert a sorted list of session events to (node_id, time_spent) tuples."""
        result = []
        for i, ev in enumerate(evs):
            node_id = event_to_node.get(id(ev))
            if node_id is None:
                continue
            # Try explicit time_spent from properties first
            t = ev.properties.get("time_spent_seconds") or ev.properties.get("duration")
            time_spent: Optional[float] = None
            if t is not None:
                try:
                    time_spent = float(t)
                except (TypeError, ValueError):
                    pass
            # Fall back to gap to next event in session
            if time_spent is None and i + 1 < len(evs):
                gap = (evs[i + 1].timestamp - ev.timestamp).total_seconds()
                if 0 < gap < SESSION_TIMEOUT_MINUTES * 60:
                    time_spent = gap
            result.append((node_id, time_spent))
        return result
