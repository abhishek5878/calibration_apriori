"""
RealMetricsExtractor — computes RealNodeMetrics from session funnels and raw analytics events.

For each DAG node:
  - drop_off_rate_pct: fraction of sessions that reached this node but didn't go further
  - avg_time_on_screen_seconds: median time_spent_seconds from event properties
  - conversion_rate_pct: for TERMINAL nodes, fraction of ALL sessions that completed
  - choice_distribution: distribution of choice-related event properties (e.g. plan_name)

Also extracts SimulatedNodeMetrics from the journey_results list returned by the
simulation pipeline, so the delta computer can compare both on equal footing.
"""

from __future__ import annotations

import logging
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from src.calibration.models import RawAnalyticsEvent, RealNodeMetrics, SimulatedNodeMetrics
from src.core.dag_flow import DAGFlow

# A user who dwelt LONG_DWELL_MULTIPLIER × median time on a node before the
# next node's drop-off is likely to have made their "leave" decision at the
# long-dwell node, not the one they technically exited from.
_LONG_DWELL_MULTIPLIER = 1.8
_MIN_DWELL_SECONDS = 10.0  # don't re-attribute very short dwells

logger = logging.getLogger(__name__)


class RealMetricsExtractor:

    def extract_node_metrics(
        self,
        session_funnels: List[List[str]],  # per-session ordered node_id lists
        node_events: Dict[str, List[RawAnalyticsEvent]],  # per-node raw events
        dag_flow: DAGFlow,
    ) -> Dict[str, RealNodeMetrics]:
        """
        Compute RealNodeMetrics for every node in dag_flow that has observable data.

        A node is "reached" if it appears in at least one session funnel.
        A session "dropped off" at a node if that node is the LAST in the funnel
        (i.e. no subsequent node was visited in the same session).
        """
        # Count reached and continued for each node
        reached: Dict[str, int] = Counter()
        continued: Dict[str, int] = Counter()
        total_sessions = len(session_funnels)

        for funnel in session_funnels:
            seen_in_session: set = set()
            for i, node_id in enumerate(funnel):
                reached[node_id] += 1
                seen_in_session.add(node_id)
                if i < len(funnel) - 1:
                    # This node was NOT the last — user continued
                    continued[node_id] += 1

        metrics: Dict[str, RealNodeMetrics] = {}
        now = datetime.utcnow()

        for node_id, node in dag_flow.nodes.items():
            r = reached.get(node_id, 0)
            if r == 0:
                continue  # node not observed in analytics

            c = continued.get(node_id, 0)
            drop_rate = ((r - c) / r * 100.0) if r > 0 else 0.0

            # Time on screen from event properties
            times = []
            for ev in node_events.get(node_id, []):
                t = ev.properties.get("time_spent_seconds") or ev.properties.get("duration")
                if t is not None:
                    try:
                        times.append(float(t))
                    except (TypeError, ValueError):
                        pass
            avg_time = statistics.median(times) if times else None

            # Conversion rate for TERMINAL nodes
            # Use sessions that CONTINUED past the terminal node (i.e. completed the flow),
            # not sessions that merely reached it. This correctly handles flows where
            # a virtual "flow_complete" event is mapped beyond the terminal node —
            # those sessions appear in `continued[node_id]`, not just `reached[node_id]`.
            # Example: ai_chat reached=68, continued=62 (onboarding_complete) → 62/94 = 65.9%
            conv_rate = None
            if node.node_type == "TERMINAL":
                c_val = continued.get(node_id, 0)
                conv_rate = (c_val / total_sessions * 100.0) if total_sessions > 0 else 0.0

            # Choice distribution from event properties.
            # For BRANCH nodes: distribution over named plan/option choices.
            # For LINEAR nodes: binary CONTINUE/DROP_OFF distribution.
            # This ensures Decision Alignment (TVD) is computable for all node types,
            # matching Blok's "decision-level alignment at every decision point".
            choice_dist = self._extract_choice_distribution(
                node_events.get(node_id, [])
            )
            if not choice_dist and r > 0:
                # Linear node — use binary drop/continue distribution
                drop_frac = (r - c) / r
                cont_frac = c / r
                choice_dist = {
                    "CONTINUE": round(cont_frac, 4),
                    "DROP_OFF": round(drop_frac, 4),
                }

            metrics[node_id] = RealNodeMetrics(
                node_id=node_id,
                drop_off_rate_pct=drop_rate,
                avg_time_on_screen_seconds=avg_time,
                conversion_rate_pct=conv_rate,
                choice_distribution=choice_dist,
                sample_size=r,
                source=self._dominant_source(node_events.get(node_id, [])),
                observed_at=now,
            )

        logger.info(
            "RealMetricsExtractor: computed metrics for %d / %d nodes",
            len(metrics),
            len(dag_flow.nodes),
        )
        return metrics

    def extract_node_metrics_timed(
        self,
        timed_funnels: List[List[Tuple[str, Optional[float]]]],
        node_events: Dict[str, List[RawAnalyticsEvent]],
        dag_flow: DAGFlow,
    ) -> Dict[str, RealNodeMetrics]:
        """
        Like extract_node_metrics but uses timing info to re-attribute drop-offs.

        Problem: a user who spends 90 seconds reading the Features screen, then
        visits Registration and immediately closes the app, is logged as a
        "Registration dropout." But their decision to leave was made at Features.
        Attribution to Registration poisons that node's offset.

        Fix: for each session that ends at node N, check dwell time at node N-1.
        If dwell_at_N-1 > LONG_DWELL_MULTIPLIER × median_dwell_at_N-1 AND
        dwell_at_N < median_dwell_at_N (user barely looked at N), attribute the
        drop to N-1 instead of N.

        Returns RealNodeMetrics with corrected drop-off counts + attribution metadata.
        """
        # First compute per-node median dwell times across all sessions
        node_dwell_times: Dict[str, List[float]] = defaultdict(list)
        for session in timed_funnels:
            for node_id, t in session:
                if t is not None and t >= _MIN_DWELL_SECONDS:
                    node_dwell_times[node_id].append(t)

        median_dwell: Dict[str, float] = {
            nid: statistics.median(times)
            for nid, times in node_dwell_times.items()
            if times
        }

        # Re-attribute drops: plain funnel lists with adjusted drop node
        plain_funnels: List[List[str]] = []
        attribution_shifts: Dict[str, int] = Counter()  # node → how many drops shifted here

        for session in timed_funnels:
            if len(session) < 2:
                plain_funnels.append([nid for nid, _ in session])
                continue

            node_ids = [nid for nid, _ in session]
            times = [t for _, t in session]
            last_idx = len(session) - 1

            # Check if we should re-attribute the drop at last_idx to last_idx-1
            drop_node = node_ids[last_idx]
            prev_node = node_ids[last_idx - 1]
            prev_dwell = times[last_idx - 1]
            last_dwell = times[last_idx]

            med_prev = median_dwell.get(prev_node)
            med_last = median_dwell.get(drop_node)

            should_shift = (
                prev_dwell is not None
                and med_prev is not None
                and prev_dwell >= _LONG_DWELL_MULTIPLIER * med_prev
                and prev_dwell >= _MIN_DWELL_SECONDS
                and (last_dwell is None or med_last is None or last_dwell < 0.5 * med_last)
            )

            if should_shift:
                # Drop is attributed to N-1; session appears to end at N-1
                plain_funnels.append(node_ids[:last_idx])
                attribution_shifts[prev_node] += 1
                logger.debug(
                    "Drop re-attributed: %s → %s (dwell %.1fs vs median %.1fs)",
                    drop_node, prev_node, prev_dwell, med_prev,
                )
            else:
                plain_funnels.append(node_ids)

        if attribution_shifts:
            logger.info(
                "Time-weighted attribution shifted %d drop(s): %s",
                sum(attribution_shifts.values()),
                dict(attribution_shifts),
            )

        return self.extract_node_metrics(plain_funnels, node_events, dag_flow)

    def _extract_choice_distribution(
        self, events: List[RawAnalyticsEvent]
    ) -> Dict[str, float]:
        """
        Extract choice distribution from event properties.

        Looks for common choice-related property keys:
          plan_name, plan, selected_plan, choice, option, tier
        """
        choice_keys = ["plan_name", "plan", "selected_plan", "choice", "option", "tier", "selected"]
        counts: Counter = Counter()
        for ev in events:
            for key in choice_keys:
                val = ev.properties.get(key)
                if val and isinstance(val, str):
                    counts[val.strip()] += 1
                    break

        total = sum(counts.values())
        if total == 0:
            return {}
        return {k: round(v / total, 4) for k, v in counts.most_common()}

    def _dominant_source(self, events: List[RawAnalyticsEvent]) -> str:
        if not events:
            return "unknown"
        sources = Counter(ev.source for ev in events)
        return sources.most_common(1)[0][0]


class SimulatedMetricsExtractor:
    """Extract SimulatedNodeMetrics from journey_results list."""

    def extract(self, journey_results: List[Dict[str, Any]]) -> Dict[str, SimulatedNodeMetrics]:
        """
        Compute per-node simulated metrics from the raw journey_results list
        returned by the LangGraph simulation pipeline.
        """
        # Collect per-node stats across all journeys
        node_stats: Dict[str, dict] = defaultdict(lambda: {
            "reached": 0,
            "dropped": 0,
            "times": [],
            "trust_scores": [],
            "clarity_scores": [],
            "value_scores": [],
            "choices": Counter(),
        })

        for journey in journey_results:
            decisions = journey.get("decisions", [])
            for dec in decisions:
                nid = dec.get("node_id", "")
                if not nid:
                    continue
                s = node_stats[nid]
                s["reached"] += 1
                outcome = dec.get("decision_outcome", "")
                if "DROP_OFF" in outcome or outcome == "DROP_OFF":
                    s["dropped"] += 1
                t = dec.get("time_spent_seconds")
                if t is not None:
                    s["times"].append(float(t))
                for score_key, target in [
                    ("trust_score", "trust_scores"),
                    ("clarity_score", "clarity_scores"),
                    ("value_perception_score", "value_scores"),
                ]:
                    v = dec.get(score_key)
                    if v is not None:
                        s[target].append(float(v))
                choice = dec.get("selected_choice", "")
                if choice:
                    s["choices"][choice] += 1

        metrics: Dict[str, SimulatedNodeMetrics] = {}
        for node_id, s in node_stats.items():
            r = s["reached"]
            d = s["dropped"]
            drop_rate = (d / r * 100.0) if r > 0 else 0.0

            total_choices = sum(s["choices"].values())
            if total_choices > 0:
                choice_dist = {k: round(v / total_choices, 4) for k, v in s["choices"].most_common()}
            elif r > 0:
                # Linear node — binary CONTINUE/DROP_OFF distribution so TVD is computable
                choice_dist = {
                    "CONTINUE": round((r - d) / r, 4),
                    "DROP_OFF": round(d / r, 4),
                }
            else:
                choice_dist = {}

            metrics[node_id] = SimulatedNodeMetrics(
                node_id=node_id,
                drop_off_rate_pct=drop_rate,
                avg_time_on_screen_seconds=statistics.mean(s["times"]) if s["times"] else 0.0,
                avg_trust_score=statistics.mean(s["trust_scores"]) if s["trust_scores"] else 0.0,
                avg_clarity_score=statistics.mean(s["clarity_scores"]) if s["clarity_scores"] else 0.0,
                avg_value_score=statistics.mean(s["value_scores"]) if s["value_scores"] else 0.0,
                choice_distribution=choice_dist,
                sample_size=r,
            )

        return metrics
