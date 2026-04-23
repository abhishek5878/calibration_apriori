"""
Abstract base for all analytics connectors + event merging utilities.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import List

from src.calibration.models import AnalyticsSourceConfig, RawAnalyticsEvent

logger = logging.getLogger(__name__)


class AnalyticsConnector(ABC):
    """All connectors implement this interface."""

    @abstractmethod
    async def fetch_events(
        self,
        config: AnalyticsSourceConfig,
        start_date: datetime,
        end_date: datetime,
    ) -> List[RawAnalyticsEvent]:
        """Fetch raw events from the source and return normalised RawAnalyticsEvent list."""
        ...


def merge_events(event_lists: List[List[RawAnalyticsEvent]]) -> List[RawAnalyticsEvent]:
    """
    Merge events from multiple connectors.

    Deduplication: events with the same (user_id, event_name) within a 5-second
    window from the same or different sources are collapsed — the first seen wins.
    This prevents double-counting when Mixpanel and a CSV export overlap.
    """
    all_events: List[RawAnalyticsEvent] = []
    for events in event_lists:
        all_events.extend(events)

    # Sort by (user_id, event_name, timestamp)
    all_events.sort(key=lambda e: (e.user_id, e.event_name, e.timestamp))

    deduped: List[RawAnalyticsEvent] = []
    prev: RawAnalyticsEvent | None = None
    window = timedelta(seconds=5)

    for ev in all_events:
        if prev is None:
            deduped.append(ev)
            prev = ev
            continue
        same_user = ev.user_id == prev.user_id
        same_event = ev.event_name == prev.event_name
        within_window = abs((ev.timestamp - prev.timestamp).total_seconds()) <= window.total_seconds()
        if same_user and same_event and within_window:
            # Duplicate — skip
            continue
        deduped.append(ev)
        prev = ev

    logger.info(
        "merge_events: %d raw → %d after dedup",
        sum(len(lst) for lst in event_lists),
        len(deduped),
    )
    return deduped


def date_range_from_config(config: AnalyticsSourceConfig) -> tuple[datetime, datetime]:
    end = datetime.utcnow()
    start = end - timedelta(days=config.date_range_days)
    return start, end
