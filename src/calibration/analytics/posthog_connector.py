"""
PostHog analytics connector.

Uses the PostHog Query API with HogQL to export raw events.
https://posthog.com/docs/api/query

Required credential keys in AnalyticsSourceConfig.credentials:
  project_id      — PostHog project numeric ID
  api_key_env     — Name of the env var holding the personal API key
                    e.g. "POSTHOG_API_KEY" → reads os.environ["POSTHOG_API_KEY"]
  host            — Optional, defaults to "https://app.posthog.com"

Optional filter keys in AnalyticsSourceConfig.filters:
  event_names     — comma-separated list to restrict to specific events
  properties      — dict of property filters (passed as HogQL WHERE clauses)
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import List

import httpx

from src.calibration.analytics.base import AnalyticsConnector
from src.calibration.models import AnalyticsSourceConfig, RawAnalyticsEvent

logger = logging.getLogger(__name__)


class PostHogConnector(AnalyticsConnector):

    async def fetch_events(
        self,
        config: AnalyticsSourceConfig,
        start_date: datetime,
        end_date: datetime,
    ) -> List[RawAnalyticsEvent]:
        api_key = os.environ.get(config.credentials.get("api_key_env", "POSTHOG_API_KEY"), "")
        project_id = config.credentials.get("project_id", "")
        host = config.credentials.get("host", "https://app.posthog.com").rstrip("/")

        if not api_key or not project_id:
            logger.warning("PostHog credentials not set — skipping")
            return []

        # Build HogQL query
        event_filter = ""
        if config.filters.get("event_names"):
            names = [f"'{n.strip()}'" for n in config.filters["event_names"].split(",")]
            event_filter = f"AND event IN ({', '.join(names)})"

        query = f"""
            SELECT
                event,
                distinct_id,
                timestamp,
                properties,
                session_id
            FROM events
            WHERE timestamp >= '{start_date.strftime("%Y-%m-%d")}'
              AND timestamp <= '{end_date.strftime("%Y-%m-%d")}'
              {event_filter}
            ORDER BY timestamp ASC
            LIMIT 100000
        """

        url = f"{host}/api/projects/{project_id}/query"
        events: List[RawAnalyticsEvent] = []

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"query": {"kind": "HogQLQuery", "query": query}},
                )
                response.raise_for_status()
                data = response.json()
                results = data.get("results", [])
                columns = data.get("columns", ["event", "distinct_id", "timestamp", "properties", "session_id"])

                for row in results:
                    row_dict = dict(zip(columns, row))
                    events.append(self._parse(row_dict))
        except Exception as e:
            logger.error("PostHog fetch failed: %s", e)

        logger.info("PostHog: fetched %d events", len(events))
        return events

    def _parse(self, row: dict) -> RawAnalyticsEvent:
        props = row.get("properties", {})
        if isinstance(props, str):
            try:
                props = json.loads(props)
            except Exception:
                props = {}

        ts_raw = row.get("timestamp", "")
        try:
            timestamp = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
        except Exception:
            timestamp = datetime.utcnow()

        return RawAnalyticsEvent(
            event_name=row.get("event", "unknown"),
            user_id=str(row.get("distinct_id", "unknown")),
            timestamp=timestamp,
            properties=props,
            session_id=str(row.get("session_id", "")),
            source="posthog",
        )
