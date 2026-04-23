"""
Mixpanel analytics connector.

Uses the Mixpanel Raw Export API (https://developer.mixpanel.com/reference/export-api)
which returns one JSON object per line (NDJSON stream).

Required credential keys in AnalyticsSourceConfig.credentials:
  project_token   — Mixpanel project token (used as project identifier)
  api_secret_env  — Name of the env var holding the API secret
                    e.g. "MIXPANEL_API_SECRET" → reads os.environ["MIXPANEL_API_SECRET"]

Optional filter keys in AnalyticsSourceConfig.filters:
  event_names     — comma-separated list to restrict export (e.g. "plan_viewed,plan_selected")
  where           — Mixpanel expression filter (JQL-style)
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import List

import httpx

from src.calibration.analytics.base import AnalyticsConnector, date_range_from_config
from src.calibration.models import AnalyticsSourceConfig, RawAnalyticsEvent

logger = logging.getLogger(__name__)

_EXPORT_URL = "https://data.mixpanel.com/api/2.0/export/"


class MixpanelConnector(AnalyticsConnector):

    async def fetch_events(
        self,
        config: AnalyticsSourceConfig,
        start_date: datetime,
        end_date: datetime,
    ) -> List[RawAnalyticsEvent]:
        api_secret = os.environ.get(config.credentials.get("api_secret_env", "MIXPANEL_API_SECRET"), "")
        if not api_secret:
            logger.warning("Mixpanel API secret not set — skipping")
            return []

        params: dict = {
            "from_date": start_date.strftime("%Y-%m-%d"),
            "to_date": end_date.strftime("%Y-%m-%d"),
        }
        if config.filters.get("event_names"):
            params["event"] = json.dumps(config.filters["event_names"].split(","))
        if config.filters.get("where"):
            params["where"] = config.filters["where"]

        events: List[RawAnalyticsEvent] = []
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.get(
                    _EXPORT_URL,
                    params=params,
                    auth=(api_secret, ""),
                )
                response.raise_for_status()
                for line in response.text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        events.append(self._parse(obj))
                    except Exception:
                        continue
        except Exception as e:
            logger.error("Mixpanel fetch failed: %s", e)

        logger.info("Mixpanel: fetched %d events", len(events))
        return events

    def _parse(self, obj: dict) -> RawAnalyticsEvent:
        props = obj.get("properties", {})
        ts = props.get("time", 0)
        timestamp = datetime.utcfromtimestamp(float(ts)) if ts else datetime.utcnow()
        return RawAnalyticsEvent(
            event_name=obj.get("event", "unknown"),
            user_id=str(props.get("distinct_id", props.get("$distinct_id", "unknown"))),
            timestamp=timestamp,
            properties={k: v for k, v in props.items() if not k.startswith("$")},
            session_id=str(props.get("$session_id", "")),
            source="mixpanel",
        )
