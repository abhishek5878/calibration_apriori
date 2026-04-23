"""
MoEngage analytics connector.

Uses the MoEngage Analytics Export API to pull funnel/event data.
https://developers.moengage.com/hc/en-us/articles/4402936609684

For MoEngage, we support two modes:
  1. Funnel API  — directly returns per-step conversion rates (fast, less flexible)
  2. Events API  — raw event export (slower, full fidelity)

Required credential keys in AnalyticsSourceConfig.credentials:
  app_id         — MoEngage Data API app ID
  api_key_env    — Name of the env var holding the Data API key
  data_center    — "DC_1" | "DC_2" | "DC_3" | "DC_4" (default: "DC_2" = US)

Optional filter keys in AnalyticsSourceConfig.filters:
  mode           — "funnel" | "events" (default: "events")
  event_names    — comma-separated list to restrict events
"""

from __future__ import annotations

import base64
import json
import logging
import os
from datetime import datetime
from typing import List

import httpx

from src.calibration.analytics.base import AnalyticsConnector
from src.calibration.models import AnalyticsSourceConfig, RawAnalyticsEvent

logger = logging.getLogger(__name__)

_DATA_CENTER_URLS = {
    "DC_1": "https://api-01.moengage.com",
    "DC_2": "https://api-02.moengage.com",
    "DC_3": "https://api-03.moengage.com",
    "DC_4": "https://api-04.moengage.com",
}


class MoEngageConnector(AnalyticsConnector):

    async def fetch_events(
        self,
        config: AnalyticsSourceConfig,
        start_date: datetime,
        end_date: datetime,
    ) -> List[RawAnalyticsEvent]:
        app_id = config.credentials.get("app_id", "")
        api_key = os.environ.get(config.credentials.get("api_key_env", "MOENGAGE_API_KEY"), "")
        if not app_id or not api_key:
            logger.warning("MoEngage credentials not set — skipping")
            return []

        dc = config.credentials.get("data_center", "DC_2")
        base_url = _DATA_CENTER_URLS.get(dc, _DATA_CENTER_URLS["DC_2"])
        mode = config.filters.get("mode", "events")

        if mode == "funnel":
            return await self._fetch_funnel(config, base_url, app_id, api_key, start_date, end_date)
        return await self._fetch_raw_events(config, base_url, app_id, api_key, start_date, end_date)

    async def _auth_header(self, app_id: str, api_key: str) -> str:
        token = base64.b64encode(f"{app_id}:{api_key}".encode()).decode()
        return f"Basic {token}"

    async def _fetch_raw_events(
        self,
        config: AnalyticsSourceConfig,
        base_url: str,
        app_id: str,
        api_key: str,
        start_date: datetime,
        end_date: datetime,
    ) -> List[RawAnalyticsEvent]:
        url = f"{base_url}/v1/customer/{app_id}/events/export"
        params = {
            "from_date": start_date.strftime("%Y-%m-%d"),
            "to_date": end_date.strftime("%Y-%m-%d"),
        }
        if config.filters.get("event_names"):
            params["event_name"] = config.filters["event_names"]

        events: List[RawAnalyticsEvent] = []
        try:
            auth = await self._auth_header(app_id, api_key)
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.get(url, params=params, headers={"Authorization": auth})
                response.raise_for_status()
                for line in response.text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        events.append(self._parse_event(obj))
                    except Exception:
                        continue
        except Exception as e:
            logger.error("MoEngage events fetch failed: %s", e)

        logger.info("MoEngage: fetched %d raw events", len(events))
        return events

    async def _fetch_funnel(
        self,
        config: AnalyticsSourceConfig,
        base_url: str,
        app_id: str,
        api_key: str,
        start_date: datetime,
        end_date: datetime,
    ) -> List[RawAnalyticsEvent]:
        """
        Fetch funnel report and synthesise pseudo-events representing per-step
        conversion/drop-off. Useful when raw events aren't available.
        """
        url = f"{base_url}/v1/customer/{app_id}/analytics/funnel"
        event_names = [n.strip() for n in config.filters.get("event_names", "").split(",") if n.strip()]
        if not event_names:
            logger.warning("MoEngage funnel mode requires event_names filter")
            return []

        payload = {
            "from_date": start_date.strftime("%Y-%m-%d"),
            "to_date": end_date.strftime("%Y-%m-%d"),
            "funnel_steps": [{"event_name": n} for n in event_names],
        }

        events: List[RawAnalyticsEvent] = []
        try:
            auth = await self._auth_header(app_id, api_key)
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    url,
                    json=payload,
                    headers={"Authorization": auth, "Content-Type": "application/json"},
                )
                response.raise_for_status()
                data = response.json()
                steps = data.get("data", {}).get("steps", [])

                for step in steps:
                    event_name = step.get("event_name", "unknown")
                    count = step.get("unique_users", 0)
                    # Synthesise one aggregated event row per step per "user slot"
                    # We create synthetic user_ids so the event mapper can count sessions
                    for i in range(count):
                        events.append(RawAnalyticsEvent(
                            event_name=event_name,
                            user_id=f"moengage_funnel_user_{i}",
                            timestamp=start_date,
                            properties={"funnel_step": step.get("step_number", 0)},
                            source="moengage",
                        ))
        except Exception as e:
            logger.error("MoEngage funnel fetch failed: %s", e)

        logger.info("MoEngage funnel: synthesised %d events from funnel steps", len(events))
        return events

    def _parse_event(self, obj: dict) -> RawAnalyticsEvent:
        ts_raw = obj.get("created_at", obj.get("timestamp", ""))
        try:
            timestamp = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
        except Exception:
            timestamp = datetime.utcnow()

        return RawAnalyticsEvent(
            event_name=obj.get("event_name", obj.get("type", "unknown")),
            user_id=str(obj.get("customer_id", obj.get("user_id", "unknown"))),
            timestamp=timestamp,
            properties=obj.get("attributes", obj.get("properties", {})),
            session_id=str(obj.get("session_id", "")),
            source="moengage",
        )
