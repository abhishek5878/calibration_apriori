"""
Amplitude analytics connector.

Uses the Amplitude Export API v2 (https://www.docs.developers.amplitude.com/analytics/apis/export-api/)
which returns a zipped CSV stream.  We use the newer REST endpoint that supports
JSON output via the /api/2/export endpoint with Accept: application/json.

Blok explicitly lists Amplitude as a supported integration — this connector
brings us to parity with their published integrations list.

Required credential keys in AnalyticsSourceConfig.credentials:
  api_key_env     — Name of env var holding the Amplitude API key
                    e.g. "AMPLITUDE_API_KEY"
  secret_key_env  — Name of env var holding the Amplitude secret key
                    e.g. "AMPLITUDE_SECRET_KEY"

Optional filter keys in AnalyticsSourceConfig.filters:
  event_names     — comma-separated list of event types to include
  user_properties — JSON string of user property filters (passed as filterByValueProperty)
"""

from __future__ import annotations

import io
import json
import logging
import os
import zipfile
from datetime import datetime
from typing import List

import httpx

from src.calibration.analytics.base import AnalyticsConnector
from src.calibration.models import AnalyticsSourceConfig, RawAnalyticsEvent

logger = logging.getLogger(__name__)

# Amplitude Export API endpoint
_EXPORT_URL = "https://amplitude.com/api/2/export"


class AmplitudeConnector(AnalyticsConnector):
    """
    Fetches events from the Amplitude Export API.

    The export API returns a ZIP file containing gzipped JSON lines (one event
    per line).  We decompress in-memory, parse each line, and return normalised
    RawAnalyticsEvent objects.

    Amplitude uses HTTP Basic auth: API key as username, secret key as password.
    """

    async def fetch_events(
        self,
        config: AnalyticsSourceConfig,
        start_date: datetime,
        end_date: datetime,
    ) -> List[RawAnalyticsEvent]:
        api_key = os.environ.get(config.credentials.get("api_key_env", "AMPLITUDE_API_KEY"), "")
        secret_key = os.environ.get(config.credentials.get("secret_key_env", "AMPLITUDE_SECRET_KEY"), "")

        if not api_key or not secret_key:
            logger.warning("Amplitude credentials not set — skipping (set %s and %s)",
                           config.credentials.get("api_key_env", "AMPLITUDE_API_KEY"),
                           config.credentials.get("secret_key_env", "AMPLITUDE_SECRET_KEY"))
            return []

        # Amplitude Export API requires start/end in YYYYMMDDThh format (UTC)
        params = {
            "start": start_date.strftime("%Y%m%dT%H"),
            "end": end_date.strftime("%Y%m%dT%H"),
        }

        events: List[RawAnalyticsEvent] = []
        allowed_events = set()
        if config.filters.get("event_names"):
            allowed_events = {
                e.strip() for e in config.filters["event_names"].split(",") if e.strip()
            }

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.get(
                    _EXPORT_URL,
                    params=params,
                    auth=(api_key, secret_key),
                )
                response.raise_for_status()

                # Response is a ZIP file; each entry inside is a gzipped NDJSON file
                with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
                    for name in zf.namelist():
                        raw = zf.read(name)
                        # Each file inside the zip may itself be gzip-compressed
                        try:
                            import gzip
                            lines = gzip.decompress(raw).decode("utf-8").splitlines()
                        except Exception:
                            lines = raw.decode("utf-8", errors="replace").splitlines()

                        for line in lines:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                obj = json.loads(line)
                                ev = self._parse(obj)
                                if allowed_events and ev.event_name not in allowed_events:
                                    continue
                                events.append(ev)
                            except Exception:
                                continue

        except Exception as e:
            logger.error("Amplitude fetch failed: %s", e)

        logger.info("Amplitude: fetched %d events", len(events))
        return events

    def _parse(self, obj: dict) -> RawAnalyticsEvent:
        """
        Normalise a raw Amplitude event object to RawAnalyticsEvent.

        Amplitude event fields:
          event_type        — name of the event (maps to event_name)
          amplitude_id      — numeric user ID
          user_id           — customer-assigned user ID (preferred)
          device_id         — device-level identifier (fallback)
          session_id        — session identifier (Unix ms)
          event_time        — "YYYY-MM-DD HH:MM:SS.mmm" UTC
          event_properties  — dict of product-defined properties
          user_properties   — dict of user traits
          time              — Unix timestamp ms (alternative to event_time)
        """
        # Timestamp
        ts_str = obj.get("event_time", "")
        try:
            timestamp = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f")
        except ValueError:
            try:
                timestamp = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                ts_ms = obj.get("time", 0)
                timestamp = datetime.utcfromtimestamp(ts_ms / 1000.0) if ts_ms else datetime.utcnow()

        # User ID — prefer customer-assigned, fall back to amplitude_id then device_id
        user_id = (
            str(obj.get("user_id") or obj.get("amplitude_id") or obj.get("device_id", "unknown"))
        )

        # Session ID — Amplitude stores as numeric Unix ms; convert to string
        session_id = str(obj.get("session_id", ""))

        # Merge event_properties and relevant user_properties into a flat dict
        event_props: dict = dict(obj.get("event_properties") or {})
        user_props: dict = obj.get("user_properties") or {}
        # Lift a few useful user-level fields into properties for downstream mapping
        for key in ("plan", "tier", "subscription", "paying"):
            if key in user_props:
                event_props.setdefault(key, user_props[key])

        # Time spent — Amplitude doesn't natively track per-event dwell time,
        # but some products send it as an event property (e.g. "time_on_screen_ms")
        time_spent = event_props.get("time_spent_seconds") or event_props.get("time_on_screen_seconds")
        if time_spent is None:
            raw_ms = event_props.get("time_on_screen_ms") or event_props.get("duration_ms")
            if raw_ms is not None:
                try:
                    event_props["time_spent_seconds"] = float(raw_ms) / 1000.0
                except (TypeError, ValueError):
                    pass

        return RawAnalyticsEvent(
            event_name=str(obj.get("event_type", "unknown")),
            user_id=user_id,
            timestamp=timestamp,
            properties=event_props,
            session_id=session_id,
            source="amplitude",
        )
