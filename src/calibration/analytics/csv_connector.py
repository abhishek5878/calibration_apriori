"""
CSV / flat-file analytics connector.

Handles:
  - Standard analytics CSV exports (Amplitude, GA4, Hotjar, FullStory, etc.)
  - Custom CSV exports with configurable column mapping

Required credential keys in AnalyticsSourceConfig.credentials:
  file_path       — absolute or relative path to the CSV file

Optional filter keys in AnalyticsSourceConfig.filters:
  column_map      — dict mapping CSV column names to our canonical fields:
    {
      "event_name":  "<csv column>",      default: "event"
      "user_id":     "<csv column>",      default: "distinct_id"
      "timestamp":   "<csv column>",      default: "time"
      "session_id":  "<csv column>",      default: "session_id"
      "time_spent":  "<csv column>"       optional: maps to properties.time_spent_seconds
    }
  timestamp_format — strptime format string, e.g. "%Y-%m-%dT%H:%M:%S"
                     default: auto-detect (ISO or Unix epoch)
  event_names     — comma-separated allowlist of event names to include
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.calibration.analytics.base import AnalyticsConnector
from src.calibration.models import AnalyticsSourceConfig, RawAnalyticsEvent
from src.utils.config import BASE_DIR

logger = logging.getLogger(__name__)

_DEFAULT_COLUMN_MAP = {
    "event_name": "event",
    "user_id": "distinct_id",
    "timestamp": "time",
    "session_id": "session_id",
}


class CSVConnector(AnalyticsConnector):

    async def fetch_events(
        self,
        config: AnalyticsSourceConfig,
        start_date: datetime,
        end_date: datetime,
    ) -> List[RawAnalyticsEvent]:
        file_path_str = config.credentials.get("file_path", "")
        if not file_path_str:
            logger.warning("CSV connector: no file_path in credentials — skipping")
            return []

        file_path = Path(file_path_str)
        if not file_path.is_absolute():
            file_path = BASE_DIR / file_path
        if not file_path.exists():
            logger.error("CSV file not found: %s", file_path)
            return []

        col_map = {**_DEFAULT_COLUMN_MAP, **(config.filters.get("column_map") or {})}
        ts_format: Optional[str] = config.filters.get("timestamp_format")
        event_allowlist = set(
            n.strip() for n in config.filters.get("event_names", "").split(",") if n.strip()
        )

        events: List[RawAnalyticsEvent] = []
        try:
            with file_path.open(newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    event = self._parse_row(row, col_map, ts_format)
                    if event is None:
                        continue
                    if event_allowlist and event.event_name not in event_allowlist:
                        continue
                    # Date range filter
                    if not (start_date <= event.timestamp.replace(tzinfo=None) <= end_date):
                        continue
                    events.append(event)
        except Exception as e:
            logger.error("CSV read failed (%s): %s", file_path, e)

        logger.info("CSV: loaded %d events from %s", len(events), file_path.name)
        return events

    def _parse_row(self, row: dict, col_map: dict, ts_format: Optional[str]) -> Optional[RawAnalyticsEvent]:
        try:
            event_name = row.get(col_map["event_name"], "").strip()
            user_id = str(row.get(col_map["user_id"], "unknown")).strip()
            ts_raw = row.get(col_map["timestamp"], "").strip()
            session_id = str(row.get(col_map.get("session_id", "session_id"), "")).strip()

            if not event_name or not user_id:
                return None

            timestamp = self._parse_timestamp(ts_raw, ts_format)
            if timestamp is None:
                return None

            # Collect remaining columns as properties
            known_cols = set(col_map.values())
            props = {k: v for k, v in row.items() if k not in known_cols and v}

            # Map time_spent column if configured
            time_spent_col = col_map.get("time_spent")
            if time_spent_col and row.get(time_spent_col):
                try:
                    props["time_spent_seconds"] = float(row[time_spent_col])
                except ValueError:
                    pass

            return RawAnalyticsEvent(
                event_name=event_name,
                user_id=user_id,
                timestamp=timestamp,
                properties=props,
                session_id=session_id or None,
                source="csv",
            )
        except Exception as e:
            logger.debug("CSV row parse error: %s — row: %s", e, row)
            return None

    def _parse_timestamp(self, raw: str, fmt: Optional[str]) -> Optional[datetime]:
        if not raw:
            return None
        # Try Unix epoch (integer or float)
        try:
            return datetime.utcfromtimestamp(float(raw))
        except (ValueError, OSError):
            pass
        # Try custom format
        if fmt:
            try:
                return datetime.strptime(raw, fmt)
            except ValueError:
                pass
        # Try ISO 8601
        for candidate in [raw, raw.replace("Z", "+00:00")]:
            try:
                return datetime.fromisoformat(candidate).replace(tzinfo=None)
            except ValueError:
                continue
        logger.debug("Could not parse timestamp: %r", raw)
        return None
