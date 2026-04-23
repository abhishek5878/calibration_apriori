"""
Centralized logging configuration for Apriori.

Call setup_logging() once at startup (in app.py lifespan or top-level).
All modules should use: logger = logging.getLogger(__name__)

Environment variables:
  LOG_LEVEL  — DEBUG | INFO | WARNING | ERROR (default: INFO)
  LOG_FORMAT — text | json (default: text)
"""

import json
import logging
import sys
import traceback
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Optional

# ---------------------------------------------------------------------------
# Request ID context variable (propagates through async LangGraph tasks)
# ---------------------------------------------------------------------------

REQUEST_ID_CTX: ContextVar[str] = ContextVar("request_id", default="-")


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

class RequestIDFilter(logging.Filter):
    """Injects request_id from the context variable into every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = REQUEST_ID_CTX.get("-")
        return True


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------

class JSONFormatter(logging.Formatter):
    """One-line JSON log record."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        # Extra fields attached via logger.xxx(msg, extra={...})
        skip = {
            "msg", "args", "levelname", "levelno", "pathname", "filename",
            "module", "exc_info", "exc_text", "stack_info", "lineno",
            "funcName", "created", "msecs", "relativeCreated", "thread",
            "threadName", "processName", "process", "name", "message",
            "request_id", "taskName",
        }
        for k, v in record.__dict__.items():
            if k not in skip:
                payload[k] = v

        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


_LEVEL_COLORS = {
    "DEBUG":    "\033[36m",   # cyan
    "INFO":     "\033[32m",   # green
    "WARNING":  "\033[33m",   # yellow
    "ERROR":    "\033[31m",   # red
    "CRITICAL": "\033[35m",   # magenta
}
_RESET = "\033[0m"


class TextFormatter(logging.Formatter):
    """Human-readable colored log output; falls back to plain if not a TTY."""

    _FMT = "{color}[{level}]{reset} {ts} {logger} | rid={rid} | {msg}"
    _FMT_PLAIN = "[{level}] {ts} {logger} | rid={rid} | {msg}"

    def __init__(self):
        super().__init__()
        self._use_color = sys.stdout.isatty()

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        rid = getattr(record, "request_id", "-")
        msg = record.getMessage()
        if record.exc_info:
            msg += "\n" + self.formatException(record.exc_info)

        if self._use_color:
            color = _LEVEL_COLORS.get(record.levelname, "")
            return self._FMT.format(
                color=color, reset=_RESET,
                level=record.levelname[0],
                ts=ts,
                logger=record.name,
                rid=rid,
                msg=msg,
            )
        return self._FMT_PLAIN.format(
            level=record.levelname[0],
            ts=ts,
            logger=record.name,
            rid=rid,
            msg=msg,
        )


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def setup_logging(log_level: str = "INFO", log_format: str = "text") -> None:
    """
    Configure root logger + uvicorn loggers.

    Call once at application startup before any other imports that log.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    formatter: logging.Formatter
    if log_format.lower() == "json":
        formatter = JSONFormatter()
    else:
        formatter = TextFormatter()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(RequestIDFilter())

    root = logging.getLogger()
    root.setLevel(level)
    # Remove any pre-existing handlers (e.g. added by uvicorn before our setup)
    root.handlers.clear()
    root.addHandler(handler)

    # Silence overly noisy third-party loggers at WARNING unless DEBUG requested
    if level > logging.DEBUG:
        for name in ("httpx", "httpcore", "openai", "urllib3", "hdbscan"):
            logging.getLogger(name).setLevel(logging.WARNING)

    # Uvicorn loggers — let them use our handler/format
    for uv_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(uv_name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True
