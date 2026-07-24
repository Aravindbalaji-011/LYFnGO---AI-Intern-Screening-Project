"""Structured logging setup.

Emits one JSON object per line so logs stay greppable locally and ingestible by
any log aggregator in production, without pulling in a logging dependency.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import MutableMapping
from datetime import datetime, timezone
from typing import Any

# Attribute names the stdlib already owns on a LogRecord. Passing any of these
# through `extra=` makes `Logger.makeRecord` raise KeyError, which would turn a
# logging statement into a 500. The adapter below renames them instead.
_RESERVED: frozenset[str] = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__
) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Anything passed via `logger.info("...", extra={...})` rides along.
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


class SafeExtraAdapter(logging.LoggerAdapter):
    """Logger that cannot be crashed by a colliding `extra` key.

    Renames reserved keys to `ctx_<key>` rather than raising, so adding a field
    named `filename` or `module` to a log call stays a cosmetic issue instead of
    a runtime error on a live request path.
    """

    def process(
        self, msg: Any, kwargs: MutableMapping[str, Any]
    ) -> tuple[Any, MutableMapping[str, Any]]:
        extra = kwargs.get("extra")
        if extra:
            kwargs["extra"] = {
                (f"ctx_{key}" if key in _RESERVED else key): value
                for key, value in extra.items()
            }
        return msg, kwargs


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON formatter on the root logger. Idempotent."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    # These libraries are chatty at INFO and drown out our own records.
    for noisy in ("urllib3", "httpx", "httpcore", "pdfminer", "PIL", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> SafeExtraAdapter:
    """Return a structured logger for `name`."""
    return SafeExtraAdapter(logging.getLogger(name), {})
