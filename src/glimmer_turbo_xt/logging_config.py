"""Application logging configuration for glimmer-turbo-xt.

Standalone helper scripts in ``scripts/`` keep their own logging configuration
so they can run with PEP 723 inline metadata without installing this package.
"""

from __future__ import annotations

import json
import logging
import logging.config
import sys
from datetime import UTC, datetime
from typing import Any, TextIO, override

__all__ = ["JsonFormatter", "configure_logging"]

_CONSOLE_FORMAT = "%(levelname)s %(name)s: %(message)s"


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects."""

    @override
    def format(self, record: logging.LogRecord) -> str:
        """Render *record* as a JSON object.

        Args:
            record: Log record to format.

        Returns:
            A JSON string with timestamp, level, logger, message, and an
            optional exception field.
        """
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if isinstance(record.exc_info, tuple):
            payload["exception"] = self.formatException(record.exc_info)
        elif record.exc_text is not None:
            payload["exception"] = record.exc_text
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    *,
    verbosity: int = 0,
    json_output: bool = False,
    stream: TextIO | None = None,
) -> None:
    """Configure root logging for the CLI.

    Verbosity maps to WARNING (0), INFO (1), and DEBUG (2 or more). Existing
    root handlers are replaced so the function can be called again safely.

    Args:
        verbosity: Number of ``-v`` flags supplied by the user.
        json_output: Emit one JSON object per line instead of console text.
        stream: Destination stream; defaults to ``sys.stderr``.
    """
    if verbosity >= 2:
        level = logging.DEBUG
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.WARNING

    output_stream = stream if stream is not None else sys.stderr
    formatter: dict[str, Any] = (
        {"()": JsonFormatter} if json_output else {"format": _CONSOLE_FORMAT}
    )

    config: dict[str, Any] = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"default": formatter},
        "handlers": {
            "default": {
                "class": "logging.StreamHandler",
                "level": level,
                "formatter": "default",
                "stream": output_stream,
            },
        },
        "root": {"level": level, "handlers": ["default"]},
    }

    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
    logging.config.dictConfig(config)
