"""Logging configuration for the glimmer-turbo-xt helper scripts.

Only CLI entry points (``sync_upstream_patches.main``) should call
:func:`configure_logging`. Other modules must use
``logging.getLogger(__name__)`` and never configure handlers themselves.
"""

import json
import logging
import logging.config
from typing import Any, TextIO, override

__all__ = ["JsonFormatter", "configure_logging"]

_LEVELS = (logging.WARNING, logging.INFO, logging.DEBUG)
_DATEFMT = "%Y-%m-%dT%H:%M:%S%z"


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects."""

    @override
    def format(self, record: logging.LogRecord) -> str:
        """Render *record* as a JSON object.

        Args:
            record: The log record to format.

        Returns:
            A JSON-encoded log line.
        """
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, _DATEFMT),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # At runtime exc_info is a tuple when an exception is attached; the
        # isinstance check also narrows the union type from typeshed.
        if isinstance(record.exc_info, tuple):
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    *,
    verbosity: int = 0,
    json_output: bool = False,
    stream: TextIO | None = None,
) -> None:
    """Configure root logging for an application entry point.

    Replaces any existing root handlers. Output goes to ``stderr`` by default
    so that ``stdout`` stays reserved for program output.

    Args:
        verbosity: Number of ``-v`` flags passed on the command line: ``0``
            selects ``WARNING``, ``1`` selects ``INFO`` and ``2`` or more
            selects ``DEBUG``.
        json_output: Emit one JSON object per line instead of console text.
        stream: Destination for log output; defaults to ``sys.stderr``.
    """
    level = _LEVELS[min(verbosity, len(_LEVELS) - 1)]
    config: dict[str, Any] = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "console": {
                "format": "%(asctime)s %(levelname)-8s %(name)s: %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
            "json": {
                # Scripts run with their directory on sys.path, so this module
                # is imported as top-level ``logging_config``.
                "()": "logging_config.JsonFormatter",
            },
        },
        "handlers": {
            "stderr": {
                "class": "logging.StreamHandler",
                "formatter": "json" if json_output else "console",
                "stream": "ext://sys.stderr" if stream is None else stream,
            },
        },
        "root": {"level": level, "handlers": ["stderr"]},
    }
    logging.config.dictConfig(config)
