"""Tests for CLI logging configuration and JSON log formatting."""

from __future__ import annotations

import io
import json
import logging
import sys
from collections.abc import Iterator

import pytest

from glimmer_turbo_xt.logging_config import JsonFormatter, configure_logging


@pytest.fixture(autouse=True)
def _restore_root_logger() -> Iterator[None]:
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    try:
        yield
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)


@pytest.mark.parametrize(
    ("verbosity", "expected_level"),
    [
        (0, logging.WARNING),
        (1, logging.INFO),
        (2, logging.DEBUG),
        (5, logging.DEBUG),
    ],
)
def test_configure_logging_maps_verbosity(
    verbosity: int,
    expected_level: int,
) -> None:
    stream = io.StringIO()

    configure_logging(verbosity=verbosity, stream=stream)

    root = logging.getLogger()
    assert root.level == expected_level
    assert len(root.handlers) == 1
    handler = root.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert handler.level == expected_level
    assert handler.stream is stream


def test_configure_logging_console_format_and_handler_replacement() -> None:
    stream = io.StringIO()
    configure_logging(verbosity=1, stream=stream)
    configure_logging(verbosity=1, stream=stream)

    root = logging.getLogger()
    assert len(root.handlers) == 1
    logging.getLogger("demo").info("hello world")

    assert stream.getvalue() == "INFO demo: hello world\n"


def test_configure_logging_json_output() -> None:
    stream = io.StringIO()
    configure_logging(verbosity=1, json_output=True, stream=stream)

    try:
        int("not a number")
    except ValueError:
        logging.getLogger("demo").exception("failed")

    lines = stream.getvalue().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["level"] == "ERROR"
    assert payload["logger"] == "demo"
    assert payload["message"] == "failed"
    assert "ValueError" in payload["exception"]
    assert payload["timestamp"].endswith("+00:00")


def test_configure_logging_defaults_to_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)

    configure_logging()

    root = logging.getLogger()
    handler = root.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert handler.stream is stream


def test_json_formatter_without_exception() -> None:
    record = logging.LogRecord(
        name="json.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="hello %s",
        args=("world",),
        exc_info=None,
    )
    record.created = 0.0

    payload = json.loads(JsonFormatter().format(record))

    assert payload == {
        "timestamp": "1970-01-01T00:00:00+00:00",
        "level": "INFO",
        "logger": "json.test",
        "message": "hello world",
    }


def test_json_formatter_uses_preexisting_exc_text() -> None:
    record = logging.LogRecord(
        name="json.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=10,
        msg="failed",
        args=(),
        exc_info=None,
    )
    record.exc_text = "traceback text"

    payload = json.loads(JsonFormatter().format(record))

    assert payload["exception"] == "traceback text"
