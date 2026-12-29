"""Tests for persistent pipeline state."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from glimmer_turbo_xt import state as state_module
from glimmer_turbo_xt.exceptions import StateError
from glimmer_turbo_xt.state import State, StateStore, utc_now_iso


def test_utc_now_iso_is_timezone_aware_utc() -> None:
    parsed = datetime.fromisoformat(utc_now_iso())
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == UTC.utcoffset(parsed)


def test_state_to_dict_contains_all_sections() -> None:
    state = State(
        source={"kind": "remote"},
        patches={"stock": True},
        tools={"arch": "89"},
        build={"binary": "llama-server"},
        prebuilt={"binary": "llama-server"},
        models={"mode": "named"},
        updated_at="2026-01-01T00:00:00+00:00",
    )

    assert state.to_dict() == {
        "schema_version": 1,
        "updated_at": "2026-01-01T00:00:00+00:00",
        "tools": {"arch": "89"},
        "source": {"kind": "remote"},
        "patches": {"stock": True},
        "build": {"binary": "llama-server"},
        "prebuilt": {"binary": "llama-server"},
        "models": {"mode": "named"},
    }


def test_state_from_dict_round_trip_and_defaults() -> None:
    assert State.from_dict({}) == State()

    payload = {
        "schema_version": 1,
        "updated_at": "2026-01-01T00:00:00+00:00",
        "tools": {"a": 1},
        "source": {"b": 2},
        "patches": {"c": 3},
        "build": {"d": 4},
        "prebuilt": {"e": 5},
        "models": {"f": 6},
    }
    state = State.from_dict(payload)
    assert state.to_dict() == payload


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"schema_version": "1"}, "non-integer schema_version"),
        ({"schema_version": True}, "non-integer schema_version"),
        ({"schema_version": 2}, "unsupported state.json schema_version 2"),
        ({"source": []}, "section 'source' must be an object"),
        ({"models": "bad"}, "section 'models' must be an object"),
        ({"updated_at": 123}, "field 'updated_at' must be a string"),
    ],
)
def test_state_from_dict_rejects_invalid_documents(
    payload: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(StateError, match=match):
        State.from_dict(payload)


def test_store_load_returns_empty_state_when_missing(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "missing" / "state.json")

    assert store.load() == State()


def test_store_save_and_load_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "state.json"
    store = StateStore(path)
    state = State(source={"kind": "remote"}, tools={"arch": "89"})

    store.save(state)

    raw = path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    decoded = json.loads(raw)
    assert decoded["source"] == {"kind": "remote"}
    assert decoded["tools"] == {"arch": "89"}
    assert decoded["schema_version"] == 1
    assert isinstance(decoded["updated_at"], str)
    assert state.updated_at == decoded["updated_at"]

    loaded = store.load()
    assert loaded.to_dict() == decoded
    assert not list(path.parent.glob(".state.json.*.tmp"))


def test_store_load_reports_read_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "state.json"
    path.write_text("{}", encoding="utf-8")

    def fail_read(self: Path, *, encoding: str | None = None) -> str:
        raise OSError("permission denied")

    monkeypatch.setattr(Path, "read_text", fail_read)

    with pytest.raises(StateError, match="could not read state file"):
        StateStore(path).load()


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("{not json", "is not valid JSON"),
        ("[]", "must contain a JSON object"),
    ],
)
def test_store_load_rejects_malformed_files(
    tmp_path: Path,
    content: str,
    match: str,
) -> None:
    path = tmp_path / "state.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(StateError, match=match):
        StateStore(path).load()


def test_store_save_prepares_parent_errors(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    store = StateStore(blocker / "state.json")

    with pytest.raises(StateError, match="could not prepare state file"):
        store.save(State())


def test_store_save_cleans_temp_file_on_write_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "state.json"
    created_fds: list[int] = []
    closed_fds: list[int] = []
    original_mkstemp = state_module.tempfile.mkstemp
    original_close = state_module.os.close

    def fake_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
        descriptor, name = original_mkstemp(*args, **kwargs)
        created_fds.append(descriptor)
        return descriptor, str(name)

    def recording_close(descriptor: int) -> None:
        closed_fds.append(descriptor)
        original_close(descriptor)

    def fail_fdopen(descriptor: int, *args: Any, **kwargs: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(state_module.tempfile, "mkstemp", fake_mkstemp)
    monkeypatch.setattr(state_module.os, "close", recording_close)
    monkeypatch.setattr(state_module.os, "fdopen", fail_fdopen)

    with pytest.raises(StateError, match="could not write state file"):
        StateStore(path).save(State())

    assert created_fds
    assert closed_fds == created_fds
    assert not path.exists()
    assert not list(tmp_path.glob(".state.json.*.tmp"))


def test_store_save_cleans_temp_file_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "state.json"

    def fail_replace(self: Path, target: Path) -> Path:
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(StateError, match="could not write state file"):
        StateStore(path).save(State())

    assert not list(tmp_path.glob(".state.json.*.tmp"))
