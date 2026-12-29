"""Persistent pipeline state with atomic JSON writes."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from glimmer_turbo_xt.exceptions import StateError

__all__ = ["State", "StateStore", "utc_now_iso"]

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    """Return the current time as a timezone-aware UTC ISO-8601 string.

    Returns:
        UTC timestamp string.
    """
    return datetime.now(tz=UTC).isoformat()


@dataclass(slots=True)
class State:
    """Top-level persisted state document.

    Each stage stores a JSON-compatible dictionary under its own section.
    """

    schema_version: int = _SCHEMA_VERSION
    source: dict[str, Any] | None = None
    patches: dict[str, Any] | None = None
    tools: dict[str, Any] | None = None
    build: dict[str, Any] | None = None
    prebuilt: dict[str, Any] | None = None
    models: dict[str, Any] | None = None
    updated_at: str | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this state to a JSON-compatible dictionary.

        Returns:
            Dictionary with all state sections.
        """
        return {
            "schema_version": self.schema_version,
            "updated_at": self.updated_at,
            "tools": self.tools,
            "source": self.source,
            "patches": self.patches,
            "build": self.build,
            "prebuilt": self.prebuilt,
            "models": self.models,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> State:
        """Parse a state dictionary.

        Args:
            data: Decoded JSON object.

        Returns:
            Parsed state.

        Raises:
            StateError: If the schema version or section types are invalid.
        """
        schema_version = data.get("schema_version", _SCHEMA_VERSION)
        if not isinstance(schema_version, int) or isinstance(schema_version, bool):
            raise StateError("state.json has a non-integer schema_version")
        if schema_version != _SCHEMA_VERSION:
            raise StateError(
                f"unsupported state.json schema_version {schema_version}; "
                f"expected {_SCHEMA_VERSION}"
            )

        def section(name: str) -> dict[str, Any] | None:
            value = data.get(name)
            if value is None:
                return None
            if not isinstance(value, dict):
                raise StateError(f"state.json section {name!r} must be an object")
            return value

        updated_at = data.get("updated_at")
        if updated_at is not None and not isinstance(updated_at, str):
            raise StateError("state.json field 'updated_at' must be a string")

        return cls(
            schema_version=schema_version,
            source=section("source"),
            patches=section("patches"),
            tools=section("tools"),
            build=section("build"),
            prebuilt=section("prebuilt"),
            models=section("models"),
            updated_at=updated_at,
        )


class StateStore:
    """Read and atomically write ``state.json``.

    Args:
        path: Path to the state file.
    """

    def __init__(self, path: Path) -> None:
        """Initialize the store.

        Args:
            path: Path to the state file.
        """
        self.path = path

    def load(self) -> State:
        """Load state from disk, returning an empty state when absent.

        Returns:
            Loaded or fresh state.

        Raises:
            StateError: If the file cannot be read or is malformed.
        """
        if not self.path.exists():
            return State()
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            raise StateError(f"could not read state file {self.path}: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise StateError(f"state file {self.path} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise StateError(f"state file {self.path} must contain a JSON object")
        return State.from_dict(data)

    def save(self, state: State) -> None:
        """Atomically persist *state* to disk.

        Args:
            state: State to write.

        Raises:
            StateError: If the file cannot be written.
        """
        state.updated_at = utc_now_iso()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            file_descriptor, temp_name = tempfile.mkstemp(
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                dir=self.path.parent,
            )
        except OSError as exc:
            raise StateError(f"could not prepare state file {self.path}: {exc}") from exc

        temp_path = Path(temp_name)
        try:
            try:
                handle = os.fdopen(file_descriptor, "w", encoding="utf-8")
            except BaseException:
                with contextlib.suppress(OSError):
                    os.close(file_descriptor)
                raise
            with handle:
                json.dump(state.to_dict(), handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            temp_path.replace(self.path)
        except OSError as exc:
            with contextlib.suppress(OSError):
                temp_path.unlink(missing_ok=True)
            raise StateError(f"could not write state file {self.path}: {exc}") from exc
