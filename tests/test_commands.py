"""Tests for subprocess command helpers."""

from __future__ import annotations

import signal
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest

from glimmer_turbo_xt import commands
from glimmer_turbo_xt.commands import (
    CommandOutput,
    format_command_for_log,
    run_capture,
    run_interactive,
    run_streaming,
)
from glimmer_turbo_xt.exceptions import CommandError


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["git", "status"], "git status"),
        (["tool", "--api-key", "s3cret"], "tool --api-key ***"),
        (["tool", "--api-key=s3cret"], "tool --api-key=***"),
        (["tool", "--hf-token", "abc"], "tool --hf-token ***"),
        (["tool", "--password=hunter2", "--verbose"], "tool --password=*** --verbose"),
        (["tool", "--token", "abc"], "tool --token ***"),
        (["tool", "--access_token=abc"], "tool --access_token=***"),
        (["tool", "--user-token", "abc"], "tool --user-token ***"),
        (["tool", "--credential-file", "abc"], "tool --credential-file ***"),
        (["tool", "--token"], "tool --token"),
        (["tool", "--tokenize", "input"], "tool --tokenize input"),
        (["tool", "-api-key", "kept"], "tool -api-key kept"),
        (["tool", "--", "value"], "tool -- value"),
        (["tool", "--=value"], "tool --=value"),
    ],
)
def test_format_command_for_log_redacts_secret_options(
    args: list[str],
    expected: str,
) -> None:
    assert format_command_for_log(args) == expected


def test_run_capture_returns_output_and_passes_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(
        command: list[str],
        *,
        cwd: Path | None,
        env: dict[str, str] | None,
        capture_output: bool,
        text: bool,
        encoding: str,
        errors: str,
        check: bool,
        timeout: float | None,
    ) -> subprocess.CompletedProcess[bytes]:
        captured.update(
            command=command,
            cwd=cwd,
            env=env,
            capture_output=capture_output,
            text=text,
            encoding=encoding,
            errors=errors,
            check=check,
            timeout=timeout,
        )
        return subprocess.CompletedProcess(
            command,
            3,
            stdout=b"stdout-bytes",
            stderr=None,
        )

    monkeypatch.setattr(commands.subprocess, "run", fake_run)

    output = run_capture(
        ["tool", "arg"],
        cwd=tmp_path,
        env={"KEY": "value"},
        timeout=5.0,
    )

    assert output == CommandOutput(
        args=("tool", "arg"),
        returncode=3,
        stdout="stdout-bytes",
        stderr="",
    )
    assert captured["command"] == ["tool", "arg"]
    assert captured["cwd"] == tmp_path
    assert captured["env"] == {"KEY": "value"}
    assert captured["capture_output"] is True
    assert captured["text"] is True
    assert captured["encoding"] == "utf-8"
    assert captured["errors"] == "replace"
    assert captured["check"] is False
    assert captured["timeout"] == 5.0


def test_run_capture_preserves_text_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        commands.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0],
            0,
            stdout="ok",
            stderr="warning",
        ),
    )

    output = run_capture(["tool"])

    assert output == CommandOutput(args=("tool",), returncode=0, stdout="ok", stderr="warning")


def test_run_capture_rejects_empty_command() -> None:
    with pytest.raises(CommandError, match="cannot run an empty command"):
        run_capture([])


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (FileNotFoundError("missing"), "command not found: tool"),
        (subprocess.TimeoutExpired("tool", 2.0), "timed out after 2.0 seconds"),
        (OSError("denied"), "could not start command tool"),
    ],
)
def test_run_capture_wraps_start_failures(
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
    match: str,
) -> None:
    def fail_run(*args: object, **kwargs: object) -> object:
        raise error

    monkeypatch.setattr(commands.subprocess, "run", fail_run)

    with pytest.raises(CommandError, match=match):
        run_capture(["tool"], timeout=2.0)


class _FakeStreamingProcess:
    def __init__(
        self,
        *,
        lines: Iterable[str] | BaseException | None = ("one\n", "two\r\n", "three\n"),
        wait_result: int | list[int | BaseException] = 0,
        poll_result: int | None = None,
    ) -> None:
        self.stdout: _FakeStdout | None = _FakeStdout(lines) if lines is not None else None
        self._wait_results = list(wait_result) if isinstance(wait_result, list) else [wait_result]
        self.poll_result = poll_result
        self.wait_timeouts: list[float | None] = []
        self.terminated = False
        self.killed = False

    def wait(self, timeout: float | None = None) -> int:
        self.wait_timeouts.append(timeout)
        result = self._wait_results.pop(0) if len(self._wait_results) > 1 else self._wait_results[0]
        if isinstance(result, BaseException):
            raise result
        return result

    def poll(self) -> int | None:
        return self.poll_result

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


class _FakeStdout:
    def __init__(self, lines: Iterable[str] | BaseException) -> None:
        self._source = lines

    def __iter__(self) -> Iterator[str]:
        if isinstance(self._source, BaseException):
            raise self._source
        yield from self._source


def _patch_popen(
    monkeypatch: pytest.MonkeyPatch,
    process: _FakeStreamingProcess,
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_popen(command: list[str], **kwargs: Any) -> _FakeStreamingProcess:
        seen["command"] = command
        seen["kwargs"] = kwargs
        return process

    monkeypatch.setattr(commands.subprocess, "Popen", fake_popen)
    return seen


def test_run_streaming_streams_lines_and_keeps_tail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    process = _FakeStreamingProcess(wait_result=4)
    seen = _patch_popen(monkeypatch, process)
    lines: list[str] = []

    result = run_streaming(
        ["tool", "arg"],
        cwd=tmp_path,
        env={"A": "B"},
        on_line=lines.append,
        tail_size=2,
    )

    assert result.returncode == 4
    assert result.tail == ("two", "three")
    assert lines == ["one", "two", "three"]
    assert seen["command"] == ["tool", "arg"]
    assert seen["kwargs"]["cwd"] == tmp_path
    assert seen["kwargs"]["env"] == {"A": "B"}
    assert seen["kwargs"]["stdin"] == subprocess.DEVNULL
    assert seen["kwargs"]["stdout"] == subprocess.PIPE
    assert seen["kwargs"]["stderr"] == subprocess.STDOUT


def test_run_streaming_without_callback_or_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeStreamingProcess(lines=None, wait_result=0)
    _patch_popen(monkeypatch, process)

    result = run_streaming(["tool"])

    assert result.returncode == 0
    assert result.tail == ()


def test_run_streaming_rejects_empty_command() -> None:
    with pytest.raises(CommandError, match="cannot run an empty command"):
        run_streaming([])


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (FileNotFoundError("missing"), "command not found: tool"),
        (OSError("denied"), "could not start command tool"),
    ],
)
def test_run_streaming_wraps_start_failures(
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
    match: str,
) -> None:
    def fail_popen(*args: object, **kwargs: object) -> object:
        raise error

    monkeypatch.setattr(commands.subprocess, "Popen", fail_popen)

    with pytest.raises(CommandError, match=match):
        run_streaming(["tool"])


def test_run_streaming_keyboard_interrupt_terminates_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeStreamingProcess(
        lines=KeyboardInterrupt(),
        wait_result=[0],
        poll_result=None,
    )
    _patch_popen(monkeypatch, process)

    with pytest.raises(KeyboardInterrupt):
        run_streaming(["tool"])

    assert process.terminated is True
    assert process.killed is False
    assert process.wait_timeouts == [5.0]


def test_run_streaming_keyboard_interrupt_kills_unresponsive_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeStreamingProcess(
        lines=KeyboardInterrupt(),
        wait_result=[
            subprocess.TimeoutExpired("tool", 5.0),
            0,
        ],
        poll_result=None,
    )
    _patch_popen(monkeypatch, process)

    with pytest.raises(KeyboardInterrupt):
        run_streaming(["tool"])

    assert process.terminated is True
    assert process.killed is True
    assert process.wait_timeouts == [5.0, None]


def test_run_streaming_keyboard_interrupt_when_child_already_exited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeStreamingProcess(
        lines=KeyboardInterrupt(),
        wait_result=0,
        poll_result=0,
    )
    _patch_popen(monkeypatch, process)

    with pytest.raises(KeyboardInterrupt):
        run_streaming(["tool"])

    assert process.terminated is False
    assert process.killed is False
    assert process.wait_timeouts == []


class _FakeInteractiveProcess:
    def __init__(
        self,
        *,
        wait_results: list[int | BaseException] | int = 0,
        poll_results: list[int | None] | int | None = None,
        send_signal_error: BaseException | None = None,
    ) -> None:
        self._wait_results = (
            list(wait_results) if isinstance(wait_results, list) else [wait_results]
        )
        self._poll_results = (
            list(poll_results) if isinstance(poll_results, list) else [poll_results]
        )
        self.send_signal_error = send_signal_error
        self.signals: list[int] = []
        self.wait_timeouts: list[float | None] = []
        self.terminated = False
        self.killed = False

    def wait(self, timeout: float | None = None) -> int:
        self.wait_timeouts.append(timeout)
        result = self._wait_results.pop(0) if len(self._wait_results) > 1 else self._wait_results[0]
        if isinstance(result, BaseException):
            raise result
        return result

    def poll(self) -> int | None:
        if len(self._poll_results) > 1:
            return self._poll_results.pop(0)
        return self._poll_results[0]

    def send_signal(self, signum: int) -> None:
        if self.send_signal_error is not None:
            raise self.send_signal_error
        self.signals.append(signum)

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def _patch_interactive_popen(
    monkeypatch: pytest.MonkeyPatch,
    process: _FakeInteractiveProcess,
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_popen(command: list[str], **kwargs: Any) -> _FakeInteractiveProcess:
        seen["command"] = command
        seen["kwargs"] = kwargs
        return process

    monkeypatch.setattr(commands.subprocess, "Popen", fake_popen)
    return seen


def test_run_interactive_returns_code_and_normalizes_signals(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    process = _FakeInteractiveProcess(wait_results=[0])
    seen = _patch_interactive_popen(monkeypatch, process)
    monkeypatch.setattr(commands.os, "name", "nt")

    assert run_interactive(["tool", "arg"], cwd=tmp_path, env={"X": "1"}) == 0
    assert seen["command"] == ["tool", "arg"]
    assert seen["kwargs"]["cwd"] == tmp_path
    assert seen["kwargs"]["env"] == {"X": "1"}

    process = _FakeInteractiveProcess(wait_results=[-15])
    _patch_interactive_popen(monkeypatch, process)
    assert run_interactive(["tool"]) == 143


def test_run_interactive_rejects_empty_and_wraps_start_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(CommandError, match="cannot run an empty command"):
        run_interactive([])

    def fail_popen(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("missing")

    monkeypatch.setattr(commands.subprocess, "Popen", fail_popen)
    with pytest.raises(CommandError, match="command not found: tool"):
        run_interactive(["tool"])

    def fail_oserror(*args: object, **kwargs: object) -> object:
        raise OSError("denied")

    monkeypatch.setattr(commands.subprocess, "Popen", fail_oserror)
    with pytest.raises(CommandError, match="could not start command tool"):
        run_interactive(["tool"])


def test_run_interactive_forwards_posix_signals_and_restores_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeInteractiveProcess(wait_results=[0], poll_results=None)
    _patch_interactive_popen(monkeypatch, process)
    monkeypatch.setattr(commands.os, "name", "posix")
    monkeypatch.setattr(commands.signal, "SIGHUP", 1, raising=False)

    previous = object()
    handler_changes: list[tuple[int, Any]] = []

    def fake_getsignal(signum: int) -> object:
        return previous

    def fake_signal(signum: int, handler: Any) -> None:
        handler_changes.append((signum, handler))

    monkeypatch.setattr(commands.signal, "getsignal", fake_getsignal)
    monkeypatch.setattr(commands.signal, "signal", fake_signal)

    assert run_interactive(["tool"]) == 0

    registered = [item for item in handler_changes if callable(item[1])]
    assert {signum for signum, _ in registered} == {signal.SIGTERM, 1}
    assert handler_changes[-2:] == [(signal.SIGTERM, previous), (1, previous)]

    forward = registered[0][1]
    forward(signal.SIGTERM, None)
    assert process.signals == [signal.SIGTERM]

    process._poll_results = [0]
    forward(signal.SIGTERM, None)
    assert process.signals == [signal.SIGTERM]


def test_run_interactive_signal_forward_failure_is_logged(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    process = _FakeInteractiveProcess(
        wait_results=[0],
        poll_results=None,
        send_signal_error=OSError("gone"),
    )
    _patch_interactive_popen(monkeypatch, process)
    monkeypatch.setattr(commands.os, "name", "posix")
    monkeypatch.setattr(commands.signal, "SIGHUP", None, raising=False)
    registered: list[Any] = []

    def fake_signal(signum: int, handler: Any) -> None:
        if callable(handler):
            registered.append(handler)

    monkeypatch.setattr(commands.signal, "getsignal", lambda signum: None)
    monkeypatch.setattr(commands.signal, "signal", fake_signal)

    with caplog.at_level("DEBUG", logger="glimmer_turbo_xt.commands"):
        assert run_interactive(["tool"]) == 0
        registered[0](signal.SIGTERM, None)

    assert "could not forward signal" in caplog.text


@pytest.mark.parametrize("send_error", [OSError("gone"), ValueError("closed")])
def test_run_interactive_keyboard_interrupt_forwards_sigint(
    monkeypatch: pytest.MonkeyPatch,
    send_error: BaseException | None,
) -> None:
    process = _FakeInteractiveProcess(
        wait_results=[KeyboardInterrupt(), 5],
        poll_results=None,
        send_signal_error=send_error,
    )
    _patch_interactive_popen(monkeypatch, process)
    monkeypatch.setattr(commands.os, "name", "posix")

    assert run_interactive(["tool"]) == 5
    if send_error is None:
        assert process.signals == [signal.SIGINT]
        assert process.terminated is False
    else:
        assert process.signals == []
        assert process.terminated is True
    assert process.wait_timeouts[-1] == 10.0


def test_run_interactive_keyboard_interrupt_on_windows_waits_without_terminate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeInteractiveProcess(
        wait_results=[KeyboardInterrupt(), 0],
        poll_results=None,
        send_signal_error=OSError("gone"),
    )
    _patch_interactive_popen(monkeypatch, process)
    monkeypatch.setattr(commands.os, "name", "nt")

    assert run_interactive(["tool"]) == 0
    assert process.terminated is False


def test_run_interactive_keyboard_interrupt_escalates_to_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeInteractiveProcess(
        wait_results=[
            KeyboardInterrupt(),
            subprocess.TimeoutExpired("tool", 10.0),
            subprocess.TimeoutExpired("tool", 5.0),
            -9,
        ],
        poll_results=None,
    )
    _patch_interactive_popen(monkeypatch, process)
    monkeypatch.setattr(commands.os, "name", "posix")

    assert run_interactive(["tool"]) == 137
    assert process.terminated is True
    assert process.killed is True
    assert process.wait_timeouts == [None, 10.0, 5.0, None]


def test_run_interactive_keyboard_interrupt_when_child_exited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeInteractiveProcess(
        wait_results=[KeyboardInterrupt(), 0],
        poll_results=0,
    )
    _patch_interactive_popen(monkeypatch, process)
    monkeypatch.setattr(commands.os, "name", "nt")

    assert run_interactive(["tool"]) == 0
    assert process.signals == []
    assert process.wait_timeouts == [None, 10.0]
