"""Subprocess command execution helpers.

All commands are executed as argument lists without a shell.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

from glimmer_turbo_xt.exceptions import CommandError

__all__ = [
    "CommandOutput",
    "CommandStreamResult",
    "format_command_for_log",
    "run_capture",
    "run_interactive",
    "run_streaming",
]

logger = logging.getLogger(__name__)

_SECRET_OPTION_MARKERS = (
    "api-key",
    "api_key",
    "apikey",
    "hf-token",
    "hf_token",
    "password",
    "passwd",
    "secret",
    "credential",
)


@dataclass(slots=True)
class CommandOutput:
    """Captured result of a command."""

    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


@dataclass(slots=True)
class CommandStreamResult:
    """Result of a streamed command."""

    returncode: int
    tail: tuple[str, ...]


def _is_secret_option(option: str) -> bool:
    if not option.startswith("--"):
        return False
    name = option[2:].lower()
    if not name:
        return False
    if any(marker in name for marker in _SECRET_OPTION_MARKERS):
        return True
    return name == "token" or name.endswith(("-token", "_token"))


def format_command_for_log(args: Sequence[str]) -> str:
    """Format command arguments for logging with secret values redacted.

    Args:
        args: Command arguments.

    Returns:
        Space-joined command string where values of secret-bearing options such
        as ``--api-key`` and ``--hf-token`` are replaced with ``***``.
    """
    parts: list[str] = []
    index = 0
    while index < len(args):
        arg = str(args[index])
        if arg.startswith("--") and "=" in arg:
            option, _value = arg.split("=", 1)
            if _is_secret_option(option):
                parts.append(f"{option}=***")
                index += 1
                continue
        if _is_secret_option(arg):
            parts.append(arg)
            if index + 1 < len(args):
                parts.append("***")
                index += 2
                continue
            index += 1
            continue
        parts.append(arg)
        index += 1
    return " ".join(parts)


def _format_command(args: Sequence[str]) -> str:
    return format_command_for_log(args)


def _text(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def run_capture(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> CommandOutput:
    """Run a command and capture its output.

    Args:
        args: Command and arguments.
        cwd: Working directory.
        env: Environment variables; defaults to the current environment.
        timeout: Optional timeout in seconds.

    Returns:
        Captured command result; callers inspect ``returncode``.

    Raises:
        CommandError: If the command cannot be started or times out.
    """
    command = [str(arg) for arg in args]
    if not command:
        raise CommandError("cannot run an empty command")
    logger.debug("running: %s", _format_command(command))
    try:
        completed = subprocess.run(  # noqa: S603
            command,
            cwd=cwd,
            env=dict(env) if env is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise CommandError(f"command not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise CommandError(
            f"command timed out after {timeout} seconds: {_format_command(command)}"
        ) from exc
    except OSError as exc:
        raise CommandError(f"could not start command {command[0]}: {exc}") from exc
    return CommandOutput(
        args=tuple(command),
        returncode=completed.returncode,
        stdout=_text(completed.stdout),
        stderr=_text(completed.stderr),
    )


def run_streaming(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    on_line: Callable[[str], None] | None = None,
    tail_size: int = 40,
) -> CommandStreamResult:
    """Run a command, streaming combined output line by line.

    Args:
        args: Command and arguments.
        cwd: Working directory.
        env: Environment variables; defaults to the current environment.
        on_line: Optional callback invoked for each output line.
        tail_size: Number of trailing lines retained in the result.

    Returns:
        Return code and trailing output lines.

    Raises:
        CommandError: If the command cannot be started.
    """
    command = [str(arg) for arg in args]
    if not command:
        raise CommandError("cannot run an empty command")
    logger.debug("running: %s", _format_command(command))
    try:
        process = subprocess.Popen(  # noqa: S603
            command,
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except FileNotFoundError as exc:
        raise CommandError(f"command not found: {command[0]}") from exc
    except OSError as exc:
        raise CommandError(f"could not start command {command[0]}: {exc}") from exc

    tail: deque[str] = deque(maxlen=tail_size)
    try:
        if process.stdout is not None:
            for raw_line in process.stdout:
                line = raw_line.rstrip("\r\n")
                tail.append(line)
                if on_line is not None:
                    on_line(line)
        returncode = process.wait()
    except KeyboardInterrupt:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    return CommandStreamResult(returncode=returncode, tail=tuple(tail))


def run_interactive(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Run a foreground command with inherited stdio and signal forwarding.

    Args:
        args: Command and arguments.
        cwd: Working directory.
        env: Environment variables; defaults to the current environment.

    Returns:
        Normalized child exit code (negative signal codes become 128 + signal).

    Raises:
        CommandError: If the command cannot be started.
    """
    command = [str(arg) for arg in args]
    if not command:
        raise CommandError("cannot run an empty command")
    logger.debug("running: %s", _format_command(command))
    try:
        process = subprocess.Popen(  # noqa: S603
            command,
            cwd=cwd,
            env=dict(env) if env is not None else None,
        )
    except FileNotFoundError as exc:
        raise CommandError(f"command not found: {command[0]}") from exc
    except OSError as exc:
        raise CommandError(f"could not start command {command[0]}: {exc}") from exc

    previous_handlers: dict[int, Any] = {}

    def forward_signal(signum: int, _frame: FrameType | None) -> None:
        if process.poll() is None:
            try:
                process.send_signal(signum)
            except (OSError, ValueError):
                logger.debug("could not forward signal %s to child process", signum)

    if os.name == "posix":
        forwardable: list[int] = [signal.SIGTERM]
        sighup = getattr(signal, "SIGHUP", None)
        if isinstance(sighup, int):
            forwardable.append(sighup)
        for signum in forwardable:
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, forward_signal)

    try:
        returncode = process.wait()
    except KeyboardInterrupt:
        if process.poll() is None:
            try:
                process.send_signal(signal.SIGINT)
            except (OSError, ValueError) as exc:
                logger.debug("could not send SIGINT to child process: %s", exc)
                if os.name != "nt":
                    process.terminate()
            # On Windows the child shares the console and also receives
            # CTRL_C_EVENT; wait for it to exit gracefully before terminating.
        try:
            returncode = process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                returncode = process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                returncode = process.wait()
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)

    if returncode < 0:
        return 128 + (-returncode)
    return returncode
