"""Launch llama-server with glimmer-turbo defaults."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from glimmer_turbo_xt.commands import (
    CommandError,
    format_command_for_log,
    run_interactive,
)
from glimmer_turbo_xt.exceptions import RunError
from glimmer_turbo_xt.platforms import current_platform

__all__ = [
    "RunTarget",
    "build_server_command",
    "build_server_environment",
    "launch_server",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RunTarget:
    """Validated server binary and model paths."""

    binary: Path
    bin_dir: Path
    target: Path
    draft: Path
    mmproj: Path | None = None
    patched: bool = True


def _has_mmap_disabled(args: Sequence[str]) -> bool:
    for index, arg in enumerate(args):
        normalized = arg.strip().lower()
        if normalized in {"-lm", "--load-mode"}:
            if index + 1 < len(args) and args[index + 1].strip().lower() == "none":
                return True
        elif normalized.startswith("-lm=") or normalized.startswith("--load-mode="):
            value = normalized.split("=", 1)[1]
            if value == "none":
                return True
    return False


def _local_date_iso() -> str:
    return datetime.now(tz=UTC).astimezone().date().isoformat()


def build_server_command(
    target: RunTarget,
    passthrough: Sequence[str] = (),
) -> list[str]:
    """Build the llama-server argument list.

    Args:
        target: Resolved binary and model paths.
        passthrough: Additional llama-server arguments after ``--``.

    Returns:
        Command argument list. Patched builds also get the draft-tree flags;
        stock builds omit them.

    Raises:
        RunError: If passthrough arguments attempt to disable mmap loading.
    """
    if _has_mmap_disabled(passthrough):
        raise RunError(
            "llama-server must load the model with mmap; '-lm none' / "
            "'--load-mode none' is not supported"
        )
    chat_template_kwargs = json.dumps(
        {"current_date": _local_date_iso()},
        separators=(",", ":"),
    )
    command = [
        str(target.binary),
        "-m",
        str(target.target),
        "-ngl",
        "999",
        "-fa",
        "on",
        "-np",
        "1",
        "-c",
        "262144",
        "--batch-size",
        "1536",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--model-draft",
        str(target.draft),
        "-ngld",
        "999",
        "--spec-type",
        "draft-dflash",
        "--spec-draft-n-max",
        "15",
    ]
    if target.patched:
        command.extend(
            [
                "--spec-tree-n",
                "32",
                "--spec-tree-grow",
                "0.01,0.5,0.8,0.1",
            ]
        )
    command.extend(
        [
            "--jinja",
            "--load-mode",
            "mmap",
            "--temp",
            "1.0",
            "--top-p",
            "0.95",
            "--top-k",
            "64",
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "--alias",
            "muse-glimmer-1.5-30b",
            "--chat-template-kwargs",
            chat_template_kwargs,
        ]
    )
    if target.mmproj is not None:
        command.extend(["--mmproj", str(target.mmproj)])
    command.extend(passthrough)
    return command


def build_server_environment(
    bin_dir: Path,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return the child environment for llama-server.

    Args:
        bin_dir: Directory containing the server binary and shared libraries.
        base: Base environment; defaults to ``os.environ``.

    Returns:
        Environment with inherited variables and library search paths.
    """
    environment = dict(os.environ if base is None else base)

    platform_key = current_platform()
    if platform_key == "linux":
        existing = environment.get("LD_LIBRARY_PATH")
        environment["LD_LIBRARY_PATH"] = (
            f"{bin_dir}:{existing}" if existing is not None and existing != "" else str(bin_dir)
        )
    elif platform_key == "darwin":
        existing = environment.get("DYLD_LIBRARY_PATH")
        environment["DYLD_LIBRARY_PATH"] = (
            f"{bin_dir}:{existing}" if existing is not None and existing != "" else str(bin_dir)
        )
    elif platform_key == "windows":
        path_key = next(
            (key for key in environment if key.upper() == "PATH"),
            "PATH",
        )
        existing = environment.get(path_key)
        environment[path_key] = (
            f"{bin_dir}{os.pathsep}{existing}"
            if existing is not None and existing != ""
            else str(bin_dir)
        )
    return environment


def launch_server(
    target: RunTarget,
    *,
    passthrough: Sequence[str] = (),
) -> int:
    """Launch llama-server in the foreground and propagate its exit code.

    Args:
        target: Resolved binary and model paths.
        passthrough: Additional llama-server arguments after ``--``.

    Returns:
        Exit code from llama-server.

    Raises:
        RunError: If prerequisites are missing or the process cannot start.
    """
    if not target.binary.is_file():
        raise RunError(f"llama-server binary not found: {target.binary}")
    if os.name != "nt" and not os.access(target.binary, os.X_OK):
        raise RunError(f"llama-server binary is not executable: {target.binary}")
    if not target.target.is_file():
        raise RunError(
            f"target model file not found: {target.target}; pass --model, "
            "--models-dir, or --model-path/--draft-path"
        )
    if not target.draft.is_file():
        raise RunError(
            f"draft model file not found: {target.draft}; pass --model, "
            "--models-dir, or --model-path/--draft-path"
        )
    if target.mmproj is not None and not target.mmproj.is_file():
        raise RunError(f"mmproj file not found: {target.mmproj}")

    command = build_server_command(target, passthrough)
    environment = build_server_environment(target.bin_dir)
    logger.info("launching llama-server: %s", format_command_for_log(command))
    try:
        return run_interactive(command, env=environment)
    except CommandError as exc:
        raise RunError(f"failed to launch llama-server: {exc}") from exc
