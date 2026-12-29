"""Tests for the llama-server command and environment defaults."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from glimmer_turbo_xt import runner
from glimmer_turbo_xt.commands import CommandError
from glimmer_turbo_xt.exceptions import RunError
from glimmer_turbo_xt.runner import (
    RunTarget,
    build_server_command,
    build_server_environment,
    launch_server,
)


def _target(tmp_path: Path, *, patched: bool = True, mmproj: Path | None = None) -> RunTarget:
    return RunTarget(
        binary=tmp_path / "llama-server",
        bin_dir=tmp_path,
        target=tmp_path / "target.gguf",
        draft=tmp_path / "draft.gguf",
        mmproj=mmproj,
        patched=patched,
    )


def _flag_value(command: list[str], flag: str) -> str:
    assert flag in command
    return command[command.index(flag) + 1]


def test_build_server_command_uses_cli_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_local_date_iso", lambda: "2026-01-02")
    command = build_server_command(_target(tmp_path))
    assert _flag_value(command, "--spec-tree-n") == "32"
    assert _flag_value(command, "--spec-tree-grow") == "0.01,0.5,0.8,0.1"
    assert _flag_value(command, "--batch-size") == "1536"
    assert _flag_value(command, "--spec-type") == "draft-dflash"
    assert _flag_value(command, "--spec-draft-n-max") == "15"
    assert _flag_value(command, "-ctk") == "q8_0"
    assert _flag_value(command, "-ctv") == "q8_0"
    assert _flag_value(command, "-np") == "1"
    assert _flag_value(command, "-c") == "262144"
    assert _flag_value(command, "-fa") == "on"
    assert _flag_value(command, "-ngld") == "999"
    assert _flag_value(command, "--load-mode") == "mmap"
    assert _flag_value(command, "--chat-template-kwargs") == '{"current_date":"2026-01-02"}'
    assert json.loads(_flag_value(command, "--chat-template-kwargs")) == {
        "current_date": "2026-01-02"
    }


def test_build_server_command_omits_tree_flags_for_stock_build(tmp_path: Path) -> None:
    command = build_server_command(_target(tmp_path, patched=False))
    assert "--spec-tree-n" not in command
    assert "--spec-tree-grow" not in command
    assert "0.01,0.5,0.8,0.1" not in command
    assert _flag_value(command, "--batch-size") == "1536"
    assert _flag_value(command, "--spec-type") == "draft-dflash"
    assert _flag_value(command, "--spec-draft-n-max") == "15"
    assert _flag_value(command, "--model-draft") == str(tmp_path / "draft.gguf")
    assert _flag_value(command, "-ngld") == "999"
    assert _flag_value(command, "--load-mode") == "mmap"


def test_build_server_command_includes_mmproj_and_passthrough(tmp_path: Path) -> None:
    mmproj = tmp_path / "mmproj.gguf"
    target = _target(tmp_path, mmproj=mmproj)
    command = build_server_command(target, ("--threads", "8"))

    assert _flag_value(command, "--mmproj") == str(mmproj)
    assert command[-2:] == ["--threads", "8"]


def test_build_server_environment_does_not_set_glimmer_defaults(tmp_path: Path) -> None:
    environment = build_server_environment(tmp_path, base={})
    for name in (
        "SPEC_TREE_N",
        "SPEC_TREE_GROW",
        "LLAMA_ARG_BATCH",
        "GLIMMER_MASK_FREE",
        "GLIMMER_CHAT_CACHE",
    ):
        assert name not in environment


def test_build_server_environment_preserves_user_overrides(tmp_path: Path) -> None:
    base = {
        "SPEC_TREE_N": "16",
        "SPEC_TREE_GROW": "0,0,0",
        "LLAMA_ARG_BATCH": "2048",
        "GLIMMER_MASK_FREE": "0",
        "GLIMMER_CHAT_CACHE": "0",
    }
    environment = build_server_environment(tmp_path, base=base)
    for name, value in base.items():
        assert environment[name] == value


def test_passthrough_appends_overrides_after_defaults(tmp_path: Path) -> None:
    passthrough = (
        "--spec-tree-n",
        "16",
        "--spec-tree-grow",
        "0.1,0.2,0.3",
        "--batch-size",
        "512",
    )
    command = build_server_command(_target(tmp_path), passthrough)
    assert command[-6:] == list(passthrough)
    assert command.count("--spec-tree-n") == 2
    assert command.count("--spec-tree-grow") == 2
    assert command.count("--batch-size") == 2


@pytest.mark.parametrize(
    "passthrough",
    [
        ("--load-mode", "none"),
        ("-lm", "none"),
        ("--load-mode=NONE",),
        ("-LM=None",),
        ("--load-mode", "none", "--threads", "4"),
    ],
)
def test_build_server_command_rejects_mmap_disabled(
    tmp_path: Path,
    passthrough: tuple[str, ...],
) -> None:
    with pytest.raises(RunError, match="mmap"):
        build_server_command(_target(tmp_path), passthrough)


@pytest.mark.parametrize(
    "passthrough",
    [
        ("--load-mode",),
        ("-lm", "mmap"),
        ("--load-mode=mmap",),
        ("-lm=",),
        ("--load-mode=full",),
    ],
)
def test_build_server_command_allows_other_load_modes(
    tmp_path: Path,
    passthrough: tuple[str, ...],
) -> None:
    command = build_server_command(_target(tmp_path), passthrough)
    assert command[-len(passthrough) :] == list(passthrough)


@pytest.mark.parametrize(
    ("platform_key", "base", "expected_key", "expected_value"),
    [
        ("linux", {}, "LD_LIBRARY_PATH", None),
        ("linux", {"LD_LIBRARY_PATH": ""}, "LD_LIBRARY_PATH", None),
        ("linux", {"LD_LIBRARY_PATH": "/opt/lib"}, "LD_LIBRARY_PATH", "/opt/lib"),
        ("darwin", {}, "DYLD_LIBRARY_PATH", None),
        ("darwin", {"DYLD_LIBRARY_PATH": "/opt/lib"}, "DYLD_LIBRARY_PATH", "/opt/lib"),
        ("windows", {}, "PATH", None),
        ("windows", {"Path": ""}, "Path", None),
        ("windows", {"Path": r"C:\Windows"}, "Path", r"C:\Windows"),
        ("freebsd", {}, "LD_LIBRARY_PATH", "absent"),
    ],
)
def test_build_server_environment_sets_platform_library_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform_key: str,
    base: dict[str, str],
    expected_key: str,
    expected_value: str | None,
) -> None:
    monkeypatch.setattr(runner, "current_platform", lambda: platform_key)

    environment = build_server_environment(tmp_path, base=base)

    if expected_value == "absent":
        assert expected_key not in environment
        return
    value = environment[expected_key]
    if expected_value is None:
        assert value == str(tmp_path)
    elif platform_key == "windows":
        assert value == f"{tmp_path}{os.pathsep}{expected_value}"
    else:
        assert value == f"{tmp_path}:{expected_value}"


def test_build_server_environment_uses_current_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GLIMMER_TEST_VAR", "present")
    monkeypatch.setattr(runner, "current_platform", lambda: "freebsd")

    environment = build_server_environment(tmp_path)

    assert environment["GLIMMER_TEST_VAR"] == "present"


def test_launch_server_validates_prerequisites(tmp_path: Path) -> None:
    target = _target(tmp_path)
    with pytest.raises(RunError, match="binary not found"):
        launch_server(target)

    target.binary.write_text("", encoding="utf-8")
    target.binary.chmod(0o755)
    with pytest.raises(RunError, match="target model file not found"):
        launch_server(target)

    target.target.write_text("", encoding="utf-8")
    with pytest.raises(RunError, match="draft model file not found"):
        launch_server(target)

    target.draft.write_text("", encoding="utf-8")
    with pytest.raises(RunError, match="mmproj file not found"):
        launch_server(_target(tmp_path, mmproj=tmp_path / "missing-mmproj.gguf"))


def test_launch_server_rejects_non_executable_binary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(tmp_path)
    target.binary.write_text("", encoding="utf-8")
    if os.name == "nt":
        monkeypatch.setattr(runner.os, "name", "posix")
    monkeypatch.setattr(runner.os, "access", lambda path, mode: False)

    with pytest.raises(RunError, match="not executable"):
        launch_server(target)


def test_launch_server_builds_command_and_returns_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(tmp_path)
    target.binary.write_text("", encoding="utf-8")
    target.binary.chmod(0o755)
    target.target.write_text("", encoding="utf-8")
    target.draft.write_text("", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_run_interactive(
        args: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> int:
        captured["args"] = args
        captured["cwd"] = cwd
        captured["env"] = env
        return 7

    monkeypatch.setattr(runner, "run_interactive", fake_run_interactive)

    assert launch_server(target, passthrough=("--threads", "4")) == 7
    args = captured["args"]
    assert isinstance(args, list)
    assert args[-2:] == ["--threads", "4"]
    env = captured["env"]
    assert isinstance(env, dict)


def test_launch_server_wraps_command_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(tmp_path)
    target.binary.write_text("", encoding="utf-8")
    target.binary.chmod(0o755)
    target.target.write_text("", encoding="utf-8")
    target.draft.write_text("", encoding="utf-8")

    def fail_run(*args: object, **kwargs: object) -> int:
        raise CommandError("could not start")

    monkeypatch.setattr(runner, "run_interactive", fail_run)

    with pytest.raises(RunError, match="failed to launch llama-server"):
        launch_server(target)
