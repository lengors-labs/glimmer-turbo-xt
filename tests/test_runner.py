"""Tests for the llama-server command and environment defaults."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from glimmer_turbo_xt.exceptions import RunError
from glimmer_turbo_xt.runner import RunTarget, build_server_command, build_server_environment

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = REPO_ROOT / "lmstudio" / "profile.json"


def _target(tmp_path: Path, *, patched: bool = True) -> RunTarget:
    return RunTarget(
        binary=tmp_path / "llama-server",
        bin_dir=tmp_path,
        target=tmp_path / "target.gguf",
        draft=tmp_path / "draft.gguf",
        patched=patched,
    )


def _flag_value(command: list[str], flag: str) -> str:
    assert flag in command
    return command[command.index(flag) + 1]


def test_build_server_command_uses_cli_defaults(tmp_path: Path) -> None:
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


def test_build_server_command_rejects_mmap_disabled(tmp_path: Path) -> None:
    with pytest.raises(RunError, match="mmap"):
        build_server_command(_target(tmp_path), ("--load-mode", "none"))


def test_profile_flags_align_with_runner_defaults(tmp_path: Path) -> None:
    raw: object = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    override = raw["lmstudioOverride"]
    assert isinstance(override, dict)
    overrides = override["overrides"]
    additional_args = override["additionalArgs"]
    assert isinstance(overrides, dict)
    assert isinstance(additional_args, list)
    additional = {group[0]: group[1] for group in additional_args}

    command = build_server_command(_target(tmp_path))
    alias_pairs = {
        "--cache-type-k": "-ctk",
        "--cache-type-v": "-ctv",
        "--parallel": "-np",
        "--ctx-size": "-c",
        "--batch-size": "--batch-size",
        "--flash-attn": "-fa",
    }
    for profile_flag, runner_flag in alias_pairs.items():
        assert overrides[profile_flag] == _flag_value(command, runner_flag)
    for flag in (
        "--spec-type",
        "--spec-draft-n-max",
        "--spec-tree-n",
        "--spec-tree-grow",
    ):
        assert additional[flag] == _flag_value(command, flag)
    assert additional["--n-gpu-layers-draft"] == _flag_value(command, "-ngld")
    assert additional["--model-draft"] == "<absolute path to draft GGUF>"
    assert _flag_value(command, "--model-draft") == str(tmp_path / "draft.gguf")
