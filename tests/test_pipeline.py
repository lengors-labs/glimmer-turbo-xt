"""Tests for pipeline wiring of the run target."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from glimmer_turbo_xt import pipeline
from glimmer_turbo_xt.build import BuildOutcome
from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.manifests import ReleaseAsset
from glimmer_turbo_xt.models import ModelsOutcome
from glimmer_turbo_xt.pipeline import PipelineOptions, run_pipeline
from glimmer_turbo_xt.prebuilt import PrebuiltOutcome
from glimmer_turbo_xt.runner import RunTarget
from glimmer_turbo_xt.source import SourceInfo

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeTools:
    def __init__(self, git: Path) -> None:
        self.git = git


def _models_outcome(tmp_path: Path) -> ModelsOutcome:
    return ModelsOutcome(
        target=tmp_path / "target.gguf",
        draft=tmp_path / "draft.gguf",
        target_sha256="0" * 64,
        draft_sha256="1" * 64,
        mmproj=None,
        mmproj_sha256=None,
        state={},
    )


def _install_common_mocks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> list[RunTarget]:
    captured: list[RunTarget] = []
    models = _models_outcome(tmp_path)

    def fake_launch(target: RunTarget, *, passthrough: tuple[str, ...] = ()) -> int:
        captured.append(target)
        return 0

    def fake_ensure_models(**kwargs: Any) -> ModelsOutcome:
        return models

    monkeypatch.setattr(pipeline, "find_repo_root", lambda: REPO_ROOT)
    monkeypatch.setattr(pipeline, "ensure_models", fake_ensure_models)
    monkeypatch.setattr(pipeline, "launch_server", fake_launch)
    return captured


def test_prebuilt_run_target_is_marked_patched(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured = _install_common_mocks(monkeypatch, tmp_path)
    asset = ReleaseAsset(
        platform="linux",
        arch="x86_64",
        filename="asset.tar.gz",
        url="https://example.com/asset.tar.gz",
        sha256="0" * 64,
        archive="tar.gz",
    )
    prebuilt = PrebuiltOutcome(binary=tmp_path / "server", bin_dir=tmp_path, state={})
    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("prebuilt", asset))
    monkeypatch.setattr(pipeline, "ensure_prebuilt", lambda **kwargs: prebuilt)
    options = PipelineOptions(
        mode="prebuilt",
        run=True,
        model_path=tmp_path / "target.gguf",
        draft_path=tmp_path / "draft.gguf",
        work_dir=tmp_path / "work",
        dist_dir=tmp_path / "dist",
    )

    assert run_pipeline(options, Console(assume_yes=True, no_input=True)) == 0
    assert len(captured) == 1
    assert captured[0].patched is True
    assert captured[0].binary == tmp_path / "server"


@pytest.mark.parametrize(
    ("stock", "patches_state", "expected_patched"),
    [
        (True, {"stock": True, "entries": []}, False),
        (False, {"stock": False, "entries": []}, True),
    ],
)
def test_source_run_target_patched_flag_follows_patch_stage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stock: bool,
    patches_state: dict[str, Any],
    expected_patched: bool,
) -> None:
    captured = _install_common_mocks(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("source", None))
    monkeypatch.setattr(pipeline, "_tools_state", lambda tools, arch: {})
    tools = _FakeTools(git=tmp_path / "git")
    monkeypatch.setattr(pipeline, "ensure_source_tools", lambda **kwargs: (tools, "89"))
    source = SourceInfo(
        path=tmp_path / "source",
        commit="e922afc6eaafefa3aafe1ef5a806643171b46841",
        ref="pinned",
        requested_ref="pinned",
        repository="https://github.com/ggml-org/llama.cpp",
        kind="pinned",
    )
    monkeypatch.setattr(pipeline, "resolve_source", lambda **kwargs: source)
    patch_calls: list[dict[str, Any]] = []

    def fake_apply_patch_stage(**kwargs: Any) -> dict[str, Any]:
        patch_calls.append(kwargs)
        return dict(patches_state)

    monkeypatch.setattr(pipeline, "apply_patch_stage", fake_apply_patch_stage)
    build = BuildOutcome(
        binary=tmp_path / "server",
        bin_dir=tmp_path,
        dist_dir=tmp_path / "dist",
        fingerprint="fingerprint",
        state={},
    )
    monkeypatch.setattr(pipeline, "build_source", lambda **kwargs: build)
    options = PipelineOptions(
        stock=stock,
        run=True,
        model_path=tmp_path / "target.gguf",
        draft_path=tmp_path / "draft.gguf",
        work_dir=tmp_path / "work",
        dist_dir=tmp_path / "dist",
    )

    assert run_pipeline(options, Console(assume_yes=True, no_input=True)) == 0
    assert len(patch_calls) == 1
    assert patch_calls[0]["stock"] is stock
    assert len(captured) == 1
    assert captured[0].patched is expected_patched
