"""Additional tests for pipeline helpers, dry-run, clean, and orchestration."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, override

import pytest

from glimmer_turbo_xt import manifests, pipeline
from glimmer_turbo_xt.build import BuildOutcome
from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.exceptions import (
    CleanError,
    ModelError,
    PatchError,
    PrebuiltError,
    StateError,
    ToolError,
    UserInputError,
)
from glimmer_turbo_xt.manifests import (
    DEFAULT_MODEL_SET,
    LlamaCppPin,
    ModelFile,
    ModelSet,
    PatchEntry,
    PatchSeries,
    ReleaseAsset,
    ReleaseManifest,
    VersionsManifest,
    load_versions_manifest,
)
from glimmer_turbo_xt.models import ModelsOutcome
from glimmer_turbo_xt.pipeline import PipelineOptions, run_pipeline
from glimmer_turbo_xt.prebuilt import PrebuiltOutcome
from glimmer_turbo_xt.source import SourceInfo
from glimmer_turbo_xt.state import State, StateStore
from glimmer_turbo_xt.tools import GpuInfo, Toolchain

REPO_ROOT = Path(__file__).resolve().parents[1]


class _RecordingConsole(Console):
    def __init__(self, *, answer: bool = True, error: BaseException | None = None) -> None:
        self.out = io.StringIO()
        self.err = io.StringIO()
        super().__init__(stdout=self.out, stderr=self.err)
        self.answer = answer
        self.error = error
        self.questions: list[tuple[str, bool, bool | None]] = []

    @override
    def echo(self, message: str = "", *, err: bool = False) -> None:
        if err:
            self.err.write(message + "\n")
        else:
            self.out.write(message + "\n")

    @override
    def confirm(
        self,
        question: str,
        *,
        default: bool = False,
        yes_accepts: bool | None = None,
    ) -> bool:
        self.questions.append((question, default, yes_accepts))
        if self.error is not None:
            raise self.error
        return self.answer


def _console() -> tuple[_RecordingConsole, io.StringIO]:
    console = _RecordingConsole()
    return console, console.out


def _toolchain(*, git: Path | None = Path("/usr/bin/git")) -> Toolchain:
    return Toolchain(
        git=git,
        git_version="git version 2.45" if git is not None else None,
        cmake=Path("/usr/bin/cmake"),
        cmake_version="cmake version 3.30",
        ninja=None,
        ninja_version=None,
        make=None,
        make_version=None,
        compiler=Path("/usr/bin/c++"),
        compiler_version="c++ 13",
        compiler_kind="gcc",
        visual_studio=None,
        cuda_home=Path("/usr/local/cuda"),
        nvcc=Path("/usr/local/cuda/bin/nvcc"),
        cuda_version="12.8",
        nvidia_smi=Path("/usr/bin/nvidia-smi"),
        gpu=GpuInfo("RTX 4090", "8.9", 24576),
        python_version="3.13.5",
        uv=Path("/usr/bin/uv"),
        uv_version="uv 0.14.0",
        free_disk_bytes=100 * 1024**3,
    )


def _asset() -> ReleaseAsset:
    return ReleaseAsset(
        platform="linux",
        arch="x86_64",
        filename="glimmer.tar.gz",
        url="https://example.com/glimmer.tar.gz",
        sha256="a" * 64,
        archive="tar.gz",
    )


def _versions(
    *,
    releases: ReleaseManifest | None = None,
    with_models: bool = True,
    with_mmproj: bool = False,
) -> VersionsManifest:
    models: dict[str, ModelSet] = {}
    if with_models:
        files = {
            "target": ModelFile("target.gguf", "b" * 64),
            "draft": ModelFile("draft.gguf", "c" * 64),
        }
        if with_mmproj:
            files["mmproj"] = ModelFile("mmproj.gguf", "d" * 64)
        models[DEFAULT_MODEL_SET] = ModelSet(
            name=DEFAULT_MODEL_SET,
            repository="meta-models/Muse-Glimmer",
            revision="main",
            files=files,
        )
    return VersionsManifest(
        schema_version=1,
        llama_cpp=LlamaCppPin(
            repository="https://github.com/ggml-org/llama.cpp",
            commit="e922afc6eaafefa3aafe1ef5a806643171b46841",
        ),
        models=models,
        releases=releases,
    )


def _series(*paths: str) -> PatchSeries:
    return PatchSeries(
        schema_version=1,
        patches=tuple(
            PatchEntry(path=path, sha256="e" * 64, purpose="purpose", origin=None) for path in paths
        ),
    )


def _setup_repo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    versions: VersionsManifest | None = None,
    series: PatchSeries | None = None,
) -> Path:
    root = tmp_path / "repo"
    root.mkdir(exist_ok=True)
    monkeypatch.setattr(pipeline, "find_repo_root", lambda: root)
    monkeypatch.setattr(pipeline, "load_versions_manifest", lambda path: versions or _versions())
    monkeypatch.setattr(pipeline, "load_patch_series", lambda path: series or _series())
    return root


def _patch_platform(
    monkeypatch: pytest.MonkeyPatch,
    platform_key: str,
    arch: str,
) -> None:
    monkeypatch.setattr(pipeline, "current_platform", lambda: platform_key)
    monkeypatch.setattr(pipeline, "current_arch", lambda: arch)
    monkeypatch.setattr(manifests, "current_platform", lambda: platform_key)
    monkeypatch.setattr(manifests, "current_arch", lambda: arch)


def test_models_requested_and_stage_request_helpers() -> None:
    assert pipeline._models_requested(PipelineOptions()) is False
    assert pipeline._models_requested(PipelineOptions(model_name="x")) is True
    assert pipeline._models_requested(PipelineOptions(model_path=Path("m"))) is True
    assert pipeline._models_requested(PipelineOptions(draft_path=Path("d"))) is True
    assert pipeline._models_requested(PipelineOptions(models_dir=Path("dir"))) is True
    assert pipeline._models_requested(PipelineOptions(with_mmproj=True)) is True

    assert pipeline._has_stage_request(PipelineOptions()) is False
    assert pipeline._has_stage_request(PipelineOptions(run=True)) is True
    assert pipeline._has_stage_request(PipelineOptions(mode="prebuilt")) is True
    assert pipeline._has_stage_request(PipelineOptions(stock=True)) is True
    assert pipeline._has_stage_request(PipelineOptions(llama_path=Path("llama"))) is True
    assert pipeline._has_stage_request(PipelineOptions(llama_ref="latest")) is True
    assert pipeline._has_stage_request(PipelineOptions(model_name="x")) is True


def test_section_text_and_format_model_entry() -> None:
    assert pipeline._section_text(None, "key") is None
    assert pipeline._section_text({}, "key") is None
    assert pipeline._section_text({"key": "value"}, "key") == "value"
    assert pipeline._section_text({"key": True}, "key") == "true"
    assert pipeline._section_text({"key": False}, "key") == "false"
    assert pipeline._section_text({"key": 5}, "key") == "5"
    assert pipeline._section_text({"key": 1.5}, "key") == "1.5"
    assert pipeline._section_text({"key": ["x"]}, "key") is None

    assert pipeline._format_model_entry(None) == "not resolved"
    assert pipeline._format_model_entry({}) == "not resolved"
    assert pipeline._format_model_entry({"path": 123}) == "not resolved"
    assert (
        pipeline._format_model_entry(
            {
                "path": "/models/target.gguf",
                "sha256": "a" * 64,
                "size": 1234,
            }
        )
        == f"/models/target.gguf sha256={'a' * 12} size=1234"
    )
    assert pipeline._format_model_entry({"path": "/x", "size": True}) == "/x"


def test_resolve_mode_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_platform(monkeypatch, "linux", "x86_64")
    asset = _asset()
    versions = _versions(releases=ReleaseManifest(tag="v1", assets=(asset,)))

    assert pipeline._resolve_mode(PipelineOptions(mode="from_source"), _versions()) == (
        "source",
        None,
    )
    assert pipeline._resolve_mode(PipelineOptions(mode="prebuilt"), versions) == (
        "prebuilt",
        asset,
    )

    _patch_platform(monkeypatch, "windows", "arm64")
    with pytest.raises(PrebuiltError, match="windows/arm64"):
        pipeline._resolve_mode(PipelineOptions(mode="prebuilt"), versions)

    assert pipeline._resolve_mode(PipelineOptions(stock=True), versions) == ("source", None)
    assert pipeline._resolve_mode(
        PipelineOptions(llama_path=Path("llama")),
        versions,
    ) == ("source", None)
    assert pipeline._resolve_mode(PipelineOptions(llama_ref="latest"), versions) == (
        "source",
        None,
    )

    _patch_platform(monkeypatch, "linux", "x86_64")
    assert pipeline._resolve_mode(PipelineOptions(), versions) == ("prebuilt", asset)
    assert pipeline._resolve_mode(PipelineOptions(), _versions()) == ("source", None)


def test_tools_state_with_and_without_gpu() -> None:
    tools = _toolchain()
    state = pipeline._tools_state(tools, "89")
    assert state["arch"] == "89"
    assert state["versions"]["git"] == "git version 2.45"
    assert state["cuda_home"] == str(Path("/usr/local/cuda"))
    assert state["cuda_version"] == "12.8"
    assert state["gpu"] == {
        "name": "RTX 4090",
        "compute_cap": "8.9",
        "memory_mb": 24576,
    }
    assert len(state["fingerprint"]) == 64
    assert isinstance(state["checked_at"], str)

    no_gpu = pipeline._tools_state(_toolchain(), "89")
    assert no_gpu["arch"] == "89"

    original = tools.gpu
    tools.gpu = None
    try:
        without_gpu = pipeline._tools_state(tools, "86")
    finally:
        tools.gpu = original
    assert without_gpu["gpu"] is None


def test_run_status_not_initialized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_platform(monkeypatch, "linux", "x86_64")
    console, out = _console()
    versions = _versions(releases=ReleaseManifest(tag="v1", assets=(_asset(),)))
    work_dir = tmp_path / "work"
    dist_dir = tmp_path / "dist"
    store = StateStore(work_dir / "state.json")

    result = pipeline._run_status(console, store, work_dir, dist_dir, versions, 5)

    assert result == 0
    text = out.getvalue()
    assert "glimmer-turbo-xt status" in text
    assert "pinned llama.cpp: e922afc6" in text
    assert "pinned patches: 5" in text
    assert "prebuilt asset: glimmer.tar.gz (linux/x86_64)" in text
    assert f"work dir: {work_dir}" in text
    assert f"dist dir: {dist_dir}" in text
    assert f"state file: {work_dir / 'state.json'}" in text
    assert "state: not initialized" in text


def test_run_status_full_and_sparse_states(tmp_path: Path) -> None:
    console, out = _console()
    stored_binary = tmp_path / "server"
    stored_binary.write_text("", encoding="utf-8")
    prebuilt_binary = tmp_path / "prebuilt-server"
    prebuilt_binary.write_text("", encoding="utf-8")
    store = StateStore(tmp_path / "state.json")
    state = State(
        updated_at="now",
        tools={
            "arch": "89",
            "versions": {
                "git": "git 2",
                "cmake": "cmake 3",
                "compiler": "gcc 13",
                "cuda": "12.8",
                "ignored": 5,
            },
        },
        source={
            "kind": "remote",
            "ref": "pinned",
            "resolved_commit": "abc",
            "path": "/llama",
        },
        patches={
            "stock": False,
            "entries": [{"path": "a"}, {"path": "b"}],
            "series_hash": "hash123",
        },
        build={
            "binary": str(stored_binary),
            "arch": "89",
            "fingerprint": "fp",
        },
        prebuilt={
            "asset": {"filename": "glimmer.tar.gz"},
            "binary": str(prebuilt_binary),
            "fingerprint": "pfp",
        },
        models={
            "mode": "named",
            "model_set": DEFAULT_MODEL_SET,
            "models_dir": "/models",
            "target": {"path": "/m/t.gguf", "sha256": "a" * 64, "size": 10},
            "draft": {"path": "/m/d.gguf", "sha256": "b" * 64, "size": 20},
            "mmproj": {"path": "/m/m.gguf", "sha256": "c" * 64, "size": 30},
        },
    )
    store.save(state)
    versions = _versions(releases=None)

    assert (
        pipeline._run_status(
            console,
            store,
            tmp_path,
            tmp_path / "dist",
            versions,
            3,
        )
        == 0
    )
    text = out.getvalue()
    assert "prebuilt asset: none pinned for" in text
    assert "updated at:" in text
    assert "tools: arch=89, git=git 2, cmake=cmake 3, compiler=gcc 13, cuda=12.8" in text
    assert "source: remote ref=pinned commit=abc path=/llama" in text
    assert "patches: 2 applied, series_hash=hash123" in text
    assert f"build: binary={stored_binary} (present) arch=89 fingerprint=fp" in text
    assert (
        f"prebuilt: asset=glimmer.tar.gz binary={prebuilt_binary} (present) fingerprint=pfp" in text
    )
    assert "models: mode=named model_set=muse-glimmer-1.5-int4 models_dir=/models" in text
    assert "target: /m/t.gguf sha256=aaaaaaaaaaaa size=10" in text

    out.truncate(0)
    out.seek(0)
    sparse = State(
        tools={"arch": "86"},
        source={"kind": "llama-path"},
        patches={"stock": True},
        build={"binary": str(tmp_path / "missing")},
        prebuilt={"asset": "bad", "binary": None},
        models={"mode": "explicit", "target": "bad", "draft": {}},
    )
    store.save(sparse)

    assert pipeline._run_status(console, store, tmp_path, tmp_path, versions, 1) == 0
    text = out.getvalue()
    assert "tools: arch=86" in text
    assert "source: llama-path ref=unknown commit=unknown path=unknown" in text
    assert "patches: stock (no patches applied)" in text
    assert "build: binary=" in text
    assert "(missing)" in text
    assert "prebuilt: asset=unknown binary=unknown" in text
    assert "models: mode=explicit model_set=explicit models_dir=n/a" in text
    assert "target: not resolved" in text
    assert "  draft:  not resolved" in text
    assert "  mmproj: not resolved" in text

    out.truncate(0)
    out.seek(0)
    empty = State()
    store.save(empty)
    pipeline._run_status(console, store, tmp_path, tmp_path, versions, 0)
    text = out.getvalue()
    assert "tools: not recorded" in text
    assert "source: not prepared" in text
    assert "patches: not applied" in text
    assert "build: not built" in text
    assert "prebuilt: not downloaded" in text
    assert "models: not resolved" in text


def test_print_dry_run_prebuilt_clean_and_models(tmp_path: Path) -> None:
    console, out = _console()
    versions = _versions(releases=ReleaseManifest(tag="v1", assets=(_asset(),)))
    options = PipelineOptions(
        mode="prebuilt",
        clean=True,
        run=True,
        model_path=tmp_path / "target.gguf",
        draft_path=tmp_path / "draft.gguf",
        passthrough=("--threads", "8"),
    )

    pipeline._print_dry_run(
        options=options,
        work_dir=tmp_path / "work",
        dist_dir=tmp_path / "dist",
        mode="prebuilt",
        asset=_asset(),
        versions=versions,
        patch_count=2,
        patch_paths=["a.patch", "b.patch"],
        console=console,
    )

    text = out.getvalue()
    assert "Dry run: no commands will be executed" in text
    assert "mode: prebuilt" in text
    assert "clean: would remove managed work dir" in text
    assert "stage prebuilt: download https://example.com/glimmer.tar.gz" in text
    assert "verify sha256" in text
    assert (
        f"archive cache: {tmp_path / 'work' / 'prebuilt' / 'linux-x86_64' / 'glimmer.tar.gz'}"
        in text
    )
    assert "stage models: verify existing model-path" in text
    assert (
        "stage run: launch llama-server with glimmer defaults with passthrough: --threads 8" in text
    )

    out.truncate(0)
    out.seek(0)
    with pytest.raises(PrebuiltError, match="no prebuilt release asset selected"):
        pipeline._print_dry_run(
            options=PipelineOptions(mode="prebuilt"),
            work_dir=tmp_path,
            dist_dir=tmp_path,
            mode="prebuilt",
            asset=None,
            versions=versions,
            patch_count=0,
            patch_paths=[],
            console=console,
        )


@pytest.mark.parametrize(
    ("options", "expected_fragments"),
    [
        (
            PipelineOptions(
                universal=True,
                install_missing=True,
                jobs=4,
                cuda_home=Path("/opt/cuda"),
                stock=True,
                llama_ref="pinned",
                models_dir=Path("/models"),
            ),
            [
                "arch: 86;89 (--universal)",
                "jobs: 4",
                f"cuda home: {Path('/opt/cuda')}",
                "install missing: enabled",
                "stage source: fetch pinned llama.cpp",
                "stage patch: skipped (--stock; source reset to unpatched HEAD)",
                f"stage models: ensure model set '{DEFAULT_MODEL_SET}' in {Path('/models')}",
                "validate existing files in --models-dir (missing files fail)",
            ],
        ),
        (
            PipelineOptions(
                arch="89",
                install_missing=False,
                llama_path=Path("/llama"),
                models_dir=Path("/models"),
            ),
            [
                "arch: 89",
                "install missing: disabled",
                f"stage source: validate git checkout {Path('/llama')}",
                "stage patch: verify and apply 2 patch(es) in order:",
                "  - a.patch",
                "  - b.patch",
                "stage models: ensure model set",
            ],
        ),
        (
            PipelineOptions(llama_ref="latest", with_mmproj=True),
            [
                "install missing: ask interactively when missing (non-TTY fails)",
                "stage source: resolve latest llama.cpp release tag",
                "stage models: ensure model set",
            ],
        ),
        (
            PipelineOptions(llama_ref="refs/pull/1/head", model_name=DEFAULT_MODEL_SET),
            [
                "stage source: fetch llama.cpp ref 'refs/pull/1/head'",
                "validate existing files or download missing files resumably",
            ],
        ),
        (
            PipelineOptions(run=True),
            [
                "stage models: prompt to download default model set",
                "stage run: launch llama-server with glimmer defaults",
            ],
        ),
    ],
)
def test_print_dry_run_source_modes(
    tmp_path: Path,
    options: PipelineOptions,
    expected_fragments: list[str],
) -> None:
    console, out = _console()
    versions = _versions(with_mmproj=True)

    pipeline._print_dry_run(
        options=options,
        work_dir=tmp_path / "work",
        dist_dir=tmp_path / "dist",
        mode="source",
        asset=None,
        versions=versions,
        patch_count=2,
        patch_paths=["a.patch", "b.patch"],
        console=console,
    )

    text = out.getvalue()
    assert "mode: from-source" in text
    for fragment in expected_fragments:
        assert fragment in text, fragment


def test_print_dry_run_models_errors_and_mmproj(tmp_path: Path) -> None:
    console, out = _console()
    versions = _versions(with_mmproj=True)
    models_dir = Path("/models")
    options = PipelineOptions(
        model_name=DEFAULT_MODEL_SET,
        with_mmproj=True,
        models_dir=models_dir,
    )

    pipeline._print_dry_run(
        options=options,
        work_dir=tmp_path / "work",
        dist_dir=tmp_path / "dist",
        mode="source",
        asset=None,
        versions=versions,
        patch_count=0,
        patch_paths=[],
        console=console,
    )
    text = out.getvalue()
    assert f"  target: target.gguf -> {models_dir / 'target.gguf'}" in text
    assert f"  draft:  draft.gguf -> {models_dir / 'draft.gguf'}" in text
    assert f"  mmproj: mmproj.gguf -> {models_dir / 'mmproj.gguf'}" in text
    assert "validate existing files in --models-dir" in text

    with pytest.raises(ModelError, match="unknown model set 'missing'"):
        pipeline._print_dry_run(
            options=PipelineOptions(model_name="missing"),
            work_dir=tmp_path,
            dist_dir=tmp_path,
            mode="source",
            asset=None,
            versions=versions,
            patch_count=0,
            patch_paths=[],
            console=console,
        )

    with pytest.raises(ModelError, match="does not pin an 'mmproj' file"):
        pipeline._print_dry_run(
            options=PipelineOptions(
                model_name=DEFAULT_MODEL_SET,
                with_mmproj=True,
            ),
            work_dir=tmp_path,
            dist_dir=tmp_path,
            mode="source",
            asset=None,
            versions=_versions(with_mmproj=False),
            patch_count=0,
            patch_paths=[],
            console=console,
        )

    out.truncate(0)
    out.seek(0)
    pipeline._print_dry_run(
        options=PipelineOptions(model_name=DEFAULT_MODEL_SET),
        work_dir=tmp_path,
        dist_dir=tmp_path,
        mode="source",
        asset=None,
        versions=versions,
        patch_count=0,
        patch_paths=[],
        console=console,
    )
    assert "validate existing files or download missing files resumably" in out.getvalue()


def test_print_dry_run_gsq_rco_model_set_with_mmproj(tmp_path: Path) -> None:
    console, out = _console()
    versions = load_versions_manifest(REPO_ROOT)
    model_name = "muse-glimmer-1.5-gsq-rco-iq3-xxs"
    gsq = versions.models[model_name]
    assert gsq.mmproj is not None
    work_dir = tmp_path / "work"
    models_dir = work_dir / "models"

    pipeline._print_dry_run(
        options=PipelineOptions(
            model_name=model_name,
            with_mmproj=True,
            run=True,
        ),
        work_dir=work_dir,
        dist_dir=tmp_path / "dist",
        mode="source",
        asset=None,
        versions=versions,
        patch_count=0,
        patch_paths=[],
        console=console,
    )

    text = out.getvalue()
    assert f"stage models: ensure model set '{model_name}' in {models_dir}" in text
    assert f"  target: {gsq.target.filename} -> {models_dir / gsq.target.filename}" in text
    assert f"  draft:  {gsq.draft.filename} -> {models_dir / gsq.draft.filename}" in text
    assert f"  mmproj: {gsq.mmproj.filename} -> {models_dir / gsq.mmproj.filename}" in text
    assert "validate existing files or download missing files resumably" in text
    assert "stage run: launch llama-server with glimmer defaults" in text


def test_validate_removal_path_protects_unsafe_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    safe = tmp_path / "safe"
    pipeline._validate_removal_path(safe, repo_root=repo_root, label="work dir")

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    with pytest.raises(CleanError, match="refusing to remove unsafe work dir path"):
        pipeline._validate_removal_path(home, repo_root=repo_root, label="work dir")

    with pytest.raises(CleanError, match="refusing to remove unsafe dist dir path"):
        pipeline._validate_removal_path(repo_root, repo_root=repo_root, label="dist dir")

    with pytest.raises(CleanError, match="refusing to remove unsafe work dir path"):
        pipeline._validate_removal_path(tmp_path, repo_root=repo_root, label="work dir")

    anchor = Path(safe.resolve().anchor)
    with pytest.raises(CleanError, match="refusing to remove unsafe work dir path"):
        pipeline._validate_removal_path(anchor, repo_root=repo_root, label="work dir")


def test_model_state_protected_paths_and_collect(tmp_path: Path) -> None:
    models = {
        "target": {"source": "user", "path": "/models/target.gguf"},
        "draft": {"source": "models-dir", "path": "/models/draft.gguf"},
        "mmproj": {"source": "cache", "path": "/cache/mmproj.gguf"},
        "extra": {"source": "user", "path": "/ignored"},
        "models_dir": "/models",
    }
    assert pipeline._model_state_protected_paths(models) == [
        Path("/models/target.gguf"),
        Path("/models/draft.gguf"),
        Path("/models"),
    ]

    no_models_dir = {
        "target": {"source": "user", "path": "/target"},
        "draft": {"source": "cache", "path": "/draft"},
        "mmproj": {"source": "models-dir", "path": ""},
        "models_dir": 123,
    }
    assert pipeline._model_state_protected_paths(no_models_dir) == [Path("/target")]

    state = State(
        source={"origin_path": str(tmp_path / "origin")},
        models={
            "target": {"source": "user", "path": str(tmp_path / "target.gguf")},
            "draft": {"source": "cache", "path": str(tmp_path / "draft.gguf")},
            "mmproj": {"source": "cache", "path": str(tmp_path / "mmproj.gguf")},
            "models_dir": None,
        },
    )
    options = PipelineOptions(
        model_path=tmp_path / "target.gguf",
        draft_path=tmp_path / "draft.gguf",
        models_dir=tmp_path / "models",
        llama_path=tmp_path / "origin",
    )
    protected = pipeline._collect_protected_paths(options, state)
    assert protected == [
        (tmp_path / "target.gguf").resolve(),
        (tmp_path / "draft.gguf").resolve(),
        (tmp_path / "models").resolve(),
        (tmp_path / "origin").resolve(),
    ]
    assert pipeline._collect_protected_paths(PipelineOptions(), None) == []
    assert (
        pipeline._collect_protected_paths(
            PipelineOptions(),
            State(source={"origin_path": 123}, models={}),
        )
        == []
    )


def test_ensure_no_protected_paths_removed(tmp_path: Path) -> None:
    work_dir = (tmp_path / "work").resolve()
    dist_dir = (tmp_path / "dist").resolve()
    pipeline._ensure_no_protected_paths_removed(
        [(tmp_path / "outside").resolve()],
        work_dir=work_dir,
        dist_dir=dist_dir,
    )
    for protected in (
        work_dir,
        dist_dir,
        work_dir / "models",
        dist_dir / "sub",
    ):
        with pytest.raises(CleanError, match="refusing to remove managed directories"):
            pipeline._ensure_no_protected_paths_removed(
                [protected.resolve()],
                work_dir=work_dir,
                dist_dir=dist_dir,
            )


def test_perform_clean_cancelled_and_errors(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    work_dir = tmp_path / "work"
    dist_dir = tmp_path / "dist"
    work_dir.mkdir()
    dist_dir.mkdir()

    cancelled = _RecordingConsole(answer=False)
    assert (
        pipeline._perform_clean(
            console=cancelled,
            repo_root=repo_root,
            work_dir=work_dir,
            dist_dir=dist_dir,
            state=None,
            protected_paths=[],
        )
        is False
    )
    assert "Clean cancelled." in cancelled.out.getvalue()
    assert cancelled.questions == [
        (f"Remove managed work dir {work_dir} and dist dir {dist_dir}?", False, True)
    ]
    assert work_dir.exists()

    error_console = _RecordingConsole(error=UserInputError("no input"))
    with pytest.raises(UserInputError, match="Confirmation is required"):
        pipeline._perform_clean(
            console=error_console,
            repo_root=repo_root,
            work_dir=work_dir,
            dist_dir=dist_dir,
            state=None,
            protected_paths=[],
        )

    with pytest.raises(CleanError, match="refusing to remove unsafe work dir path"):
        pipeline._perform_clean(
            console=_RecordingConsole(),
            repo_root=repo_root,
            work_dir=repo_root,
            dist_dir=dist_dir,
            state=None,
            protected_paths=[],
        )

    with pytest.raises(CleanError, match="refusing to remove managed directories"):
        pipeline._perform_clean(
            console=_RecordingConsole(),
            repo_root=repo_root,
            work_dir=work_dir,
            dist_dir=dist_dir,
            state=None,
            protected_paths=[work_dir / "nested"],
        )


def test_perform_clean_removes_directories_and_worktrees(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    work_dir = tmp_path / "work"
    dist_dir = tmp_path / "dist"
    work_dir.mkdir()
    dist_dir.mkdir()
    (work_dir / "file").write_text("", encoding="utf-8")
    custom_worktree = tmp_path / "custom-worktree"
    custom_worktree.mkdir()
    (custom_worktree / ".git").write_text("gitdir: x", encoding="utf-8")
    state = State(source={"kind": "llama-path", "path": str(custom_worktree)})
    cleaned: list[Path] = []
    monkeypatch.setattr(
        pipeline,
        "cleanup_managed_source",
        lambda path: cleaned.append(path),
    )
    console = _RecordingConsole(answer=True)

    removed = pipeline._perform_clean(
        console=console,
        repo_root=repo_root,
        work_dir=work_dir,
        dist_dir=dist_dir,
        state=state,
        protected_paths=[],
    )

    assert removed is True
    assert not work_dir.exists()
    assert not dist_dir.exists()
    assert cleaned == [custom_worktree]
    assert f"Removed: {work_dir}, {dist_dir}" in console.out.getvalue()

    nothing = _RecordingConsole()
    assert (
        pipeline._perform_clean(
            console=nothing,
            repo_root=repo_root,
            work_dir=work_dir,
            dist_dir=dist_dir,
            state=None,
            protected_paths=[],
        )
        is True
    )
    assert "Nothing to remove." in nothing.out.getvalue()

    same_dir = tmp_path / "same"
    same_dir.mkdir()
    same_console = _RecordingConsole()
    pipeline._perform_clean(
        console=same_console,
        repo_root=repo_root,
        work_dir=same_dir,
        dist_dir=same_dir,
        state=None,
        protected_paths=[],
    )
    assert not same_dir.exists()
    assert f"Removed: {same_dir}" in same_console.out.getvalue()


def test_perform_clean_reports_rmtree_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    work_dir = tmp_path / "work"
    dist_dir = tmp_path / "dist"
    work_dir.mkdir()
    dist_dir.mkdir()
    original_rmtree = pipeline.shutil.rmtree

    def fail_work(path: Path) -> None:
        if path == work_dir:
            raise OSError("work busy")
        original_rmtree(path)

    monkeypatch.setattr(pipeline.shutil, "rmtree", fail_work)
    with pytest.raises(CleanError, match="could not remove work dir"):
        pipeline._perform_clean(
            console=_RecordingConsole(),
            repo_root=repo_root,
            work_dir=work_dir,
            dist_dir=dist_dir,
            state=None,
            protected_paths=[],
        )

    def fail_dist(path: Path) -> None:
        if path == dist_dir:
            raise OSError("dist busy")
        original_rmtree(path)

    monkeypatch.setattr(pipeline.shutil, "rmtree", fail_dist)
    with pytest.raises(CleanError, match="could not remove dist dir"):
        pipeline._perform_clean(
            console=_RecordingConsole(),
            repo_root=repo_root,
            work_dir=work_dir,
            dist_dir=dist_dir,
            state=None,
            protected_paths=[],
        )
    assert not work_dir.exists()
    assert dist_dir.exists()


def test_run_pipeline_status_and_dry_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = _setup_repo(monkeypatch, tmp_path)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        pipeline,
        "_run_status",
        lambda console, store, work_dir, dist_dir, versions, count: (
            calls.append(
                {
                    "store": store,
                    "work_dir": work_dir,
                    "dist_dir": dist_dir,
                    "versions": versions,
                    "count": count,
                }
            )
            or 7
        ),
    )
    options = PipelineOptions(work_dir=root / "work", dist_dir=root / "dist", status=True)

    assert run_pipeline(options, _RecordingConsole()) == 7
    assert calls[0]["work_dir"] == (root / "work").resolve()
    assert calls[0]["dist_dir"] == (root / "dist").resolve()

    dry_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("source", None))
    monkeypatch.setattr(
        pipeline,
        "_print_dry_run",
        lambda **kwargs: dry_calls.append(kwargs),
    )
    assert (
        run_pipeline(
            PipelineOptions(work_dir=root / "work", dist_dir=root / "dist", dry_run=True),
            _RecordingConsole(),
        )
        == 0
    )
    assert dry_calls[0]["mode"] == "source"
    assert dry_calls[0]["patch_count"] == 0


def test_run_pipeline_clean_handling(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = _setup_repo(monkeypatch, tmp_path)
    work_dir = root / "work"
    work_dir.mkdir()
    (work_dir / "state.json").write_text("{bad json", encoding="utf-8")
    clean_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        pipeline,
        "_perform_clean",
        lambda **kwargs: clean_calls.append(kwargs) or True,
    )

    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.pipeline"):
        assert (
            run_pipeline(
                PipelineOptions(work_dir=work_dir, dist_dir=root / "dist", clean=True),
                _RecordingConsole(),
            )
            == 0
        )
    assert "could not read existing state before clean" in caplog.text
    assert clean_calls[-1]["state"] is None

    monkeypatch.setattr(pipeline, "_perform_clean", lambda **kwargs: False)
    monkeypatch.setattr(
        pipeline,
        "_resolve_mode",
        lambda options, versions: pytest.fail("should not resolve mode"),
    )
    assert (
        run_pipeline(
            PipelineOptions(
                work_dir=work_dir,
                dist_dir=root / "dist",
                clean=True,
                run=True,
            ),
            _RecordingConsole(),
        )
        == 0
    )


def test_run_pipeline_clean_with_stage_continues(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = _setup_repo(monkeypatch, tmp_path)
    asset = _asset()
    monkeypatch.setattr(pipeline, "_perform_clean", lambda **kwargs: True)
    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("prebuilt", asset))
    monkeypatch.setattr(
        pipeline,
        "ensure_prebuilt",
        lambda **kwargs: PrebuiltOutcome(
            binary=root / "server",
            bin_dir=root,
            state={"fingerprint": "fp"},
        ),
    )
    monkeypatch.setattr(pipeline, "ensure_models", lambda **kwargs: None)
    options = PipelineOptions(
        work_dir=root / "work",
        dist_dir=root / "dist",
        clean=True,
        mode="prebuilt",
        model_name=DEFAULT_MODEL_SET,
    )

    with pytest.raises(ModelError, match="model stage did not resolve any model files"):
        run_pipeline(options, _RecordingConsole())


def test_run_pipeline_prebuilt_flow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = _setup_repo(monkeypatch, tmp_path)
    asset = _asset()
    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("prebuilt", asset))
    prebuilt_calls: list[dict[str, Any]] = []

    def fake_ensure_prebuilt(**kwargs: Any) -> PrebuiltOutcome:
        prebuilt_calls.append(kwargs)
        return PrebuiltOutcome(
            binary=root / "server",
            bin_dir=root,
            state={"fingerprint": "fp", "binary": str(root / "server")},
        )

    monkeypatch.setattr(pipeline, "ensure_prebuilt", fake_ensure_prebuilt)
    options = PipelineOptions(
        work_dir=root / "work",
        dist_dir=root / "dist",
        mode="prebuilt",
    )

    assert run_pipeline(options, _RecordingConsole()) == 0
    assert prebuilt_calls[0]["force"] is False
    saved = json.loads((root / "work" / "state.json").read_text(encoding="utf-8"))
    assert saved["prebuilt"]["fingerprint"] == "fp"

    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("prebuilt", None))
    with pytest.raises(PrebuiltError, match="no prebuilt release asset selected"):
        run_pipeline(options, _RecordingConsole())


def _setup_source_mocks(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    *,
    patches_state: dict[str, Any] | None = None,
    source_reused: bool = False,
    git: Path | None = Path("/usr/bin/git"),
) -> dict[str, Any]:
    calls: dict[str, Any] = {"patch": [], "build": [], "source": []}
    tools = _toolchain(git=git)
    monkeypatch.setattr(pipeline, "ensure_source_tools", lambda **kwargs: (tools, "89"))
    monkeypatch.setattr(pipeline, "_tools_state", lambda tools, arch: {"arch": arch})

    def fake_resolve_source(**kwargs: Any) -> SourceInfo:
        calls["source"].append(kwargs)
        source_dir = root / "source"
        source_dir.mkdir(parents=True, exist_ok=True)
        (source_dir / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
        return SourceInfo(
            path=source_dir,
            commit="abc",
            ref="pinned",
            requested_ref="pinned",
            repository="repo",
            kind="remote",
            reused=source_reused,
        )

    monkeypatch.setattr(pipeline, "resolve_source", fake_resolve_source)

    def fake_apply_patch_stage(**kwargs: Any) -> dict[str, Any]:
        calls["patch"].append(kwargs)
        return patches_state if patches_state is not None else {"stock": False, "entries": []}

    monkeypatch.setattr(pipeline, "apply_patch_stage", fake_apply_patch_stage)

    def fake_build_source(**kwargs: Any) -> BuildOutcome:
        calls["build"].append(kwargs)
        return BuildOutcome(
            binary=root / "server",
            bin_dir=root,
            dist_dir=root / "dist",
            fingerprint="fp",
            state={"fingerprint": "fp"},
        )

    monkeypatch.setattr(pipeline, "build_source", fake_build_source)
    return calls


def test_run_pipeline_source_requires_git(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = _setup_repo(monkeypatch, tmp_path)
    _setup_source_mocks(monkeypatch, root, git=None)
    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("source", None))

    with pytest.raises(ToolError, match="Git is required for the source stage"):
        run_pipeline(
            PipelineOptions(work_dir=root / "work", dist_dir=root / "dist", stock=True),
            _RecordingConsole(),
        )


def test_run_pipeline_source_flow_and_state_reuse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = _setup_repo(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("source", None))
    calls = _setup_source_mocks(monkeypatch, root)

    options = PipelineOptions(
        work_dir=root / "work",
        dist_dir=root / "dist",
        force=False,
        llama_ref="pinned",
    )
    assert run_pipeline(options, _RecordingConsole()) == 0
    assert calls["patch"][0]["previous_state"] is None
    saved = json.loads((root / "work" / "state.json").read_text(encoding="utf-8"))
    assert saved["source"]["resolved_commit"] == "abc"
    assert saved["patches"]["stock"] is False
    assert saved["build"]["fingerprint"] == "fp"

    calls2 = _setup_source_mocks(monkeypatch, root, source_reused=True)
    previous_state = {
        "schema_version": 1,
        "source": {
            "kind": "remote",
            "repository": "repo",
            "requested_ref": "pinned",
            "ref": "pinned",
            "resolved_commit": "abc",
        },
        "patches": {"stock": False, "entries": [], "series_hash": "x"},
    }
    (root / "work" / "state.json").write_text(json.dumps(previous_state), encoding="utf-8")
    assert run_pipeline(options, _RecordingConsole()) == 0
    assert calls2["patch"][0]["previous_state"] == previous_state["patches"]

    changed_state = dict(previous_state)
    changed_state["source"] = {"kind": "remote", "resolved_commit": "other"}
    (root / "work" / "state.json").write_text(json.dumps(changed_state), encoding="utf-8")
    calls3 = _setup_source_mocks(monkeypatch, root, source_reused=True)
    assert run_pipeline(options, _RecordingConsole()) == 0
    assert calls3["patch"][0]["previous_state"] is None


@pytest.mark.parametrize("error", [PatchError("bad patch"), KeyboardInterrupt()])
def test_run_pipeline_patch_failure_invalidates_saved_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: BaseException,
) -> None:
    root = _setup_repo(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("source", None))
    calls = _setup_source_mocks(monkeypatch, root, source_reused=True)
    work_dir = root / "work"
    work_dir.mkdir(parents=True)
    (work_dir / "state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": {
                    "kind": "remote",
                    "repository": "repo",
                    "requested_ref": "pinned",
                    "ref": "pinned",
                    "resolved_commit": "abc",
                },
                "patches": {"stock": False, "entries": []},
            }
        ),
        encoding="utf-8",
    )

    def failing_patch_stage(**kwargs: Any) -> dict[str, Any]:
        calls["patch"].append(kwargs)
        raise error

    monkeypatch.setattr(pipeline, "apply_patch_stage", failing_patch_stage)

    with pytest.raises(type(error)):
        run_pipeline(
            PipelineOptions(work_dir=work_dir, dist_dir=root / "dist"),
            _RecordingConsole(),
        )
    saved = json.loads((work_dir / "state.json").read_text(encoding="utf-8"))
    assert saved["patches"] is None


def test_run_pipeline_patch_failure_logs_state_save_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = _setup_repo(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("source", None))
    _setup_source_mocks(monkeypatch, root, source_reused=True)
    work_dir = root / "work"
    work_dir.mkdir(parents=True)
    (work_dir / "state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": {
                    "kind": "remote",
                    "repository": "repo",
                    "requested_ref": "pinned",
                    "ref": "pinned",
                    "resolved_commit": "abc",
                },
                "patches": {"stock": False, "entries": []},
            }
        ),
        encoding="utf-8",
    )
    original_save = StateStore.save

    def fail_invalidation_save(self: StateStore, state: State) -> None:
        if state.patches is None and state.source is not None:
            raise StateError("disk full")
        original_save(self, state)

    monkeypatch.setattr(StateStore, "save", fail_invalidation_save)

    def failing_patch_stage(**kwargs: Any) -> dict[str, Any]:
        raise PatchError("patch broke")

    monkeypatch.setattr(pipeline, "apply_patch_stage", failing_patch_stage)

    with (
        caplog.at_level("WARNING", logger="glimmer_turbo_xt.pipeline"),
        pytest.raises(PatchError, match="patch broke"),
    ):
        run_pipeline(
            PipelineOptions(work_dir=work_dir, dist_dir=root / "dist"),
            _RecordingConsole(),
        )
    assert "could not invalidate saved patch state after failure" in caplog.text


def test_run_pipeline_models_and_run_launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = _setup_repo(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline, "_resolve_mode", lambda options, versions: ("source", None))
    calls = _setup_source_mocks(monkeypatch, root, patches_state={"stock": True, "entries": []})
    models_outcome = ModelsOutcome(
        target=root / "target.gguf",
        draft=root / "draft.gguf",
        target_sha256="a" * 64,
        draft_sha256="b" * 64,
        mmproj=root / "mmproj.gguf",
        mmproj_sha256="c" * 64,
        state={"mode": "named"},
    )
    model_calls: list[dict[str, Any]] = []

    def fake_ensure_models(**kwargs: Any) -> ModelsOutcome:
        model_calls.append(kwargs)
        return models_outcome

    monkeypatch.setattr(pipeline, "ensure_models", fake_ensure_models)
    launched: list[tuple[Any, tuple[str, ...]]] = []

    def fake_launch(target: Any, *, passthrough: tuple[str, ...] = ()) -> int:
        launched.append((target, passthrough))
        return 3

    monkeypatch.setattr(pipeline, "launch_server", fake_launch)

    result = run_pipeline(
        PipelineOptions(
            work_dir=root / "work",
            dist_dir=root / "dist",
            run=True,
            model_name=DEFAULT_MODEL_SET,
            passthrough=("--threads", "4"),
            stock=True,
        ),
        _RecordingConsole(),
    )

    assert result == 3
    assert model_calls[0]["run_requested"] is True
    assert len(calls["patch"]) == 1
    target, passthrough = launched[0]
    assert target.patched is False
    assert target.mmproj == models_outcome.mmproj
    assert passthrough == ("--threads", "4")
    saved = json.loads((root / "work" / "state.json").read_text(encoding="utf-8"))
    assert saved["models"]["mode"] == "named"
