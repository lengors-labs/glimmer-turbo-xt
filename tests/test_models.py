"""Tests for model resolution, validation, and reuse."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, override

import pytest

from glimmer_turbo_xt import models
from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.exceptions import (
    ConfigError,
    DownloadError,
    ModelError,
    UserInputError,
)
from glimmer_turbo_xt.manifests import (
    DEFAULT_MODEL_SET,
    LlamaCppPin,
    ModelFile,
    ModelSet,
    VersionsManifest,
    load_versions_manifest,
)
from glimmer_turbo_xt.models import (
    ModelsOutcome,
    ResolvedModelFile,
    default_model_set,
    ensure_models,
    model_file_url,
)

TARGET_BYTES = b"target-model"
DRAFT_BYTES = b"draft-model"
MMPROJ_BYTES = b"mmproj-model"
TARGET_SHA = hashlib.sha256(TARGET_BYTES).hexdigest()
DRAFT_SHA = hashlib.sha256(DRAFT_BYTES).hexdigest()
MMPROJ_SHA = hashlib.sha256(MMPROJ_BYTES).hexdigest()
REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _model_set(
    *,
    name: str = DEFAULT_MODEL_SET,
    target: ModelFile | None = None,
    draft: ModelFile | None = None,
    mmproj: ModelFile | None = None,
    repository: str = "meta-models/Muse-Glimmer",
    revision: str = "rev+1/2",
) -> ModelSet:
    files: dict[str, ModelFile] = {
        "target": target or ModelFile("target.gguf", TARGET_SHA),
        "draft": draft or ModelFile("draft.gguf", DRAFT_SHA),
    }
    if mmproj is not None:
        files["mmproj"] = mmproj
    return ModelSet(
        name=name,
        repository=repository,
        revision=revision,
        files=files,
    )


def _versions(*model_sets: ModelSet) -> VersionsManifest:
    if not model_sets:
        model_sets = (_model_set(),)
    return VersionsManifest(
        schema_version=1,
        llama_cpp=LlamaCppPin(repository="https://example.com/llama.cpp", commit="abc"),
        models={model_set.name: model_set for model_set in model_sets},
        releases=None,
    )


class _ConfirmConsole(Console):
    def __init__(
        self,
        *,
        answer: bool = True,
        error: BaseException | None = None,
    ) -> None:
        super().__init__(stdout=io.StringIO(), stderr=io.StringIO())
        self.answer = answer
        self.error = error
        self.questions: list[str] = []

    @override
    def confirm(
        self,
        question: str,
        *,
        default: bool = False,
        yes_accepts: bool | None = None,
    ) -> bool:
        self.questions.append(question)
        if self.error is not None:
            raise self.error
        return self.answer


def _call_ensure(
    versions: VersionsManifest,
    work_dir: Path,
    *,
    model_name: str | None = None,
    model_path: Path | None = None,
    draft_path: Path | None = None,
    models_dir: Path | None = None,
    with_mmproj: bool = False,
    run_requested: bool = False,
    force: bool = False,
    previous_state: dict[str, Any] | None = None,
    console: Console | None = None,
) -> ModelsOutcome | None:
    return ensure_models(
        work_dir=work_dir,
        versions=versions,
        model_name=model_name,
        model_path=model_path,
        draft_path=draft_path,
        models_dir=models_dir,
        with_mmproj=with_mmproj,
        run_requested=run_requested,
        force=force,
        previous_state=previous_state,
        console=console
        if console is not None
        else Console(assume_yes=True, no_input=True, stdout=io.StringIO(), stderr=io.StringIO()),
    )


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _install_fake_download(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    payloads = {
        "target.gguf": TARGET_BYTES,
        "draft.gguf": DRAFT_BYTES,
        "mmproj.gguf": MMPROJ_BYTES,
    }

    def fake_download(
        url: str,
        destination: Path,
        *,
        expected_sha256: str,
        description: str | None = None,
    ) -> Path:
        calls.append(
            {
                "url": url,
                "destination": destination,
                "expected_sha256": expected_sha256,
                "description": description,
            }
        )
        data = payloads[destination.name]
        destination.write_bytes(data)
        return destination

    monkeypatch.setattr(models, "download_file", fake_download)
    return calls


def test_model_file_url_quotes_components() -> None:
    model_set = _model_set(repository="org/model name", revision="rev+1/2")
    assert (
        model_file_url(model_set, "file name.gguf")
        == "https://huggingface.co/org/model%20name/resolve/rev%2B1%2F2/file%20name.gguf"
    )


def test_default_model_set_returns_configured_set() -> None:
    model_set = _model_set()
    assert default_model_set(_versions(model_set)) is model_set


@pytest.mark.parametrize(
    ("model_sets", "available"),
    [
        ((), r"\(none\)"),
        ((_model_set(name="other"),), "other"),
    ],
)
def test_default_model_set_missing_raises(
    model_sets: tuple[ModelSet, ...],
    available: str,
) -> None:
    versions = VersionsManifest(
        schema_version=1,
        llama_cpp=LlamaCppPin(repository="repo", commit="abc"),
        models={model_set.name: model_set for model_set in model_sets},
        releases=None,
    )

    with pytest.raises(ModelError, match=f"available model sets: {available}"):
        default_model_set(versions)


def test_resolved_model_file_to_state(tmp_path: Path) -> None:
    resolved = ResolvedModelFile(
        path=tmp_path / "target.gguf",
        sha256=TARGET_SHA,
        size=12,
        mtime_ns=34,
        filename="target.gguf",
    )
    assert resolved.to_state(source="cache") == {
        "path": str(tmp_path / "target.gguf"),
        "sha256": TARGET_SHA,
        "size": 12,
        "mtime_ns": 34,
        "filename": "target.gguf",
        "source": "cache",
    }


def test_previous_role_entry_checks_mode_model_set_and_type() -> None:
    entry = {"path": "/x"}
    assert models._previous_role_entry(None, mode="named", role="target") is None
    assert models._previous_role_entry({"mode": "explicit"}, mode="named", role="target") is None
    assert (
        models._previous_role_entry(
            {"mode": "named", "model_set": "other"},
            mode="named",
            role="target",
            model_set="chosen",
        )
        is None
    )
    assert (
        models._previous_role_entry(
            {"mode": "named", "model_set": "chosen", "target": "bad"},
            mode="named",
            role="target",
            model_set="chosen",
        )
        is None
    )
    assert (
        models._previous_role_entry(
            {"mode": "named", "model_set": "chosen", "target": entry},
            mode="named",
            role="target",
            model_set="chosen",
        )
        == entry
    )
    assert (
        models._previous_role_entry(
            {"mode": "explicit", "target": entry},
            mode="explicit",
            role="target",
        )
        == entry
    )


def test_resolve_existing_file_validates_and_caches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _write(tmp_path / "model.gguf", TARGET_BYTES)
    stat = path.stat()
    cached = {
        "path": str(path),
        "sha256": TARGET_SHA.upper(),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }

    def fail_hash(path: Path) -> str:
        raise AssertionError("should use cached hash")

    monkeypatch.setattr(models, "sha256_file", fail_hash)
    resolved = models._resolve_existing_file(
        path,
        expected_sha256=TARGET_SHA,
        previous_entry=cached,
        force=False,
        label="target",
    )
    assert resolved.sha256 == TARGET_SHA
    assert resolved.size == stat.st_size
    assert resolved.filename == "model.gguf"

    monkeypatch.undo()
    resolved_without_expected = models._resolve_existing_file(
        path,
        expected_sha256=None,
        previous_entry=cached,
        force=False,
        label="target",
    )
    assert resolved_without_expected.sha256 == TARGET_SHA

    resolved_forced = models._resolve_existing_file(
        path,
        expected_sha256=None,
        previous_entry=cached,
        force=True,
        label="target",
    )
    assert resolved_forced.sha256 == TARGET_SHA


@pytest.mark.parametrize(
    "previous_entry",
    [
        {},
        {"path": "/other", "sha256": TARGET_SHA, "size": len(TARGET_BYTES), "mtime_ns": 1},
        {"path": "__PATH__", "sha256": TARGET_SHA, "size": 999, "mtime_ns": 1},
        {"path": "__PATH__", "sha256": TARGET_SHA, "size": len(TARGET_BYTES), "mtime_ns": 1},
        {"path": "__PATH__", "sha256": 123, "size": len(TARGET_BYTES), "mtime_ns": 1},
    ],
)
def test_resolve_existing_file_rehashes_when_cache_miss(
    tmp_path: Path,
    previous_entry: dict[str, Any],
) -> None:
    path = _write(tmp_path / "model.gguf", TARGET_BYTES)
    stat = path.stat()
    entry = dict(previous_entry)
    if entry.get("path") == "__PATH__":
        entry["path"] = str(path)

    resolved = models._resolve_existing_file(
        path,
        expected_sha256=TARGET_SHA,
        previous_entry=entry,
        force=False,
        label="target",
    )

    assert resolved.sha256 == TARGET_SHA
    assert resolved.mtime_ns == stat.st_mtime_ns


def test_resolve_existing_file_rejects_missing_directory_and_hash_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "missing.gguf"
    with pytest.raises(ModelError, match="does not exist or is not a regular file"):
        models._resolve_existing_file(
            missing,
            expected_sha256=None,
            previous_entry=None,
            force=False,
            label="target",
        )

    directory = tmp_path / "dir.gguf"
    directory.mkdir()
    with pytest.raises(ModelError, match="does not exist or is not a regular file"):
        models._resolve_existing_file(
            directory,
            expected_sha256=None,
            previous_entry=None,
            force=False,
            label="target",
        )

    path = _write(tmp_path / "model.gguf", TARGET_BYTES)
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    original_stat = Path.stat

    def fail_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == path:
            raise OSError("stat failed")
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fail_stat)
    with pytest.raises(ModelError, match="could not inspect target file"):
        models._resolve_existing_file(
            path,
            expected_sha256=None,
            previous_entry=None,
            force=False,
            label="target",
        )

    monkeypatch.setattr(Path, "stat", original_stat)
    monkeypatch.setattr(Path, "is_file", lambda self: self == path)

    def fail_hash(path: Path) -> str:
        raise OSError("hash failed")

    monkeypatch.setattr(models, "sha256_file", fail_hash)
    with pytest.raises(ModelError, match="could not hash target file"):
        models._resolve_existing_file(
            path,
            expected_sha256=None,
            previous_entry=None,
            force=False,
            label="target",
        )

    monkeypatch.setattr(models, "sha256_file", lambda path: _sha(b"different"))
    with pytest.raises(ModelError, match="failed SHA-256 verification"):
        models._resolve_existing_file(
            path,
            expected_sha256=TARGET_SHA,
            previous_entry=None,
            force=False,
            label="target",
        )


def test_download_spec_downloads_and_reports_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_set = _model_set()
    spec = ModelFile("target.gguf", TARGET_SHA)
    calls = _install_fake_download(monkeypatch)

    resolved = models._download_spec(
        model_set=model_set,
        role="target",
        spec=spec,
        target_dir=tmp_path / "models",
    )

    assert resolved.path == tmp_path / "models" / "target.gguf"
    assert resolved.sha256 == TARGET_SHA
    assert resolved.size == len(TARGET_BYTES)
    assert resolved.filename == "target.gguf"
    assert calls[0]["expected_sha256"] == TARGET_SHA
    assert calls[0]["description"] == f"{DEFAULT_MODEL_SET}/target target.gguf"

    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    with pytest.raises(ModelError, match="could not create models directory"):
        models._download_spec(
            model_set=model_set,
            role="target",
            spec=spec,
            target_dir=blocker,
        )

    def fail_download(*args: object, **kwargs: object) -> Path:
        raise DownloadError("offline")

    monkeypatch.setattr(models, "download_file", fail_download)
    with pytest.raises(ModelError, match=r"failed to download target file target\.gguf"):
        models._download_spec(
            model_set=model_set,
            role="target",
            spec=spec,
            target_dir=tmp_path / "models2",
        )

    monkeypatch.setattr(models, "download_file", lambda *a, **k: tmp_path / "no-file")
    with pytest.raises(ModelError, match="downloaded target file is missing"):
        models._download_spec(
            model_set=model_set,
            role="target",
            spec=spec,
            target_dir=tmp_path / "models3",
        )


def test_ensure_named_file_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_set = _model_set()
    spec = ModelFile("target.gguf", TARGET_SHA)
    target_dir = tmp_path / "models"
    _write(target_dir / spec.filename, TARGET_BYTES)

    resolved = models._ensure_named_file(
        model_set=model_set,
        role="target",
        spec=spec,
        target_dir=target_dir,
        protect_existing=True,
        previous_entry=None,
        force=False,
    )
    assert resolved.sha256 == TARGET_SHA

    bad_dir = tmp_path / "bad"
    bad_file = _write(bad_dir / spec.filename, b"corrupt")
    with pytest.raises(ModelError, match="failed SHA-256 verification"):
        models._ensure_named_file(
            model_set=model_set,
            role="target",
            spec=spec,
            target_dir=bad_dir,
            protect_existing=True,
            previous_entry=None,
            force=False,
        )

    calls = _install_fake_download(monkeypatch)
    resolved = models._ensure_named_file(
        model_set=model_set,
        role="target",
        spec=spec,
        target_dir=bad_dir,
        protect_existing=False,
        previous_entry=None,
        force=False,
    )
    assert bad_file.exists()
    assert resolved.sha256 == TARGET_SHA
    assert calls

    empty_dir = tmp_path / "empty"
    with pytest.raises(ModelError, match="was not found in --models-dir"):
        models._ensure_named_file(
            model_set=model_set,
            role="target",
            spec=spec,
            target_dir=empty_dir,
            protect_existing=True,
            previous_entry=None,
            force=False,
        )

    unlink_calls: list[Path] = []
    original_unlink = Path.unlink

    def fail_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name == spec.filename:
            unlink_calls.append(self)
            raise OSError("busy")
        original_unlink(self, *args, **kwargs)

    bad_file2 = _write(tmp_path / "bad2" / spec.filename, b"corrupt")
    monkeypatch.setattr(Path, "unlink", fail_unlink)
    with pytest.raises(ModelError, match="could not remove invalid managed target file"):
        models._ensure_named_file(
            model_set=model_set,
            role="target",
            spec=spec,
            target_dir=bad_file2.parent,
            protect_existing=False,
            previous_entry=None,
            force=False,
        )
    assert unlink_calls == [bad_file2]


def test_entry_state_preserves_source_and_filename(tmp_path: Path) -> None:
    resolved = ResolvedModelFile(
        path=tmp_path / "file.gguf",
        sha256=TARGET_SHA,
        size=1,
        mtime_ns=2,
        filename="file.gguf",
    )

    state = models._entry_state(resolved, entry={"source": "custom"}, default_source="user")
    assert state["source"] == "custom"
    assert state["filename"] == "file.gguf"

    state = models._entry_state(
        resolved,
        entry={"source": "", "filename": "kept.gguf"},
        default_source="cache",
    )
    assert state["source"] == "cache"
    assert state["filename"] == "kept.gguf"

    state = models._entry_state(
        resolved,
        entry={"source": 123, "filename": 456},
        default_source="user",
    )
    assert state["source"] == "user"
    assert state["filename"] == "file.gguf"


def test_make_state_helpers(tmp_path: Path) -> None:
    target = ResolvedModelFile(tmp_path / "t", TARGET_SHA, 1, 2, "t").to_state(source="cache")
    draft = ResolvedModelFile(tmp_path / "d", DRAFT_SHA, 3, 4, "d").to_state(source="cache")
    mmproj = ResolvedModelFile(tmp_path / "m", MMPROJ_SHA, 5, 6, "m").to_state(source="cache")

    explicit = models._make_explicit_state(target, draft, resolved_at="fixed")
    assert explicit["mode"] == "explicit"
    assert explicit["model_set"] is None
    assert explicit["models_dir"] is None
    assert explicit["mmproj"] is None
    assert explicit["with_mmproj"] is False
    assert explicit["resolved_at"] == "fixed"
    assert isinstance(explicit["fingerprint"], str)
    assert explicit["fingerprint"] == models._make_explicit_state(target, draft)["fingerprint"]

    named = models._make_named_state(
        model_set="set",
        models_dir="/models",
        with_mmproj=True,
        target_state=target,
        draft_state=draft,
        mmproj_state=mmproj,
        resolved_at="fixed",
    )
    assert named["mode"] == "named"
    assert named["model_set"] == "set"
    assert named["models_dir"] == "/models"
    assert named["mmproj"] == mmproj
    assert named["with_mmproj"] is True
    assert named["resolved_at"] == "fixed"
    assert isinstance(named["fingerprint"], str)


def test_reuse_previous_models_explicit_success(tmp_path: Path) -> None:
    target = _write(tmp_path / "target.gguf", TARGET_BYTES)
    draft = _write(tmp_path / "draft.gguf", DRAFT_BYTES)
    tstat = target.stat()
    dstat = draft.stat()
    previous = {
        "mode": "explicit",
        "resolved_at": "fixed",
        "target": {
            "path": str(target),
            "sha256": TARGET_SHA,
            "size": tstat.st_size,
            "mtime_ns": tstat.st_mtime_ns,
            "filename": "custom-target.gguf",
        },
        "draft": {
            "path": str(draft),
            "sha256": DRAFT_SHA,
            "size": dstat.st_size,
            "mtime_ns": dstat.st_mtime_ns,
            "filename": "draft.gguf",
            "source": "user",
        },
    }

    outcome = models._reuse_previous_models(previous, force=False)

    assert outcome is not None
    assert outcome.target == target
    assert outcome.draft == draft
    assert outcome.target_sha256 == TARGET_SHA
    assert outcome.mmproj is None
    assert outcome.state["mode"] == "explicit"
    assert outcome.state["resolved_at"] == "fixed"
    assert outcome.state["target"]["filename"] == "custom-target.gguf"
    assert outcome.state["draft"]["source"] == "user"


@pytest.mark.parametrize(
    "previous",
    [
        None,
        {"mode": "other"},
        {"mode": "explicit"},
        {"mode": "explicit", "target": "bad", "draft": {}},
        {"mode": "explicit", "target": {"path": 1, "sha256": "x"}, "draft": {}},
        {
            "mode": "explicit",
            "target": {"path": "/missing", "sha256": TARGET_SHA},
            "draft": {"path": "/missing", "sha256": DRAFT_SHA},
        },
        {
            "mode": "named",
            "model_set": "",
            "target": {"path": "/missing", "sha256": TARGET_SHA},
            "draft": {"path": "/missing", "sha256": DRAFT_SHA},
        },
        {
            "mode": "named",
            "model_set": "set",
            "with_mmproj": True,
            "target": {"path": "/missing", "sha256": TARGET_SHA},
            "draft": {"path": "/missing", "sha256": DRAFT_SHA},
        },
        {
            "mode": "named",
            "model_set": "set",
            "target": {"path": "/missing", "sha256": TARGET_SHA},
            "draft": {"path": "/missing", "sha256": DRAFT_SHA},
            "mmproj": "bad",
        },
    ],
)
def test_reuse_previous_models_rejects_invalid_states(
    previous: dict[str, Any] | None,
) -> None:
    assert models._reuse_previous_models(previous, force=False) is None


def test_reuse_previous_models_named_with_mmproj(tmp_path: Path) -> None:
    target = _write(tmp_path / "target.gguf", TARGET_BYTES)
    draft = _write(tmp_path / "draft.gguf", DRAFT_BYTES)
    mmproj = _write(tmp_path / "mmproj.gguf", MMPROJ_BYTES)
    tstat, dstat, mstat = target.stat(), draft.stat(), mmproj.stat()
    previous = {
        "mode": "named",
        "model_set": "set",
        "models_dir": "/models",
        "with_mmproj": True,
        "resolved_at": 123,
        "target": {
            "path": str(target),
            "sha256": TARGET_SHA,
            "size": tstat.st_size,
            "mtime_ns": tstat.st_mtime_ns,
            "source": "cache",
            "filename": "target.gguf",
        },
        "draft": {
            "path": str(draft),
            "sha256": DRAFT_SHA,
            "size": dstat.st_size,
            "mtime_ns": dstat.st_mtime_ns,
            "source": "",
            "filename": "draft.gguf",
        },
        "mmproj": {
            "path": str(mmproj),
            "sha256": MMPROJ_SHA,
            "size": mstat.st_size,
            "mtime_ns": mstat.st_mtime_ns,
            "source": "models-dir",
            "filename": "mmproj.gguf",
        },
    }

    outcome = models._reuse_previous_models(previous, force=False)

    assert outcome is not None
    assert outcome.mmproj == mmproj
    assert outcome.mmproj_sha256 == MMPROJ_SHA
    assert outcome.state["mode"] == "named"
    assert outcome.state["model_set"] == "set"
    assert outcome.state["models_dir"] == "/models"
    assert outcome.state["with_mmproj"] is True
    assert outcome.state["mmproj"]["source"] == "models-dir"
    assert outcome.state["draft"]["source"] == "cache"
    assert outcome.state["resolved_at"] is not None


def test_reuse_previous_models_named_requires_mmproj_when_flag_set(tmp_path: Path) -> None:
    target = _write(tmp_path / "target.gguf", TARGET_BYTES)
    draft = _write(tmp_path / "draft.gguf", DRAFT_BYTES)
    tstat, dstat = target.stat(), draft.stat()
    previous = {
        "mode": "named",
        "model_set": "set",
        "with_mmproj": True,
        "target": {
            "path": str(target),
            "sha256": TARGET_SHA,
            "size": tstat.st_size,
            "mtime_ns": tstat.st_mtime_ns,
        },
        "draft": {
            "path": str(draft),
            "sha256": DRAFT_SHA,
            "size": dstat.st_size,
            "mtime_ns": dstat.st_mtime_ns,
        },
    }

    assert models._reuse_previous_models(previous, force=False) is None


def test_reuse_cached_default_models(tmp_path: Path) -> None:
    versions = _versions()
    work_dir = tmp_path / "work"
    models_dir = work_dir / "models"
    _write(models_dir / "target.gguf", TARGET_BYTES)
    _write(models_dir / "draft.gguf", DRAFT_BYTES)

    cached = models._reuse_cached_default_models(
        versions=versions,
        work_dir=work_dir,
        force=False,
        previous_state=None,
    )

    assert cached is not None
    assert cached.target == (models_dir / "target.gguf").resolve()
    assert cached.draft == (models_dir / "draft.gguf").resolve()
    assert cached.state["mode"] == "named"
    assert cached.state["model_set"] == DEFAULT_MODEL_SET
    assert cached.state["models_dir"] == str(models_dir.resolve())
    assert cached.state["target"]["source"] == "cache"

    previous = {
        "mode": "named",
        "model_set": DEFAULT_MODEL_SET,
        "target": cached.state["target"],
        "draft": cached.state["draft"],
    }
    cached_with_previous = models._reuse_cached_default_models(
        versions=versions,
        work_dir=work_dir,
        force=False,
        previous_state=previous,
    )
    assert cached_with_previous is not None

    (models_dir / "draft.gguf").unlink()
    assert (
        models._reuse_cached_default_models(
            versions=versions,
            work_dir=work_dir,
            force=False,
            previous_state=None,
        )
        is None
    )

    _write(models_dir / "draft.gguf", b"corrupt")
    assert (
        models._reuse_cached_default_models(
            versions=versions,
            work_dir=work_dir,
            force=False,
            previous_state=None,
        )
        is None
    )


def test_ensure_models_explicit_validation_and_success(tmp_path: Path) -> None:
    versions = _versions()
    work_dir = tmp_path / "work"
    target = _write(tmp_path / "target.gguf", TARGET_BYTES)
    draft = _write(tmp_path / "draft.gguf", DRAFT_BYTES)

    with pytest.raises(ConfigError, match="must be provided together"):
        _call_ensure(versions, work_dir, model_path=target)
    with pytest.raises(ConfigError, match="must be provided together"):
        _call_ensure(versions, work_dir, draft_path=draft)
    with pytest.raises(ConfigError, match="cannot be combined with --model or --models-dir"):
        _call_ensure(
            versions,
            work_dir,
            model_path=target,
            draft_path=draft,
            model_name=DEFAULT_MODEL_SET,
        )
    with pytest.raises(ConfigError, match="cannot be combined with --model or --models-dir"):
        _call_ensure(
            versions,
            work_dir,
            model_path=target,
            draft_path=draft,
            models_dir=tmp_path,
        )
    with pytest.raises(ModelError, match="--with-mmproj requires a named model set"):
        _call_ensure(
            versions,
            work_dir,
            model_path=target,
            draft_path=draft,
            with_mmproj=True,
        )

    outcome = _call_ensure(
        versions,
        work_dir,
        model_path=target,
        draft_path=draft,
    )

    assert outcome is not None
    assert outcome.target == target.resolve()
    assert outcome.draft == draft.resolve()
    assert outcome.target_sha256 == TARGET_SHA
    assert outcome.draft_sha256 == DRAFT_SHA
    assert outcome.mmproj is None
    assert outcome.state["mode"] == "explicit"
    assert outcome.state["target"]["source"] == "user"
    assert outcome.state["draft"]["source"] == "user"

    previous = outcome.state
    with pytest.raises(ModelError, match="target model file does not exist"):
        _call_ensure(
            versions,
            work_dir,
            model_path=tmp_path / "missing.gguf",
            draft_path=draft,
            previous_state=previous,
        )
    target.write_bytes(b"changed")
    with pytest.raises(ModelError, match="draft model file does not exist"):
        _call_ensure(
            versions,
            work_dir,
            model_path=target,
            draft_path=tmp_path / "missing-draft.gguf",
            previous_state=previous,
        )


def test_ensure_models_returns_none_without_choice_or_run(tmp_path: Path) -> None:
    assert _call_ensure(_versions(), tmp_path / "work") is None


def test_ensure_models_run_reuses_previous_state(tmp_path: Path) -> None:
    target = _write(tmp_path / "target.gguf", TARGET_BYTES)
    draft = _write(tmp_path / "draft.gguf", DRAFT_BYTES)
    tstat, dstat = target.stat(), draft.stat()
    previous = {
        "mode": "explicit",
        "target": {
            "path": str(target),
            "sha256": TARGET_SHA,
            "size": tstat.st_size,
            "mtime_ns": tstat.st_mtime_ns,
        },
        "draft": {
            "path": str(draft),
            "sha256": DRAFT_SHA,
            "size": dstat.st_size,
            "mtime_ns": dstat.st_mtime_ns,
        },
    }

    outcome = _call_ensure(
        _versions(),
        tmp_path / "work",
        run_requested=True,
        previous_state=previous,
    )

    assert outcome is not None
    assert outcome.target == target
    assert outcome.state["mode"] == "explicit"


def test_ensure_models_run_reuses_default_cache(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    models_dir = work_dir / "models"
    _write(models_dir / "target.gguf", TARGET_BYTES)
    _write(models_dir / "draft.gguf", DRAFT_BYTES)

    outcome = _call_ensure(_versions(), work_dir, run_requested=True)

    assert outcome is not None
    assert outcome.target == (models_dir / "target.gguf").resolve()
    assert outcome.state["mode"] == "named"


def test_ensure_models_run_prompts_and_downloads_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _install_fake_download(monkeypatch)
    console = _ConfirmConsole(answer=True)

    outcome = _call_ensure(
        _versions(),
        tmp_path / "work",
        run_requested=True,
        console=console,
    )

    assert len(console.questions) == 1
    assert outcome is not None
    assert outcome.target.read_bytes() == TARGET_BYTES
    assert outcome.draft.read_bytes() == DRAFT_BYTES
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("console", "match"),
    [
        (_ConfirmConsole(error=UserInputError("no tty")), "prompting is unavailable"),
        (_ConfirmConsole(answer=False), "No model files were selected"),
    ],
)
def test_ensure_models_run_prompt_errors(
    console: _ConfirmConsole,
    match: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(UserInputError, match=match):
        _call_ensure(
            _versions(),
            tmp_path / "work",
            run_requested=True,
            console=console,
        )


def test_ensure_models_named_validation_errors(tmp_path: Path) -> None:
    versions = _versions(_model_set())
    work_dir = tmp_path / "work"

    with pytest.raises(ModelError, match="unknown model set 'missing'"):
        _call_ensure(versions, work_dir, model_name="missing")

    with pytest.raises(ModelError, match="does not pin an 'mmproj' file"):
        _call_ensure(versions, work_dir, model_name=DEFAULT_MODEL_SET, with_mmproj=True)

    no_default = _versions(_model_set(name="other"))
    with pytest.raises(ModelError, match="default model set"):
        _call_ensure(no_default, work_dir, models_dir=tmp_path)
    with pytest.raises(ModelError, match="default model set"):
        _call_ensure(no_default, work_dir, with_mmproj=True)


def test_ensure_models_models_dir_validates_and_uses_existing_files(tmp_path: Path) -> None:
    versions = _versions(_model_set())
    models_dir = tmp_path / "models"
    _write(models_dir / "target.gguf", TARGET_BYTES)
    _write(models_dir / "draft.gguf", DRAFT_BYTES)

    outcome = _call_ensure(
        versions,
        tmp_path / "work",
        model_name=DEFAULT_MODEL_SET,
        models_dir=models_dir,
    )

    assert outcome is not None
    assert outcome.target == (models_dir / "target.gguf").resolve()
    assert outcome.state["mode"] == "named"
    assert outcome.state["models_dir"] == str(models_dir.resolve())
    assert outcome.state["target"]["source"] == "models-dir"
    assert outcome.state["draft"]["source"] == "models-dir"

    with pytest.raises(ModelError, match="was not found in --models-dir"):
        _call_ensure(
            versions,
            tmp_path / "work",
            model_name=DEFAULT_MODEL_SET,
            models_dir=tmp_path / "empty",
        )

    _write(models_dir / "draft.gguf", b"corrupt")
    with pytest.raises(ModelError, match="failed SHA-256 verification"):
        _call_ensure(
            versions,
            tmp_path / "work",
            model_name=DEFAULT_MODEL_SET,
            models_dir=models_dir,
        )


def test_ensure_models_models_dir_default_set_and_previous_entries(tmp_path: Path) -> None:
    versions = _versions(_model_set())
    models_dir = tmp_path / "models"
    target = _write(models_dir / "target.gguf", TARGET_BYTES)
    draft = _write(models_dir / "draft.gguf", DRAFT_BYTES)
    tstat, dstat = target.stat(), draft.stat()
    previous = {
        "mode": "named",
        "model_set": DEFAULT_MODEL_SET,
        "target": {
            "path": str(target),
            "sha256": TARGET_SHA,
            "size": tstat.st_size,
            "mtime_ns": tstat.st_mtime_ns,
            "source": "models-dir",
        },
        "draft": {
            "path": str(draft),
            "sha256": DRAFT_SHA,
            "size": dstat.st_size,
            "mtime_ns": dstat.st_mtime_ns,
            "source": "models-dir",
        },
    }

    outcome = _call_ensure(
        versions,
        tmp_path / "work",
        models_dir=models_dir,
        previous_state=previous,
    )

    assert outcome is not None
    assert outcome.target == target.resolve()


def test_repository_models_default_and_gsq_rco_mmproj_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    versions = load_versions_manifest(REPO_ROOT)
    default = default_model_set(versions)
    assert default.name == DEFAULT_MODEL_SET
    assert default.target.filename == "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

    name = "muse-glimmer-1.5-gsq-rco-iq3-xxs"
    gsq = versions.models[name]
    assert gsq.mmproj is not None

    calls: list[dict[str, object]] = []

    def fake_download(
        url: str,
        destination: Path,
        *,
        expected_sha256: str,
        description: str | None = None,
    ) -> Path:
        calls.append(
            {
                "url": url,
                "destination": destination,
                "expected_sha256": expected_sha256,
                "description": description,
            }
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"fake-model-download")
        return destination

    monkeypatch.setattr(models, "download_file", fake_download)
    outcome = _call_ensure(
        versions,
        tmp_path / "work-with-mmproj",
        model_name=name,
        with_mmproj=True,
    )

    assert outcome is not None
    assert outcome.target.name == gsq.target.filename
    assert outcome.draft.name == gsq.draft.filename
    assert outcome.mmproj is not None
    assert outcome.mmproj.name == gsq.mmproj.filename
    assert outcome.target_sha256 == gsq.target.sha256
    assert outcome.draft_sha256 == gsq.draft.sha256
    assert outcome.mmproj_sha256 == gsq.mmproj.sha256
    assert outcome.state["model_set"] == name
    assert outcome.state["with_mmproj"] is True
    assert len(calls) == 3
    assert {call["url"] for call in calls} == {
        model_file_url(gsq, gsq.target.filename),
        model_file_url(gsq, gsq.draft.filename),
        model_file_url(gsq, gsq.mmproj.filename),
    }
    assert all(call["description"] for call in calls)

    text_calls: list[dict[str, object]] = []

    def fake_text_download(
        url: str,
        destination: Path,
        *,
        expected_sha256: str,
        description: str | None = None,
    ) -> Path:
        text_calls.append({"url": url, "expected_sha256": expected_sha256})
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"fake-text-download")
        return destination

    monkeypatch.setattr(models, "download_file", fake_text_download)
    text_only = _call_ensure(
        versions,
        tmp_path / "work-text-only",
        model_name=name,
    )

    assert text_only is not None
    assert text_only.mmproj is None
    assert text_only.mmproj_sha256 is None
    assert len(text_calls) == 2
    assert all(gsq.mmproj.filename not in str(call["url"]) for call in text_calls)


def test_ensure_models_with_mmproj_downloads_all_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    versions = _versions(_model_set(mmproj=ModelFile("mmproj.gguf", MMPROJ_SHA)))
    calls = _install_fake_download(monkeypatch)
    work_dir = tmp_path / "work"

    outcome = _call_ensure(
        versions,
        work_dir,
        model_name=DEFAULT_MODEL_SET,
        with_mmproj=True,
    )

    assert outcome is not None
    assert outcome.mmproj is not None
    assert outcome.mmproj.read_bytes() == MMPROJ_BYTES
    assert outcome.mmproj_sha256 == MMPROJ_SHA
    assert outcome.state["with_mmproj"] is True
    assert outcome.state["mmproj"]["source"] == "cache"
    assert len(calls) == 3
    assert outcome.target == (work_dir / "models" / "target.gguf").resolve()


def test_ensure_models_with_mmproj_models_dir(tmp_path: Path) -> None:
    versions = _versions(_model_set(mmproj=ModelFile("mmproj.gguf", MMPROJ_SHA)))
    models_dir = tmp_path / "models"
    _write(models_dir / "target.gguf", TARGET_BYTES)
    _write(models_dir / "draft.gguf", DRAFT_BYTES)
    _write(models_dir / "mmproj.gguf", MMPROJ_BYTES)

    outcome = _call_ensure(
        versions,
        tmp_path / "work",
        model_name=DEFAULT_MODEL_SET,
        models_dir=models_dir,
        with_mmproj=True,
    )

    assert outcome is not None
    assert outcome.mmproj == (models_dir / "mmproj.gguf").resolve()
    assert outcome.state["mmproj"]["source"] == "models-dir"
