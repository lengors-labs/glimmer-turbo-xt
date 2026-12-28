"""Model set resolution, validation, and resumable downloads."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.download import download_file
from glimmer_turbo_xt.exceptions import ConfigError, DownloadError, ModelError, UserInputError
from glimmer_turbo_xt.hashing import sha256_file, sha256_json
from glimmer_turbo_xt.manifests import (
    DEFAULT_MODEL_SET,
    ModelFile,
    ModelSet,
    VersionsManifest,
)
from glimmer_turbo_xt.state import utc_now_iso

__all__ = [
    "ModelsOutcome",
    "ResolvedModelFile",
    "default_model_set",
    "ensure_models",
    "model_file_url",
]

logger = logging.getLogger(__name__)

_HF_BASE_URL = "https://huggingface.co"


@dataclass(frozen=True, slots=True)
class ResolvedModelFile:
    """A validated local model file."""

    path: Path
    sha256: str
    size: int
    mtime_ns: int
    filename: str | None

    def to_state(self, *, source: str) -> dict[str, Any]:
        """Return the state entry for this file.

        Args:
            source: Origin label such as ``user``, ``cache``, or ``models-dir``.

        Returns:
            JSON-compatible state dictionary.
        """
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "size": self.size,
            "mtime_ns": self.mtime_ns,
            "filename": self.filename,
            "source": source,
        }


@dataclass(frozen=True, slots=True)
class ModelsOutcome:
    """Resolved target, draft, and optional mmproj paths."""

    target: Path
    draft: Path
    target_sha256: str
    draft_sha256: str
    mmproj: Path | None
    mmproj_sha256: str | None
    state: dict[str, Any]


def model_file_url(model_set: ModelSet, filename: str) -> str:
    """Build the Hugging Face URL for a pinned model file.

    Args:
        model_set: Model set metadata.
        filename: File name to resolve.

    Returns:
        HTTPS URL of the form
        ``https://huggingface.co/<repository>/resolve/<revision>/<filename>``.
    """
    repository = quote(model_set.repository, safe="/")
    revision = quote(model_set.revision, safe="")
    name = quote(filename, safe="")
    return f"{_HF_BASE_URL}/{repository}/resolve/{revision}/{name}"


def default_model_set(versions: VersionsManifest) -> ModelSet:
    """Return the default named model set.

    Args:
        versions: Parsed versions manifest.

    Returns:
        The ``muse-glimmer-1.5-int4`` model set.

    Raises:
        ModelError: If the default set is not defined in the manifest.
    """
    model_set = versions.models.get(DEFAULT_MODEL_SET)
    if model_set is None:
        available = ", ".join(sorted(versions.models)) or "(none)"
        raise ModelError(
            f"default model set {DEFAULT_MODEL_SET!r} is not defined in versions.json; "
            f"pass --model NAME; available model sets: {available}"
        )
    return model_set


def _previous_role_entry(
    previous_state: dict[str, Any] | None,
    *,
    mode: str,
    role: str,
    model_set: str | None = None,
) -> dict[str, Any] | None:
    if previous_state is None or previous_state.get("mode") != mode:
        return None
    if model_set is not None and previous_state.get("model_set") != model_set:
        return None
    entry = previous_state.get(role)
    return entry if isinstance(entry, dict) else None


def _resolve_existing_file(
    path: Path,
    *,
    expected_sha256: str | None,
    previous_entry: dict[str, Any] | None,
    force: bool,
    label: str,
) -> ResolvedModelFile:
    if not path.is_file():
        raise ModelError(f"{label} file does not exist or is not a regular file: {path}")
    try:
        file_stat = path.stat()
    except OSError as exc:
        raise ModelError(f"could not inspect {label} file {path}: {exc}") from exc
    size = file_stat.st_size
    mtime_ns = file_stat.st_mtime_ns

    if not force and previous_entry is not None:
        cached_path = previous_entry.get("path")
        cached_size = previous_entry.get("size")
        cached_mtime = previous_entry.get("mtime_ns")
        cached_sha = previous_entry.get("sha256")
        if (
            cached_path == str(path)
            and cached_size == size
            and cached_mtime == mtime_ns
            and isinstance(cached_sha, str)
            and (expected_sha256 is None or cached_sha.lower() == expected_sha256.lower())
        ):
            return ResolvedModelFile(
                path=path,
                sha256=cached_sha.lower(),
                size=size,
                mtime_ns=mtime_ns,
                filename=path.name,
            )

    try:
        actual = sha256_file(path)
    except OSError as exc:
        raise ModelError(f"could not hash {label} file {path}: {exc}") from exc
    if expected_sha256 is not None and actual.lower() != expected_sha256.lower():
        raise ModelError(
            f"{label} file {path} failed SHA-256 verification: expected "
            f"{expected_sha256.lower()}, got {actual}"
        )
    return ResolvedModelFile(
        path=path,
        sha256=actual.lower(),
        size=size,
        mtime_ns=mtime_ns,
        filename=path.name,
    )


def _download_spec(
    *,
    model_set: ModelSet,
    role: str,
    spec: ModelFile,
    target_dir: Path,
) -> ResolvedModelFile:
    destination = target_dir / spec.filename
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ModelError(f"could not create models directory {target_dir}: {exc}") from exc
    url = model_file_url(model_set, spec.filename)
    try:
        download_file(
            url,
            destination,
            expected_sha256=spec.sha256,
            description=f"{model_set.name}/{role} {spec.filename}",
        )
    except DownloadError as exc:
        raise ModelError(
            f"failed to download {role} file {spec.filename} for model set "
            f"{model_set.name!r}: {exc}"
        ) from exc
    try:
        file_stat = destination.stat()
    except OSError as exc:
        raise ModelError(f"downloaded {role} file is missing: {destination}: {exc}") from exc
    return ResolvedModelFile(
        path=destination,
        sha256=spec.sha256.lower(),
        size=file_stat.st_size,
        mtime_ns=file_stat.st_mtime_ns,
        filename=spec.filename,
    )


def _ensure_named_file(
    *,
    model_set: ModelSet,
    role: str,
    spec: ModelFile,
    target_dir: Path,
    protect_existing: bool,
    previous_entry: dict[str, Any] | None,
    force: bool,
) -> ResolvedModelFile:
    destination = target_dir / spec.filename
    if destination.exists():
        try:
            return _resolve_existing_file(
                destination,
                expected_sha256=spec.sha256,
                previous_entry=previous_entry,
                force=force,
                label=role,
            )
        except ModelError:
            if protect_existing:
                raise
            logger.warning(
                "existing managed %s file %s failed validation; downloading it again",
                role,
                destination,
            )
            try:
                destination.unlink()
            except OSError as exc:
                raise ModelError(
                    f"could not remove invalid managed {role} file {destination}: {exc}"
                ) from exc
    if protect_existing:
        raise ModelError(
            f"{role} file {destination} was not found in --models-dir {target_dir}; "
            f"place {spec.filename} there or omit --models-dir to download the named model set"
        )
    return _download_spec(model_set=model_set, role=role, spec=spec, target_dir=target_dir)


def _explicit_state_entry(resolved: ResolvedModelFile) -> dict[str, Any]:
    return resolved.to_state(source="user")


def _make_explicit_state(
    target_state: dict[str, Any],
    draft_state: dict[str, Any],
    *,
    resolved_at: str | None = None,
) -> dict[str, Any]:
    return {
        "mode": "explicit",
        "model_set": None,
        "models_dir": None,
        "target": target_state,
        "draft": draft_state,
        "mmproj": None,
        "with_mmproj": False,
        "fingerprint": sha256_json(
            {
                "mode": "explicit",
                "target": target_state,
                "draft": draft_state,
                "mmproj": None,
            }
        ),
        "resolved_at": resolved_at if resolved_at is not None else utc_now_iso(),
    }


def _make_named_state(
    *,
    model_set: str,
    models_dir: str,
    with_mmproj: bool,
    target_state: dict[str, Any],
    draft_state: dict[str, Any],
    mmproj_state: dict[str, Any] | None,
    resolved_at: str | None = None,
) -> dict[str, Any]:
    return {
        "mode": "named",
        "model_set": model_set,
        "models_dir": models_dir,
        "target": target_state,
        "draft": draft_state,
        "mmproj": mmproj_state,
        "with_mmproj": with_mmproj,
        "fingerprint": sha256_json(
            {
                "mode": "named",
                "model_set": model_set,
                "target": target_state,
                "draft": draft_state,
                "mmproj": mmproj_state,
            }
        ),
        "resolved_at": resolved_at if resolved_at is not None else utc_now_iso(),
    }


def _entry_state(
    resolved: ResolvedModelFile,
    *,
    entry: dict[str, Any],
    default_source: str,
) -> dict[str, Any]:
    source_value = entry.get("source")
    source = source_value if isinstance(source_value, str) and source_value else default_source
    state_entry = resolved.to_state(source=source)
    filename_value = entry.get("filename")
    if isinstance(filename_value, str):
        state_entry["filename"] = filename_value
    return state_entry


def _reuse_previous_models(
    previous_state: dict[str, Any] | None,
    *,
    force: bool,
) -> ModelsOutcome | None:
    if previous_state is None:
        return None
    mode = previous_state.get("mode")
    if mode not in {"explicit", "named"}:
        return None
    default_source = "user" if mode == "explicit" else "cache"
    resolved_entries: dict[str, ResolvedModelFile] = {}
    state_entries: dict[str, dict[str, Any]] = {}
    for role in ("target", "draft", "mmproj"):
        raw_entry = previous_state.get(role)
        if raw_entry is None:
            if role == "mmproj":
                continue
            return None
        if not isinstance(raw_entry, dict):
            return None
        path_value = raw_entry.get("path")
        sha_value = raw_entry.get("sha256")
        if not isinstance(path_value, str) or not isinstance(sha_value, str):
            return None
        try:
            resolved = _resolve_existing_file(
                Path(path_value),
                expected_sha256=sha_value,
                previous_entry=raw_entry,
                force=force,
                label=role,
            )
        except ModelError:
            return None
        resolved_entries[role] = resolved
        state_entries[role] = _entry_state(
            resolved,
            entry=raw_entry,
            default_source=default_source,
        )

    target_resolved = resolved_entries.get("target")
    draft_resolved = resolved_entries.get("draft")
    target_state = state_entries.get("target")
    draft_state = state_entries.get("draft")
    if (
        target_resolved is None
        or draft_resolved is None
        or target_state is None
        or draft_state is None
    ):
        return None
    mmproj_resolved = resolved_entries.get("mmproj")
    mmproj_state = state_entries.get("mmproj")
    resolved_at_value = previous_state.get("resolved_at")
    resolved_at = resolved_at_value if isinstance(resolved_at_value, str) else None

    if mode == "explicit":
        state = _make_explicit_state(
            target_state,
            draft_state,
            resolved_at=resolved_at,
        )
        return ModelsOutcome(
            target=target_resolved.path,
            draft=draft_resolved.path,
            target_sha256=target_resolved.sha256,
            draft_sha256=draft_resolved.sha256,
            mmproj=None,
            mmproj_sha256=None,
            state=state,
        )

    model_set_value = previous_state.get("model_set")
    if not isinstance(model_set_value, str) or not model_set_value:
        return None
    models_dir_value = previous_state.get("models_dir")
    models_dir = models_dir_value if isinstance(models_dir_value, str) else ""
    with_mmproj_value = previous_state.get("with_mmproj")
    with_mmproj = bool(with_mmproj_value) if isinstance(with_mmproj_value, bool) else False
    if with_mmproj and mmproj_resolved is None:
        return None
    state = _make_named_state(
        model_set=model_set_value,
        models_dir=models_dir,
        with_mmproj=with_mmproj,
        target_state=target_state,
        draft_state=draft_state,
        mmproj_state=mmproj_state,
        resolved_at=resolved_at,
    )
    return ModelsOutcome(
        target=target_resolved.path,
        draft=draft_resolved.path,
        target_sha256=target_resolved.sha256,
        draft_sha256=draft_resolved.sha256,
        mmproj=mmproj_resolved.path if mmproj_resolved is not None else None,
        mmproj_sha256=mmproj_resolved.sha256 if mmproj_resolved is not None else None,
        state=state,
    )


def _reuse_cached_default_models(
    *,
    versions: VersionsManifest,
    work_dir: Path,
    force: bool,
    previous_state: dict[str, Any] | None,
) -> ModelsOutcome | None:
    chosen = default_model_set(versions)
    target_dir = (work_dir / "models").resolve()
    previous_named = (
        previous_state
        if previous_state is not None
        and previous_state.get("mode") == "named"
        and previous_state.get("model_set") == chosen.name
        else None
    )
    resolved_entries: dict[str, ResolvedModelFile] = {}
    state_entries: dict[str, dict[str, Any]] = {}
    for role, spec in (("target", chosen.target), ("draft", chosen.draft)):
        destination = target_dir / spec.filename
        if not destination.is_file():
            return None
        raw_entry = previous_named.get(role) if previous_named is not None else None
        previous_entry = raw_entry if isinstance(raw_entry, dict) else None
        try:
            resolved = _resolve_existing_file(
                destination,
                expected_sha256=spec.sha256,
                previous_entry=previous_entry,
                force=force,
                label=role,
            )
        except ModelError:
            return None
        resolved_entries[role] = resolved
        state_entries[role] = resolved.to_state(source="cache")

    target_resolved = resolved_entries.get("target")
    draft_resolved = resolved_entries.get("draft")
    target_state = state_entries.get("target")
    draft_state = state_entries.get("draft")
    if (
        target_resolved is None
        or draft_resolved is None
        or target_state is None
        or draft_state is None
    ):
        return None
    state = _make_named_state(
        model_set=chosen.name,
        models_dir=str(target_dir),
        with_mmproj=False,
        target_state=target_state,
        draft_state=draft_state,
        mmproj_state=None,
    )
    return ModelsOutcome(
        target=target_resolved.path,
        draft=draft_resolved.path,
        target_sha256=target_resolved.sha256,
        draft_sha256=draft_resolved.sha256,
        mmproj=None,
        mmproj_sha256=None,
        state=state,
    )


def ensure_models(
    *,
    work_dir: Path,
    versions: VersionsManifest,
    model_name: str | None,
    model_path: Path | None,
    draft_path: Path | None,
    models_dir: Path | None,
    with_mmproj: bool,
    run_requested: bool,
    force: bool,
    previous_state: dict[str, Any] | None,
    console: Console,
) -> ModelsOutcome | None:
    """Resolve, validate, and optionally download model files.

    Args:
        work_dir: Managed work directory.
        versions: Parsed versions manifest.
        model_name: Named model set from ``--model``, if supplied.
        model_path: Explicit target model path.
        draft_path: Explicit draft model path.
        models_dir: Directory containing existing named model files; missing files
            are reported instead of downloaded into the user directory.
        with_mmproj: Include the named set's mmproj file.
        run_requested: Whether ``--run`` was requested.
        force: Recompute hashes even when cached state matches.
        previous_state: Previous ``state.models`` dictionary.
        console: Console used for interactive prompts.

    Returns:
        Resolved model outcome, or ``None`` when no model stage work was
        requested and ``--run`` is not set.

    Raises:
        ConfigError: If incompatible model flags are combined.
        ModelError: If model files are missing, invalid, or a named set is unknown.
        UserInputError: If model choices are required but unavailable.
    """
    has_explicit = model_path is not None or draft_path is not None

    if has_explicit:
        if model_path is None or draft_path is None:
            raise ConfigError("--model-path and --draft-path must be provided together")
        if model_name is not None or models_dir is not None:
            raise ConfigError(
                "--model-path/--draft-path cannot be combined with --model or --models-dir"
            )
        if with_mmproj:
            raise ModelError(
                "--with-mmproj requires a named model set that pins an mmproj file; "
                "it cannot be used with explicit model paths"
            )
        target = model_path.expanduser().resolve()
        draft = draft_path.expanduser().resolve()
        target_entry = _previous_role_entry(previous_state, mode="explicit", role="target")
        draft_entry = _previous_role_entry(previous_state, mode="explicit", role="draft")
        target_resolved = _resolve_existing_file(
            target,
            expected_sha256=None,
            previous_entry=target_entry,
            force=force,
            label="target model",
        )
        draft_resolved = _resolve_existing_file(
            draft,
            expected_sha256=None,
            previous_entry=draft_entry,
            force=force,
            label="draft model",
        )
        target_state = _explicit_state_entry(target_resolved)
        draft_state = _explicit_state_entry(draft_resolved)
        state: dict[str, Any] = _make_explicit_state(target_state, draft_state)
        return ModelsOutcome(
            target=target_resolved.path,
            draft=draft_resolved.path,
            target_sha256=target_resolved.sha256,
            draft_sha256=draft_resolved.sha256,
            mmproj=None,
            mmproj_sha256=None,
            state=state,
        )

    has_named_choice = model_name is not None or models_dir is not None or with_mmproj
    if not has_named_choice:
        if not run_requested:
            return None
        reused = _reuse_previous_models(previous_state, force=force)
        if reused is not None:
            logger.info(
                "reusing validated model files from state: target=%s draft=%s",
                reused.target,
                reused.draft,
            )
            return reused
        cached = _reuse_cached_default_models(
            versions=versions,
            work_dir=work_dir,
            force=force,
            previous_state=previous_state,
        )
        if cached is not None:
            logger.info(
                "reusing validated default model files from cache: target=%s draft=%s",
                cached.target,
                cached.draft,
            )
            return cached
        chosen = default_model_set(versions)
        question = (
            f"No model files were provided. Download the default model set "
            f"'{chosen.name}' ({chosen.target.filename} + {chosen.draft.filename})?"
        )
        try:
            confirmed = console.confirm(question, default=True)
        except UserInputError as exc:
            raise UserInputError(
                "No model files were provided for --run and prompting is unavailable; "
                "pass --model NAME, --models-dir DIR, --model-path/--draft-path, or --yes "
                "to download the default model set."
            ) from exc
        if not confirmed:
            raise UserInputError(
                "No model files were selected; pass --model NAME, --models-dir DIR, "
                "or --model-path/--draft-path and re-run."
            )
        selected_name = chosen.name
        selected_set = chosen
    else:
        if model_name is not None:
            selected_name = model_name
            selected_set_opt = versions.models.get(selected_name)
            if selected_set_opt is None:
                available = ", ".join(sorted(versions.models)) or "(none)"
                raise ModelError(
                    f"unknown model set {selected_name!r}; available model sets: {available}"
                )
            selected_set = selected_set_opt
        else:
            selected_set = default_model_set(versions)
            selected_name = selected_set.name

    if with_mmproj and selected_set.mmproj is None:
        raise ModelError(
            f"model set {selected_name!r} does not pin an 'mmproj' file in versions.json; "
            "omit --with-mmproj or add the mmproj pin"
        )

    if models_dir is not None:
        target_dir = models_dir.expanduser().resolve()
        source_label = "models-dir"
        protect_existing = True
    else:
        target_dir = (work_dir / "models").resolve()
        source_label = "cache"
        protect_existing = False

    previous_target = _previous_role_entry(
        previous_state,
        mode="named",
        role="target",
        model_set=selected_name,
    )
    previous_draft = _previous_role_entry(
        previous_state,
        mode="named",
        role="draft",
        model_set=selected_name,
    )
    previous_mmproj = _previous_role_entry(
        previous_state,
        mode="named",
        role="mmproj",
        model_set=selected_name,
    )

    target_resolved = _ensure_named_file(
        model_set=selected_set,
        role="target",
        spec=selected_set.target,
        target_dir=target_dir,
        protect_existing=protect_existing,
        previous_entry=previous_target,
        force=force,
    )
    draft_resolved = _ensure_named_file(
        model_set=selected_set,
        role="draft",
        spec=selected_set.draft,
        target_dir=target_dir,
        protect_existing=protect_existing,
        previous_entry=previous_draft,
        force=force,
    )
    mmproj_resolved: ResolvedModelFile | None = None
    mmproj_spec = selected_set.mmproj
    if with_mmproj and mmproj_spec is not None:
        mmproj_resolved = _ensure_named_file(
            model_set=selected_set,
            role="mmproj",
            spec=mmproj_spec,
            target_dir=target_dir,
            protect_existing=protect_existing,
            previous_entry=previous_mmproj,
            force=force,
        )

    target_state = target_resolved.to_state(source=source_label)
    draft_state = draft_resolved.to_state(source=source_label)
    mmproj_state = (
        mmproj_resolved.to_state(source=source_label) if mmproj_resolved is not None else None
    )
    state = _make_named_state(
        model_set=selected_name,
        models_dir=str(target_dir),
        with_mmproj=with_mmproj,
        target_state=target_state,
        draft_state=draft_state,
        mmproj_state=mmproj_state,
    )
    return ModelsOutcome(
        target=target_resolved.path,
        draft=draft_resolved.path,
        target_sha256=target_resolved.sha256,
        draft_sha256=draft_resolved.sha256,
        mmproj=mmproj_resolved.path if mmproj_resolved is not None else None,
        mmproj_sha256=mmproj_resolved.sha256 if mmproj_resolved is not None else None,
        state=state,
    )
