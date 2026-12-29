"""Pipeline orchestration for the glimmer-turbo-xt CLI."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from glimmer_turbo_xt.build import build_source, default_jobs
from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.exceptions import (
    CleanError,
    ModelError,
    PatchError,
    PrebuiltError,
    RunError,
    StateError,
    ToolError,
    UserInputError,
)
from glimmer_turbo_xt.hashing import sha256_json
from glimmer_turbo_xt.manifests import (
    DEFAULT_MODEL_SET,
    ReleaseAsset,
    VersionsManifest,
    find_repo_root,
    load_patch_series,
    load_versions_manifest,
    match_prebuilt_asset,
)
from glimmer_turbo_xt.models import (
    ModelsOutcome,
    default_model_set,
    ensure_models,
)
from glimmer_turbo_xt.patches import apply_patch_stage
from glimmer_turbo_xt.platforms import binary_name, current_arch, current_platform
from glimmer_turbo_xt.prebuilt import ensure_prebuilt
from glimmer_turbo_xt.runner import RunTarget, launch_server
from glimmer_turbo_xt.source import (
    cleanup_managed_source,
    managed_source_dir,
    resolve_source,
)
from glimmer_turbo_xt.state import State, StateStore, utc_now_iso
from glimmer_turbo_xt.tools import Toolchain, ensure_source_tools, tool_versions

__all__ = ["PipelineOptions", "run_pipeline"]

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineOptions:
    """Parsed CLI options passed to the pipeline."""

    llama_ref: str = "pinned"
    llama_path: Path | None = None
    stock: bool = False
    mode: str | None = None
    model_name: str | None = None
    model_path: Path | None = None
    draft_path: Path | None = None
    models_dir: Path | None = None
    with_mmproj: bool = False
    run: bool = False
    arch: str | None = None
    universal: bool = False
    jobs: int | None = None
    cuda_home: Path | None = None
    work_dir: Path | None = None
    dist_dir: Path | None = None
    status: bool = False
    dry_run: bool = False
    force: bool = False
    clean: bool = False
    install_missing: bool | None = None
    passthrough: tuple[str, ...] = ()


def _models_requested(options: PipelineOptions) -> bool:
    return (
        options.model_name is not None
        or options.model_path is not None
        or options.draft_path is not None
        or options.models_dir is not None
        or options.with_mmproj
    )


def _has_stage_request(options: PipelineOptions) -> bool:
    return (
        options.run
        or options.mode is not None
        or options.stock
        or options.llama_path is not None
        or options.llama_ref != "pinned"
        or _models_requested(options)
    )


def _resolve_mode(
    options: PipelineOptions,
    versions: VersionsManifest,
) -> tuple[str, ReleaseAsset | None]:
    if options.mode == "from_source":
        return "source", None
    if options.mode == "prebuilt":
        asset = match_prebuilt_asset(
            versions.releases,
            platform=current_platform(),
            arch=current_arch(),
        )
        if asset is None:
            raise PrebuiltError(
                f"no prebuilt release asset in versions.json matches "
                f"{current_platform()}/{current_arch()}; use --from-source to build "
                "locally or add a matching asset under releases.assets"
            )
        return "prebuilt", asset
    if options.stock or options.llama_path is not None or options.llama_ref != "pinned":
        return "source", None
    asset = match_prebuilt_asset(versions.releases)
    if asset is not None:
        return "prebuilt", asset
    logger.info("no prebuilt release assets pinned; building from source")
    return "source", None


def _tools_state(tools: Toolchain, arch: str) -> dict[str, Any]:
    gpu_state: dict[str, Any] | None = None
    if tools.gpu is not None:
        gpu_state = {
            "name": tools.gpu.name,
            "compute_cap": tools.gpu.compute_cap,
            "memory_mb": tools.gpu.memory_mb,
        }
    versions = tool_versions(tools)
    return {
        "arch": arch,
        "versions": versions,
        "fingerprint": sha256_json({"arch": arch, "versions": versions}),
        "cuda_home": str(tools.cuda_home) if tools.cuda_home is not None else None,
        "cuda_version": tools.cuda_version,
        "compiler": tools.compiler_version,
        "gpu": gpu_state,
        "python_version": tools.python_version,
        "checked_at": utc_now_iso(),
    }


def _section_text(section: dict[str, Any] | None, key: str) -> str | None:
    if section is None:
        return None
    value = section.get(key)
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return str(value)
    return None


def _format_model_entry(entry: Any) -> str:
    if not isinstance(entry, dict):
        return "not resolved"
    parts: list[str] = []
    path_value = entry.get("path")
    sha_value = entry.get("sha256")
    size_value = entry.get("size")
    if isinstance(path_value, str):
        parts.append(path_value)
    if isinstance(sha_value, str):
        parts.append(f"sha256={sha_value[:12]}")
    if isinstance(size_value, int) and not isinstance(size_value, bool):
        parts.append(f"size={size_value}")
    return " ".join(parts) if parts else "not resolved"


def _run_status(
    console: Console,
    state_store: StateStore,
    work_dir: Path,
    dist_dir: Path,
    versions: VersionsManifest,
    patch_count: int,
) -> int:
    console.echo("glimmer-turbo-xt status")
    pinned_commit = versions.llama_cpp.commit
    console.echo(f"pinned llama.cpp: {pinned_commit} ({versions.llama_cpp.repository})")
    console.echo(f"pinned patches: {patch_count}")
    asset = match_prebuilt_asset(versions.releases)
    if asset is None:
        console.echo(f"prebuilt asset: none pinned for {current_platform()}/{current_arch()}")
    else:
        console.echo(f"prebuilt asset: {asset.filename} ({asset.platform}/{asset.arch or '*'})")
    console.echo(f"work dir: {work_dir}")
    console.echo(f"dist dir: {dist_dir}")
    console.echo(f"state file: {state_store.path}")
    if not state_store.path.exists():
        console.echo("state: not initialized")
        return 0

    state = state_store.load()
    console.echo(f"updated at: {state.updated_at or 'unknown'}")

    tools = state.tools
    if tools is not None:
        versions_map = tools.get("versions")
        version_parts: list[str] = []
        if isinstance(versions_map, dict):
            for name in ("git", "cmake", "compiler", "cuda"):
                value = versions_map.get(name)
                if isinstance(value, str):
                    version_parts.append(f"{name}={value}")
        arch = _section_text(tools, "arch")
        summary = ", ".join(version_parts)
        tool_parts: list[str] = []
        if arch is not None:
            tool_parts.append(f"arch={arch}")
        if summary:
            tool_parts.append(summary)
        console.echo("tools: " + ", ".join(tool_parts))
    else:
        console.echo("tools: not recorded")

    source = state.source
    if source is not None:
        console.echo(
            "source: "
            f"{_section_text(source, 'kind') or 'unknown'} "
            f"ref={_section_text(source, 'ref') or 'unknown'} "
            f"commit={_section_text(source, 'resolved_commit') or 'unknown'} "
            f"path={_section_text(source, 'path') or 'unknown'}"
        )
    else:
        console.echo("source: not prepared")

    patches = state.patches
    if patches is not None:
        if patches.get("stock") is True:
            console.echo("patches: stock (no patches applied)")
        else:
            entries = patches.get("entries")
            count = len(entries) if isinstance(entries, list) else 0
            series_hash = _section_text(patches, "series_hash") or "unknown"
            console.echo(f"patches: {count} applied, series_hash={series_hash}")
    else:
        console.echo("patches: not applied")

    build = state.build
    if build is not None:
        binary_value = _section_text(build, "binary")
        exists = ""
        if binary_value is not None:
            exists = " (present)" if Path(binary_value).is_file() else " (missing)"
        console.echo(
            f"build: binary={binary_value or 'unknown'}{exists} "
            f"arch={_section_text(build, 'arch') or 'unknown'} "
            f"fingerprint={_section_text(build, 'fingerprint') or 'unknown'}"
        )
    else:
        console.echo("build: not built")

    prebuilt = state.prebuilt
    if prebuilt is not None:
        binary_value = _section_text(prebuilt, "binary")
        exists = ""
        if binary_value is not None:
            exists = " (present)" if Path(binary_value).is_file() else " (missing)"
        asset_info = prebuilt.get("asset")
        filename = "unknown"
        if isinstance(asset_info, dict):
            raw_filename = asset_info.get("filename")
            if isinstance(raw_filename, str):
                filename = raw_filename
        console.echo(
            f"prebuilt: asset={filename} binary={binary_value or 'unknown'}{exists} "
            f"fingerprint={_section_text(prebuilt, 'fingerprint') or 'unknown'}"
        )
    else:
        console.echo("prebuilt: not downloaded")

    models = state.models
    if models is not None:
        console.echo(
            f"models: mode={_section_text(models, 'mode') or 'unknown'} "
            f"model_set={_section_text(models, 'model_set') or 'explicit'} "
            f"models_dir={_section_text(models, 'models_dir') or 'n/a'}"
        )
        console.echo(f"  target: {_format_model_entry(models.get('target'))}")
        console.echo(f"  draft:  {_format_model_entry(models.get('draft'))}")
        console.echo(f"  mmproj: {_format_model_entry(models.get('mmproj'))}")
    else:
        console.echo("models: not resolved")

    return 0


def _print_dry_run(
    *,
    options: PipelineOptions,
    work_dir: Path,
    dist_dir: Path,
    mode: str,
    asset: ReleaseAsset | None,
    versions: VersionsManifest,
    patch_count: int,
    patch_paths: list[str],
    console: Console,
) -> None:
    console.echo("Dry run: no commands will be executed and no files will be written.")
    console.echo(f"work dir: {work_dir}")
    console.echo(f"dist dir: {dist_dir}")
    console.echo(f"state file: {work_dir / 'state.json'}")
    console.echo(f"mode: {'prebuilt' if mode == 'prebuilt' else 'from-source'}")
    if options.clean:
        console.echo(
            f"clean: would remove managed work dir {work_dir} and dist dir {dist_dir} "
            "(confirmation skipped for dry run)"
        )

    if mode == "prebuilt":
        if asset is None:
            raise PrebuiltError("no prebuilt release asset selected")
        root = work_dir / "prebuilt" / f"{asset.platform}-{asset.arch or 'any'}"
        console.echo(f"stage prebuilt: download {asset.url}")
        console.echo(f"  verify sha256 {asset.sha256}")
        console.echo(f"  extract safely into {root / 'extracted'} and locate {binary_name()}")
        console.echo(f"  archive cache: {root / asset.filename}")
    else:
        if options.universal:
            arch_label = "86;89 (--universal)"
        elif options.arch is not None:
            arch_label = options.arch
        else:
            arch_label = "auto-detect via nvidia-smi (or pass --arch / --universal)"
        install_label = (
            "enabled"
            if options.install_missing is True
            else "disabled"
            if options.install_missing is False
            else "ask interactively when missing (non-TTY fails)"
        )
        console.echo(
            "stage tools: detect git, cmake, compiler, CUDA Toolkit, NVIDIA GPU; "
            f"install missing: {install_label}"
        )
        console.echo(f"  arch: {arch_label}")
        resolved_jobs = options.jobs if options.jobs is not None else default_jobs()
        console.echo(f"  jobs: {resolved_jobs}")
        if options.cuda_home is not None:
            console.echo(f"  cuda home: {options.cuda_home}")
        managed = managed_source_dir(work_dir)
        if options.llama_path is not None:
            console.echo(
                f"stage source: validate git checkout {options.llama_path} and create "
                f"managed worktree at {managed}"
            )
        elif options.llama_ref == "pinned":
            console.echo(
                f"stage source: fetch pinned llama.cpp {versions.llama_cpp.commit} from "
                f"{versions.llama_cpp.repository} into {managed}"
            )
        elif options.llama_ref == "latest":
            console.echo(
                "stage source: resolve latest llama.cpp release tag from "
                f"{versions.llama_cpp.repository} (fallback HEAD) into {managed}"
            )
        else:
            console.echo(
                f"stage source: fetch llama.cpp ref {options.llama_ref!r} from "
                f"{versions.llama_cpp.repository} into {managed}"
            )
        if options.stock:
            console.echo("stage patch: skipped (--stock; source reset to unpatched HEAD)")
        else:
            console.echo(f"stage patch: verify and apply {patch_count} patch(es) in order:")
            for patch_path in patch_paths:
                console.echo(f"  - {patch_path}")
        console.echo(
            f"stage build: CMake configure and build llama-server, stage artifacts and "
            f"BUILD-INFO.json into {dist_dir}"
        )

    if _models_requested(options) or options.run:
        if options.model_path is not None and options.draft_path is not None:
            console.echo(
                f"stage models: verify existing model-path {options.model_path} and "
                f"draft-path {options.draft_path}"
            )
        elif (
            options.model_name is not None or options.models_dir is not None or options.with_mmproj
        ):
            name = options.model_name if options.model_name is not None else DEFAULT_MODEL_SET
            model_set = versions.models.get(name)
            if model_set is None:
                available = ", ".join(sorted(versions.models)) or "(none)"
                raise ModelError(f"unknown model set {name!r}; available model sets: {available}")
            if options.with_mmproj and model_set.mmproj is None:
                raise ModelError(
                    f"model set {name!r} does not pin an 'mmproj' file in versions.json"
                )
            target_dir = (
                options.models_dir if options.models_dir is not None else work_dir / "models"
            )
            console.echo(f"stage models: ensure model set {name!r} in {target_dir}")
            console.echo(
                f"  target: {model_set.target.filename} -> {target_dir / model_set.target.filename}"
            )
            console.echo(
                f"  draft:  {model_set.draft.filename} -> {target_dir / model_set.draft.filename}"
            )
            if options.with_mmproj and model_set.mmproj is not None:
                console.echo(
                    f"  mmproj: {model_set.mmproj.filename} -> "
                    f"{target_dir / model_set.mmproj.filename}"
                )
            if options.models_dir is not None:
                console.echo("  validate existing files in --models-dir (missing files fail)")
            else:
                console.echo("  validate existing files or download missing files resumably")
        else:
            chosen = default_model_set(versions)
            console.echo(
                f"stage models: prompt to download default model set {chosen.name!r} "
                "(or pass explicit model flags; --yes selects the default)"
            )

    if options.run:
        passthrough = " ".join(options.passthrough)
        suffix = f" with passthrough: {passthrough}" if passthrough else ""
        console.echo(f"stage run: launch llama-server with glimmer defaults{suffix}")


def _validate_removal_path(path: Path, *, repo_root: Path, label: str) -> None:
    resolved = path.expanduser().resolve()
    repo_resolved = repo_root.resolve()
    protected = {
        Path(resolved.anchor),
        Path.home().resolve(),
        repo_resolved,
    }
    if resolved in protected or repo_resolved.is_relative_to(resolved):
        raise CleanError(f"refusing to remove unsafe {label} path: {resolved}")


def _model_state_protected_paths(models: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    protect_models_dir = False
    for role in ("target", "draft", "mmproj"):
        entry = models.get(role)
        if not isinstance(entry, dict):
            continue
        source_value = entry.get("source")
        path_value = entry.get("path")
        if source_value in {"user", "models-dir"} and isinstance(path_value, str) and path_value:
            paths.append(Path(path_value))
            if source_value == "models-dir":
                protect_models_dir = True
    if protect_models_dir:
        models_dir_value = models.get("models_dir")
        if isinstance(models_dir_value, str) and models_dir_value:
            paths.append(Path(models_dir_value))
    return paths


def _collect_protected_paths(
    options: PipelineOptions,
    state: State | None,
) -> list[Path]:
    candidates: list[Path | None] = [
        options.model_path,
        options.draft_path,
        options.models_dir,
        options.llama_path,
    ]
    extra: list[Path] = []
    if state is not None:
        if state.source is not None:
            origin_value = state.source.get("origin_path")
            if isinstance(origin_value, str) and origin_value:
                candidates.append(Path(origin_value))
        if state.models is not None:
            extra.extend(_model_state_protected_paths(state.models))
    resolved = [
        candidate.expanduser().resolve() for candidate in candidates if candidate is not None
    ]
    resolved.extend(path.expanduser().resolve() for path in extra)
    return list(dict.fromkeys(resolved))


def _ensure_no_protected_paths_removed(
    protected_paths: list[Path],
    *,
    work_dir: Path,
    dist_dir: Path,
) -> None:
    for protected in protected_paths:
        if (
            protected in (work_dir, dist_dir)
            or protected.is_relative_to(work_dir)
            or protected.is_relative_to(dist_dir)
        ):
            raise CleanError(
                f"refusing to remove managed directories: user-provided path {protected} "
                "is inside them"
            )


def _perform_clean(
    *,
    console: Console,
    repo_root: Path,
    work_dir: Path,
    dist_dir: Path,
    state: State | None,
    protected_paths: list[Path],
) -> bool:
    _validate_removal_path(work_dir, repo_root=repo_root, label="work dir")
    _validate_removal_path(dist_dir, repo_root=repo_root, label="dist dir")
    _ensure_no_protected_paths_removed(
        protected_paths,
        work_dir=work_dir,
        dist_dir=dist_dir,
    )
    question = f"Remove managed work dir {work_dir} and dist dir {dist_dir}?"
    try:
        confirmed = console.confirm(question, default=False, yes_accepts=True)
    except UserInputError as exc:
        raise UserInputError(
            f"{question} Confirmation is required; pass --yes to remove these managed "
            "directories non-interactively."
        ) from exc
    if not confirmed:
        console.echo("Clean cancelled.")
        return False

    worktree_candidates: list[Path] = [managed_source_dir(work_dir)]
    if state is not None and state.source is not None and state.source.get("kind") == "llama-path":
        managed_value = state.source.get("path")
        if isinstance(managed_value, str) and managed_value:
            worktree_candidates.append(Path(managed_value))
    seen_candidates: set[Path] = set()
    for candidate in worktree_candidates:
        if not candidate.exists():
            continue
        try:
            resolved_candidate = candidate.expanduser().resolve()
        except OSError:
            continue
        if resolved_candidate in seen_candidates:
            continue
        seen_candidates.add(resolved_candidate)
        if (candidate / ".git").is_file():
            cleanup_managed_source(candidate)

    removed: list[str] = []
    if work_dir.exists():
        try:
            shutil.rmtree(work_dir)
        except OSError as exc:
            raise CleanError(f"could not remove work dir {work_dir}: {exc}") from exc
        removed.append(str(work_dir))
    if dist_dir.exists() and dist_dir != work_dir:
        try:
            shutil.rmtree(dist_dir)
        except OSError as exc:
            raise CleanError(f"could not remove dist dir {dist_dir}: {exc}") from exc
        removed.append(str(dist_dir))
    if removed:
        console.echo("Removed: " + ", ".join(removed))
    else:
        console.echo("Nothing to remove.")
    return True


def run_pipeline(options: PipelineOptions, console: Console) -> int:
    """Run the requested CLI stages.

    Args:
        options: Parsed pipeline options.
        console: Console used for output and prompts.

    Returns:
        Process exit code.
    """
    repo_root = find_repo_root()
    versions = load_versions_manifest(repo_root)
    series = load_patch_series(repo_root)

    work_dir = (
        options.work_dir.expanduser().resolve()
        if options.work_dir is not None
        else (repo_root / ".glimmer").resolve()
    )
    dist_dir = (
        options.dist_dir.expanduser().resolve()
        if options.dist_dir is not None
        else (repo_root / "dist").resolve()
    )
    state_store = StateStore(work_dir / "state.json")

    if options.status:
        return _run_status(
            console,
            state_store,
            work_dir,
            dist_dir,
            versions,
            len(series.patches),
        )

    if options.dry_run:
        mode, release_asset = _resolve_mode(options, versions)
        _print_dry_run(
            options=options,
            work_dir=work_dir,
            dist_dir=dist_dir,
            mode=mode,
            asset=release_asset,
            versions=versions,
            patch_count=len(series.patches),
            patch_paths=[entry.path for entry in series.patches],
            console=console,
        )
        return 0

    state: State
    if options.clean:
        try:
            clean_state: State | None = state_store.load()
        except StateError as exc:
            logger.warning("could not read existing state before clean: %s", exc)
            clean_state = None
        if not _perform_clean(
            console=console,
            repo_root=repo_root,
            work_dir=work_dir,
            dist_dir=dist_dir,
            state=clean_state,
            protected_paths=_collect_protected_paths(options, clean_state),
        ):
            return 0
        if not _has_stage_request(options):
            return 0
        state = State()
    else:
        state = state_store.load()

    mode, release_asset = _resolve_mode(options, versions)

    binary_path: Path
    bin_dir: Path
    patched: bool

    if mode == "prebuilt":
        if release_asset is None:
            raise PrebuiltError("no prebuilt release asset selected")
        prebuilt_outcome = ensure_prebuilt(
            work_dir=work_dir,
            asset=release_asset,
            versions=versions,
            force=options.force,
            previous_state=state.prebuilt,
        )
        state.prebuilt = prebuilt_outcome.state
        state_store.save(state)
        binary_path = prebuilt_outcome.binary
        bin_dir = prebuilt_outcome.bin_dir
        patched = True
    else:
        tools, arch = ensure_source_tools(
            work_dir=work_dir,
            cuda_home=options.cuda_home,
            arch_option=options.arch,
            universal=options.universal,
            install_missing=options.install_missing,
            console=console,
        )
        state.tools = _tools_state(tools, arch)
        state_store.save(state)
        if tools.git is None:
            raise ToolError("Git is required for the source stage")
        previous_source_state = state.source
        source_info = resolve_source(
            work_dir=work_dir,
            versions=versions,
            llama_ref=options.llama_ref,
            llama_path=options.llama_path,
            force=options.force,
            previous_state=state.source,
            git=tools.git,
        )
        new_source_state = source_info.to_state()
        source_identity_changed = previous_source_state is None or any(
            previous_source_state.get(key) != new_source_state.get(key)
            for key in (
                "kind",
                "repository",
                "requested_ref",
                "ref",
                "resolved_commit",
                "origin_path",
            )
        )
        state.source = new_source_state
        state_store.save(state)
        previous_patches = (
            state.patches if source_info.reused and not source_identity_changed else None
        )
        if state.patches is not None and (
            previous_patches is None or options.force or options.stock
        ):
            state.patches = None
            state_store.save(state)
        try:
            patches_state = apply_patch_stage(
                repo_root=repo_root,
                source_dir=source_info.path,
                source_commit=source_info.commit,
                series=series,
                stock=options.stock,
                force=options.force,
                previous_state=previous_patches,
                git=tools.git,
            )
        except (PatchError, KeyboardInterrupt):
            if state.patches is not None:
                state.patches = None
                try:
                    state_store.save(state)
                except StateError as exc:
                    logger.warning(
                        "could not invalidate saved patch state after failure: %s",
                        exc,
                    )
            raise
        state.patches = patches_state
        patched = patches_state.get("stock") is not True
        state_store.save(state)
        build_outcome = build_source(
            work_dir=work_dir,
            dist_dir=dist_dir,
            source=source_info,
            patches_state=patches_state,
            tools=tools,
            arch=arch,
            jobs=options.jobs,
            cuda_home=options.cuda_home,
            force=options.force,
            previous_state=state.build,
            console=console,
        )
        state.build = build_outcome.state
        state_store.save(state)
        binary_path = build_outcome.binary
        bin_dir = build_outcome.bin_dir

    models_outcome: ModelsOutcome | None = None
    if _models_requested(options) or options.run:
        models_outcome = ensure_models(
            work_dir=work_dir,
            versions=versions,
            model_name=options.model_name,
            model_path=options.model_path,
            draft_path=options.draft_path,
            models_dir=options.models_dir,
            with_mmproj=options.with_mmproj,
            run_requested=options.run,
            force=options.force,
            previous_state=state.models,
            console=console,
        )
        if models_outcome is None:
            raise ModelError("model stage did not resolve any model files")
        state.models = models_outcome.state
        state_store.save(state)

    if options.run:
        if models_outcome is None:
            raise RunError("run requires resolved model files")
        target = RunTarget(
            binary=binary_path,
            bin_dir=bin_dir,
            target=models_outcome.target,
            draft=models_outcome.draft,
            mmproj=models_outcome.mmproj,
            patched=patched,
        )
        return launch_server(target, passthrough=options.passthrough)

    return 0
