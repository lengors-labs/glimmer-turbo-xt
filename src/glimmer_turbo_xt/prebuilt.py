"""Prebuilt release retrieval, extraction, and validation."""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from glimmer_turbo_xt.commands import CommandError, run_capture
from glimmer_turbo_xt.download import download_file, extract_archive_safely
from glimmer_turbo_xt.exceptions import DownloadError, PrebuiltError
from glimmer_turbo_xt.hashing import sha256_file, sha256_json
from glimmer_turbo_xt.manifests import ReleaseAsset, VersionsManifest
from glimmer_turbo_xt.platforms import (
    binary_name,
    current_platform,
    normalize_arch,
    normalize_platform,
)
from glimmer_turbo_xt.state import utc_now_iso

__all__ = ["PrebuiltOutcome", "ensure_prebuilt", "prebuilt_fingerprint"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PrebuiltOutcome:
    """Resolved prebuilt binary and state section."""

    binary: Path
    bin_dir: Path
    state: dict[str, Any]


def prebuilt_fingerprint(asset: ReleaseAsset) -> str:
    """Return the fingerprint for a pinned release asset.

    Args:
        asset: Selected release asset.

    Returns:
        SHA-256 fingerprint of the asset pin.
    """
    return sha256_json(
        {
            "platform": asset.platform,
            "arch": asset.arch,
            "filename": asset.filename,
            "url": asset.url,
            "sha256": asset.sha256,
            "archive": asset.archive,
        }
    )


def _previous_is_valid(
    *,
    previous_state: dict[str, Any] | None,
    fingerprint: str,
    work_dir: Path,
) -> Path | None:
    if previous_state is None:
        return None
    if previous_state.get("fingerprint") != fingerprint:
        return None
    binary_value = previous_state.get("binary")
    if not isinstance(binary_value, str):
        return None
    binary = Path(binary_value)
    if not binary.is_file():
        return None
    try:
        binary.resolve().relative_to((work_dir / "prebuilt").resolve())
    except ValueError:
        return None
    return binary


def _locate_binary(extract_dir: Path) -> Path:
    name = binary_name()
    matches = [path for path in extract_dir.rglob(name) if path.is_file()]
    if not matches:
        raise PrebuiltError(
            f"prebuilt archive does not contain {name} anywhere under {extract_dir}"
        )
    matches.sort(
        key=lambda path: (
            0 if path.parent.name.lower() == "bin" else 1,
            len(path.parts),
            str(path),
        )
    )
    return matches[0]


def _validate_build_info(
    extract_dir: Path,
    binary: Path,
    asset: ReleaseAsset,
    versions: VersionsManifest,
) -> Path | None:
    candidates = [binary.parent / "BUILD-INFO.json", extract_dir / "BUILD-INFO.json"]
    build_info_path = next((path for path in candidates if path.is_file()), None)
    if build_info_path is None:
        return None
    try:
        raw = build_info_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PrebuiltError(f"could not read prebuilt {build_info_path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PrebuiltError(f"prebuilt {build_info_path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PrebuiltError(f"prebuilt {build_info_path} must contain a JSON object")

    platform_value = data.get("platform")
    if platform_value is not None:
        if not isinstance(platform_value, str):
            raise PrebuiltError(f"prebuilt {build_info_path}: 'platform' must be a string")
        normalized_platform = normalize_platform(platform_value)
        if normalized_platform is not None and normalized_platform != asset.platform:
            raise PrebuiltError(
                f"prebuilt {build_info_path} reports platform {platform_value!r}, "
                f"expected {asset.platform!r}"
            )
    arch_value = data.get("arch")
    if (
        arch_value is not None
        and asset.arch
        and isinstance(arch_value, str)
        and normalize_arch(arch_value) != asset.arch
    ):
        raise PrebuiltError(
            f"prebuilt {build_info_path} reports architecture {arch_value!r}, "
            f"expected {asset.arch!r}"
        )
    llama_value = data.get("llama")
    if llama_value is not None:
        if not isinstance(llama_value, dict):
            raise PrebuiltError(f"prebuilt {build_info_path}: 'llama' must be an object")
        commit_value = llama_value.get("commit")
        if (
            isinstance(commit_value, str)
            and commit_value.strip()
            and commit_value.strip().lower() != versions.llama_cpp.commit.lower()
        ):
            raise PrebuiltError(
                f"prebuilt {build_info_path} was built from llama.cpp commit "
                f"{commit_value!r}, but versions.json pins {versions.llama_cpp.commit!r}"
            )
    logger.info("validated prebuilt BUILD-INFO.json: %s", build_info_path)
    return build_info_path


def _prebuilt_environment(binary: Path) -> dict[str, str]:
    environment = dict(os.environ)
    bin_dir = str(binary.parent)
    if os.name == "nt":
        path_key = next((key for key in environment if key.upper() == "PATH"), "PATH")
        existing = environment.get(path_key)
        environment[path_key] = (
            f"{bin_dir}{os.pathsep}{existing}"
            if existing is not None and existing != ""
            else bin_dir
        )
    else:
        variable = "DYLD_LIBRARY_PATH" if current_platform() == "darwin" else "LD_LIBRARY_PATH"
        existing = environment.get(variable)
        environment[variable] = (
            f"{bin_dir}:{existing}" if existing is not None and existing != "" else bin_dir
        )
    return environment


def _verify_binary_version(binary: Path, *, is_executable: bool) -> str | None:
    if not is_executable:
        logger.info(
            "prebuilt binary is not executable; skipping --version verification: %s",
            binary,
        )
        return None
    try:
        result = run_capture(
            [str(binary), "--version"],
            env=_prebuilt_environment(binary),
            timeout=30.0,
        )
    except CommandError as exc:
        raise PrebuiltError(
            f"prebuilt binary {binary} could not be executed for --version: {exc}"
        ) from exc
    combined = result.stdout.strip() or result.stderr.strip()
    first_line = combined.splitlines()[0].strip() if combined else None
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "no output"
        raise PrebuiltError(
            f"prebuilt binary {binary} --version failed with exit code "
            f"{result.returncode}: {detail}"
        )
    logger.info("prebuilt llama-server --version: %s", first_line or "(no output)")
    return first_line


def ensure_prebuilt(
    *,
    work_dir: Path,
    asset: ReleaseAsset,
    versions: VersionsManifest,
    force: bool,
    previous_state: dict[str, Any] | None,
) -> PrebuiltOutcome:
    """Download, extract, and validate a pinned prebuilt release asset.

    Args:
        work_dir: Managed work directory.
        asset: Release asset selected from ``versions.json``.
        versions: Parsed versions manifest.
        force: Re-extract even when the cached state is valid.
        previous_state: Previous ``state.prebuilt`` dictionary.

    Returns:
        Prebuilt binary location and state section.
    """
    fingerprint = prebuilt_fingerprint(asset)
    if not force and previous_state is not None:
        cached_binary = _previous_is_valid(
            previous_state=previous_state,
            fingerprint=fingerprint,
            work_dir=work_dir,
        )
        if cached_binary is not None:
            logger.info("prebuilt release is up to date: %s", cached_binary)
            return PrebuiltOutcome(
                binary=cached_binary,
                bin_dir=cached_binary.parent,
                state=dict(previous_state),
            )

    root = work_dir / "prebuilt" / f"{asset.platform}-{asset.arch or 'any'}"
    archive_path = root / asset.filename
    extract_dir = root / "extracted"

    if archive_path.exists():
        try:
            cached_hash = sha256_file(archive_path)
        except OSError as exc:
            raise PrebuiltError(
                f"could not verify cached prebuilt archive {archive_path}: {exc}"
            ) from exc
        if cached_hash.lower() != asset.sha256.lower():
            logger.warning(
                "cached prebuilt archive %s failed SHA-256 verification; "
                "removing it and downloading again",
                archive_path,
            )
            try:
                archive_path.unlink()
            except OSError as exc:
                raise PrebuiltError(
                    f"could not remove invalid cached archive {archive_path}: {exc}"
                ) from exc

    try:
        download_file(
            asset.url,
            archive_path,
            expected_sha256=asset.sha256,
            description=f"prebuilt {asset.filename}",
        )
    except DownloadError as exc:
        raise PrebuiltError(f"could not download prebuilt release {asset.filename}: {exc}") from exc

    if extract_dir.exists():
        try:
            shutil.rmtree(extract_dir)
        except OSError as exc:
            raise PrebuiltError(
                f"could not remove previous extraction {extract_dir}: {exc}"
            ) from exc
    try:
        extract_archive_safely(archive_path, extract_dir)
    except DownloadError as exc:
        raise PrebuiltError(f"could not extract prebuilt archive {archive_path}: {exc}") from exc

    binary = _locate_binary(extract_dir)
    on_posix = os.name != "nt"
    if on_posix and not os.access(binary, os.X_OK):
        try:
            binary.chmod(binary.stat().st_mode | 0o111)
        except OSError as exc:
            logger.warning("could not mark prebuilt binary executable %s: %s", binary, exc)
    executable_now = True if not on_posix else os.access(binary, os.X_OK)
    build_info_path = _validate_build_info(extract_dir, binary, asset, versions)
    verified_version = _verify_binary_version(binary, is_executable=executable_now)

    state: dict[str, Any] = {
        "fingerprint": fingerprint,
        "asset": {
            "platform": asset.platform,
            "arch": asset.arch,
            "filename": asset.filename,
            "url": asset.url,
            "sha256": asset.sha256,
            "archive": asset.archive,
        },
        "asset_hash": asset.sha256,
        "archive": str(archive_path),
        "extract_dir": str(extract_dir),
        "binary": str(binary),
        "bin_dir": str(binary.parent),
        "build_info": str(build_info_path) if build_info_path is not None else None,
        "verified_version": verified_version,
        "installed_at": utc_now_iso(),
    }
    logger.info("prebuilt release ready: %s", binary)
    return PrebuiltOutcome(binary=binary, bin_dir=binary.parent, state=state)
