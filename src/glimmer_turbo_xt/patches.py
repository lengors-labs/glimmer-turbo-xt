"""Patch series verification and ordered application."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from glimmer_turbo_xt.commands import CommandOutput, run_capture
from glimmer_turbo_xt.exceptions import CommandError, PatchError
from glimmer_turbo_xt.hashing import sha256_file, sha256_json
from glimmer_turbo_xt.manifests import PatchSeries
from glimmer_turbo_xt.state import utc_now_iso

__all__ = ["VerifiedPatch", "apply_patch_stage", "patches_fingerprint", "verify_patch_series"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VerifiedPatch:
    """A patch whose file exists and matches its manifest hash."""

    path: Path
    relative_path: str
    sha256: str


def _relative_patch_path(entry_path: str) -> Path:
    posix = PurePosixPath(entry_path.replace("\\", "/"))
    windows = PureWindowsPath(entry_path)
    if (
        not posix.parts
        or posix.is_absolute()
        or windows.is_absolute()
        or bool(windows.drive)
        or ".." in posix.parts
    ):
        raise PatchError(f"patch path {entry_path!r} must be relative to the repository root")
    return Path(*posix.parts)


def verify_patch_series(repo_root: Path, series: PatchSeries) -> tuple[VerifiedPatch, ...]:
    """Verify every patch exists and matches its pinned SHA-256.

    Args:
        repo_root: Repository root directory.
        series: Parsed patch series manifest.

    Returns:
        Verified patch entries in series order.

    Raises:
        PatchError: If a patch file is missing, escapes the repository, or its
            SHA-256 does not match the manifest.
    """
    root = repo_root.resolve()
    verified: list[VerifiedPatch] = []
    for entry in series.patches:
        relative = _relative_patch_path(entry.path)
        patch_path = (repo_root / relative).resolve()
        if not patch_path.is_relative_to(root):
            raise PatchError(f"patch path escapes the repository root: {entry.path}")
        if not patch_path.is_file():
            raise PatchError(f"patch file is missing: {entry.path}")
        try:
            actual = sha256_file(patch_path)
        except OSError as exc:
            raise PatchError(f"could not read patch file {entry.path}: {exc}") from exc
        if actual.lower() != entry.sha256.lower():
            raise PatchError(
                f"SHA-256 mismatch for patch {entry.path}: expected {entry.sha256}, "
                f"got {actual}; re-check patches/series.json and the patch file"
            )
        verified.append(
            VerifiedPatch(
                path=patch_path,
                relative_path=entry.path,
                sha256=actual.lower(),
            )
        )
    return tuple(verified)


def patches_fingerprint(verified: Sequence[VerifiedPatch]) -> str:
    """Return a fingerprint for an ordered verified patch list.

    Args:
        verified: Verified patches in series order.

    Returns:
        SHA-256 hex digest of the ordered path/hash pairs.
    """
    payload = [{"path": patch.relative_path, "sha256": patch.sha256} for patch in verified]
    return sha256_json(payload)


def _run_git(git: Path, args: list[str], *, cwd: Path) -> CommandOutput:
    try:
        return run_capture([str(git), *args], cwd=cwd, timeout=300.0)
    except CommandError as exc:
        raise PatchError(f"could not run git: {exc}") from exc


def _git_detail(output: CommandOutput) -> str:
    detail = output.stderr.strip() or output.stdout.strip()
    if detail:
        return detail
    return f"git exited with code {output.returncode}"


def _reset_source(git: Path, source_dir: Path) -> None:
    reset = _run_git(git, ["reset", "--hard", "HEAD"], cwd=source_dir)
    if reset.returncode != 0:
        raise PatchError(f"could not reset managed llama.cpp source to HEAD: {_git_detail(reset)}")
    clean = _run_git(git, ["clean", "-fdq"], cwd=source_dir)
    if clean.returncode != 0:
        raise PatchError(f"could not clean managed llama.cpp source: {_git_detail(clean)}")


def _entries_payload(verified: Sequence[VerifiedPatch]) -> list[dict[str, str]]:
    return [{"path": patch.relative_path, "sha256": patch.sha256} for patch in verified]


def _apply_one_patch(
    *,
    git: Path,
    source_dir: Path,
    source_commit: str,
    patch: VerifiedPatch,
) -> None:
    reverse = _run_git(
        git,
        [
            "apply",
            "--reverse",
            "--check",
            "--whitespace=nowarn",
            str(patch.path),
        ],
        cwd=source_dir,
    )
    if reverse.returncode == 0:
        logger.info("patch already applied: %s", patch.relative_path)
        return

    check = _run_git(
        git,
        ["apply", "--check", "--whitespace=nowarn", str(patch.path)],
        cwd=source_dir,
    )
    if check.returncode != 0:
        raise PatchError(
            f"patch {patch.relative_path} does not apply to llama.cpp commit "
            f"{source_commit}: {_git_detail(check)}\n"
            "The patch series targets the pinned commit; use --llama-ref pinned, "
            "use --stock for an unpatched build, or pass --force to reset the "
            "managed source tree and retry."
        )

    apply_result = _run_git(
        git,
        ["apply", "--whitespace=nowarn", str(patch.path)],
        cwd=source_dir,
    )
    if apply_result.returncode != 0:
        raise PatchError(
            f"patch {patch.relative_path} failed to apply cleanly: {_git_detail(apply_result)}"
        )
    logger.info("applied patch: %s", patch.relative_path)


def _apply_verified_patches(
    *,
    git: Path,
    source_dir: Path,
    source_commit: str,
    verified: Sequence[VerifiedPatch],
) -> None:
    try:
        for patch in verified:
            _apply_one_patch(
                git=git,
                source_dir=source_dir,
                source_commit=source_commit,
                patch=patch,
            )
    except PatchError:
        logger.log(
            logging.ERROR,
            "patch application failed; resetting managed llama.cpp source tree",
        )
        try:
            _reset_source(git, source_dir)
        except PatchError as reset_error:
            logger.warning("could not reset managed source after failure: %s", reset_error)
        raise


def apply_patch_stage(
    *,
    repo_root: Path,
    source_dir: Path,
    source_commit: str,
    series: PatchSeries,
    stock: bool,
    force: bool,
    previous_state: dict[str, Any] | None,
    git: Path,
) -> dict[str, Any]:
    """Verify and apply the ordered patch series to the managed source tree.

    Args:
        repo_root: Repository root containing patch files.
        source_dir: Managed llama.cpp source directory.
        source_commit: Resolved source commit SHA.
        series: Parsed patch series manifest.
        stock: Skip patch application and leave the source unpatched.
        force: Reset the source tree and reapply patches.
        previous_state: Previous ``state.patches`` dictionary.
        git: Git executable path.

    Returns:
        Patch state section to persist.
    """
    if stock:
        logger.info("stock build requested: skipping patches and resetting source to HEAD")
        _reset_source(git, source_dir)
        return {
            "stock": True,
            "series_hash": None,
            "fingerprint": sha256_json({"stock": True, "entries": []}),
            "entries": [],
            "source_commit": source_commit,
            "applied_at": utc_now_iso(),
        }

    verified = verify_patch_series(repo_root, series)
    series_hash = patches_fingerprint(verified)
    entries_payload = _entries_payload(verified)
    previous = previous_state or {}
    reset_needed = (
        force
        or previous.get("stock") is not False
        or previous.get("series_hash") != series_hash
        or previous.get("source_commit") != source_commit
    )

    if not reset_needed:
        logger.info(
            "patch state matches managed source (%s); skipping re-application of %d patch(es)",
            series_hash[:12],
            len(verified),
        )
        previous_applied_at = previous.get("applied_at")
        return {
            "stock": False,
            "series_hash": series_hash,
            "fingerprint": sha256_json({"stock": False, "entries": entries_payload}),
            "entries": entries_payload,
            "source_commit": source_commit,
            "applied_at": (
                previous_applied_at if isinstance(previous_applied_at, str) else utc_now_iso()
            ),
        }

    logger.info(
        "resetting managed llama.cpp source and applying %d patch(es)",
        len(verified),
    )
    _reset_source(git, source_dir)
    _apply_verified_patches(
        git=git,
        source_dir=source_dir,
        source_commit=source_commit,
        verified=verified,
    )

    return {
        "stock": False,
        "series_hash": series_hash,
        "fingerprint": sha256_json({"stock": False, "entries": entries_payload}),
        "entries": entries_payload,
        "source_commit": source_commit,
        "applied_at": utc_now_iso(),
    }
