# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
"""Sync and verify the vendored glimmer-turbo patch series.

Reads the pinned glimmer-turbo repository and commit from ``versions.json`` and
the ordered patch entries from ``patches/series.json``. For every entry whose
``origin.repository`` matches the pinned repository, the upstream patch is
fetched from GitHub at the pinned commit and compared with the vendored file.

By default the script updates changed vendored patches and their
``patches/series.json`` metadata. With ``--check`` it verifies without writing
and exits with status 1 on any mismatch or error.

Usage::

    uv run scripts/sync_upstream_patches.py
    uv run scripts/sync_upstream_patches.py --check
    python3 scripts/sync_upstream_patches.py --repo-root . --check
"""

import argparse
import hashlib
import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from logging_config import configure_logging

__all__ = ["SyncError", "build_parser", "check_patches", "main", "sync_patches"]

logger = logging.getLogger(__name__)

_VERSIONS_PATH: Final = "versions.json"
_SERIES_PATH: Final = "patches/series.json"
_FETCH_TIMEOUT_SECONDS: Final = 30


class SyncError(Exception):
    """Raised when the patch series cannot be read, fetched or updated."""


@dataclass(frozen=True, slots=True)
class _PinnedGlimmerTurbo:
    """Pinned glimmer-turbo repository and commit from ``versions.json``."""

    repository: str
    commit: str


@dataclass(frozen=True, slots=True)
class _PatchEntry:
    """Validated fields of one entry in ``patches/series.json``."""

    path: str
    repository: str
    commit: str
    sha256: str


@dataclass(frozen=True, slots=True)
class _PatchSeries:
    """Parsed ``patches/series.json`` document and validated entries."""

    document: dict[str, object]
    raw_entries: list[dict[str, object]]
    entries: list[_PatchEntry]


def _report(message: str) -> None:
    """Write a primary result line to stdout.

    Args:
        message: Result line to emit.
    """
    # print() is reserved for primary program output (stdout) in CLI modules.
    print(message)  # noqa: T201


def _require_object(value: object, context: str) -> dict[str, object]:
    """Return *value* as a JSON object with string keys.

    Args:
        value: Parsed JSON value to validate.
        context: Description of the value for error messages.

    Returns:
        A copy of the mapping with validated string keys.

    Raises:
        SyncError: If *value* is not a mapping with string keys.
    """
    if not isinstance(value, dict):
        raise SyncError(f"{context}: expected a JSON object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise SyncError(f"{context}: object keys must be strings")
        result[key] = item
    return result


def _require_list(value: object, context: str) -> list[object]:
    """Return *value* as a JSON array.

    Args:
        value: Parsed JSON value to validate.
        context: Description of the value for error messages.

    Returns:
        The validated list.

    Raises:
        SyncError: If *value* is not a list.
    """
    if not isinstance(value, list):
        raise SyncError(f"{context}: expected a JSON array")
    return value


def _require_str(mapping: dict[str, object], key: str, context: str) -> str:
    """Return a required string field from *mapping*.

    Args:
        mapping: Parsed JSON object to read from.
        key: Field name to look up.
        context: Description of the object for error messages.

    Returns:
        The string value of *key*.

    Raises:
        SyncError: If *key* is missing or not a string.
    """
    value = mapping.get(key)
    if not isinstance(value, str):
        raise SyncError(f"{context}: {key!r} must be a string")
    return value


def _load_json_object(path: Path, context: str) -> dict[str, object]:
    """Read and parse a JSON object from *path*.

    Args:
        path: File to read.
        context: Description of the file for error messages.

    Returns:
        The parsed JSON object.

    Raises:
        SyncError: If the file cannot be read or is not a JSON object.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as err:
        raise SyncError(f"failed to read {path}: {err}") from err
    try:
        data = json.loads(text)
    except json.JSONDecodeError as err:
        raise SyncError(f"failed to parse {path}: {err}") from err
    return _require_object(data, context)


def _load_versions(repo_root: Path) -> _PinnedGlimmerTurbo:
    """Load the pinned glimmer-turbo repository and commit.

    Args:
        repo_root: Repository root containing ``versions.json``.

    Returns:
        The pinned glimmer-turbo repository and commit.

    Raises:
        SyncError: If ``versions.json`` is missing or malformed.
    """
    document = _load_json_object(repo_root / _VERSIONS_PATH, _VERSIONS_PATH)
    context = f"{_VERSIONS_PATH}: glimmer_turbo"
    glimmer = _require_object(document.get("glimmer_turbo"), context)
    return _PinnedGlimmerTurbo(
        repository=_require_str(glimmer, "repository", context),
        commit=_require_str(glimmer, "commit", context),
    )


def _validate_repo_relative_path(value: str, context: str) -> None:
    """Reject absolute or escaping paths in the patch series.

    Args:
        value: Repo-relative path to validate.
        context: Description of the entry for error messages.

    Raises:
        SyncError: If *value* is not a safe repo-relative path.
    """
    candidate = Path(value)
    if not candidate.parts or candidate.is_absolute() or ".." in candidate.parts:
        raise SyncError(f"{context}: path must be repo-relative: {value!r}")


def _load_series(repo_root: Path) -> _PatchSeries:
    """Load and validate ``patches/series.json``.

    Args:
        repo_root: Repository root containing ``patches/series.json``.

    Returns:
        The parsed document and its validated entries.

    Raises:
        SyncError: If ``patches/series.json`` is missing or malformed.
    """
    document = _load_json_object(repo_root / _SERIES_PATH, _SERIES_PATH)
    raw_items = _require_list(document.get("patches"), f"{_SERIES_PATH}: patches")
    raw_entries: list[dict[str, object]] = []
    entries: list[_PatchEntry] = []
    for index, item in enumerate(raw_items):
        context = f"{_SERIES_PATH}: patches[{index}]"
        raw_entry = _require_object(item, context)
        origin_context = f"{context}.origin"
        raw_origin = _require_object(raw_entry.get("origin"), origin_context)
        raw_entry["origin"] = raw_origin
        path = _require_str(raw_entry, "path", context)
        _validate_repo_relative_path(path, context)
        entries.append(
            _PatchEntry(
                path=path,
                repository=_require_str(raw_origin, "repository", origin_context),
                commit=_require_str(raw_origin, "commit", origin_context),
                sha256=_require_str(raw_entry, "sha256", context),
            )
        )
        raw_entries.append(raw_entry)
    document["patches"] = raw_entries
    return _PatchSeries(document=document, raw_entries=raw_entries, entries=entries)


def _parse_github_repository(repository: str) -> tuple[str, str]:
    """Extract the owner and repository name from a GitHub URL.

    Args:
        repository: Repository URL such as
            ``https://github.com/NevermindNilas/glimmer-turbo``.

    Returns:
        The ``(owner, repository_name)`` pair with any ``.git`` suffix removed.

    Raises:
        SyncError: If *repository* is not a supported GitHub URL.
    """
    parsed = urllib.parse.urlparse(repository)
    if parsed.scheme != "https" or parsed.netloc.lower() != "github.com":
        raise SyncError(f"unsupported repository URL: {repository!r}")
    if parsed.query or parsed.fragment:
        raise SyncError(f"unsupported repository URL: {repository!r}")
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2:
        raise SyncError(f"unsupported repository URL: {repository!r}")
    owner, name = parts
    name = name.removesuffix(".git")
    if not owner or not name:
        raise SyncError(f"unsupported repository URL: {repository!r}")
    return owner, name


def _upstream_patch_url(
    *,
    owner: str,
    repository: str,
    commit: str,
    basename: str,
) -> str:
    """Build the raw GitHub URL for an upstream patch file.

    Args:
        owner: GitHub repository owner.
        repository: GitHub repository name without the ``.git`` suffix.
        commit: Commit SHA to fetch the patch from.
        basename: Patch filename inside the upstream ``patches/`` directory.

    Returns:
        The raw GitHub URL for the patch.
    """
    quoted_owner = urllib.parse.quote(owner, safe="")
    quoted_repository = urllib.parse.quote(repository, safe="")
    quoted_commit = urllib.parse.quote(commit, safe="")
    quoted_basename = urllib.parse.quote(basename, safe="")
    return (
        f"https://raw.githubusercontent.com/{quoted_owner}/{quoted_repository}/"
        f"{quoted_commit}/patches/{quoted_basename}"
    )


def _fetch_upstream_patch(url: str) -> bytes:
    """Fetch an upstream patch from GitHub.

    Args:
        url: Raw GitHub URL of the patch.

    Returns:
        The patch bytes.

    Raises:
        SyncError: If the patch cannot be fetched.
    """
    logger.debug("fetching %s", url)
    # S310: the URL is always an HTTPS raw.githubusercontent.com address built
    # from validated repository coordinates in _upstream_patch_url.
    try:
        with urllib.request.urlopen(url, timeout=_FETCH_TIMEOUT_SECONDS) as response:  # noqa: S310
            data = response.read()
    except (urllib.error.URLError, TimeoutError) as err:
        raise SyncError(f"failed to fetch {url}: {err}") from err
    return data


def _sha256_hex(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of *data*.

    Args:
        data: Bytes to hash.

    Returns:
        The hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(data).hexdigest()


def _read_optional_bytes(path: Path) -> bytes | None:
    """Read *path*, returning ``None`` when it does not exist.

    Args:
        path: File to read.

    Returns:
        The file bytes, or ``None`` if the file is missing.

    Raises:
        SyncError: If the file exists but cannot be read.
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as err:
        raise SyncError(f"failed to read {path}: {err}") from err
    return data


def _write_bytes(path: Path, data: bytes) -> None:
    """Write *data* to *path*, creating parent directories if needed.

    Args:
        path: Destination file.
        data: Bytes to write.

    Raises:
        SyncError: If the file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    except OSError as err:
        raise SyncError(f"failed to write {path}: {err}") from err


def _set_entry_metadata(
    raw_entry: dict[str, object],
    *,
    commit: str,
    sha256: str,
) -> None:
    """Update an entry's ``origin.commit`` and ``sha256`` in place.

    Args:
        raw_entry: Raw ``patches/series.json`` entry to update.
        commit: Pinned upstream commit to record.
        sha256: Vendored patch SHA-256 to record.

    Raises:
        SyncError: If the entry's ``origin`` is not a JSON object.
    """
    raw_origin = _require_object(raw_entry.get("origin"), f"{_SERIES_PATH}: entry origin")
    raw_origin["commit"] = commit
    raw_entry["origin"] = raw_origin
    raw_entry["sha256"] = sha256


def _write_series(repo_root: Path, document: dict[str, object]) -> None:
    """Write the updated ``patches/series.json`` document.

    Args:
        repo_root: Repository root containing ``patches/series.json``.
        document: JSON document to serialize.

    Raises:
        SyncError: If the document cannot be serialized or written.
    """
    target = repo_root / _SERIES_PATH
    try:
        text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
        target.write_text(text, encoding="utf-8")
    except (OSError, TypeError, ValueError) as err:
        raise SyncError(f"failed to write {target}: {err}") from err


def _entry_upstream_url(
    entry: _PatchEntry,
    *,
    owner: str,
    repository: str,
    commit: str,
) -> str:
    """Build the pinned upstream URL for a series entry.

    Args:
        entry: Series entry whose basename identifies the upstream patch.
        owner: GitHub repository owner.
        repository: GitHub repository name without the ``.git`` suffix.
        commit: Pinned upstream commit.

    Returns:
        The raw GitHub URL for the entry's upstream patch.
    """
    return _upstream_patch_url(
        owner=owner,
        repository=repository,
        commit=commit,
        basename=Path(entry.path).name,
    )


def sync_patches(repo_root: Path) -> None:
    """Update vendored glimmer-turbo patches and their series metadata.

    Args:
        repo_root: Repository root containing ``versions.json`` and
            ``patches/series.json``.

    Raises:
        SyncError: If configuration, fetching or writing fails.
    """
    pinned = _load_versions(repo_root)
    series = _load_series(repo_root)
    owner, repository = _parse_github_repository(pinned.repository)
    series_changed = False
    for raw_entry, entry in zip(series.raw_entries, series.entries, strict=True):
        if entry.repository != pinned.repository:
            logger.debug(
                "skipping %s: origin repository %s is not %s",
                entry.path,
                entry.repository,
                pinned.repository,
            )
            continue
        url = _entry_upstream_url(
            entry,
            owner=owner,
            repository=repository,
            commit=pinned.commit,
        )
        upstream_bytes = _fetch_upstream_patch(url)
        upstream_sha = _sha256_hex(upstream_bytes)
        target = repo_root / entry.path
        vendored_bytes = _read_optional_bytes(target)
        file_changed = vendored_bytes != upstream_bytes
        if file_changed:
            _write_bytes(target, upstream_bytes)
            _report(f"updated {entry.path}")
            logger.info("wrote %s from %s", entry.path, url)
        else:
            _report(f"up to date {entry.path}")
        metadata_changed = entry.commit != pinned.commit or entry.sha256 != upstream_sha
        if file_changed or metadata_changed:
            _set_entry_metadata(
                raw_entry,
                commit=pinned.commit,
                sha256=upstream_sha,
            )
            series_changed = True
    if series_changed:
        _write_series(repo_root, series.document)
        _report(f"updated {_SERIES_PATH}")


def check_patches(repo_root: Path) -> bool:
    """Verify vendored patches and series metadata against pinned upstream.

    Args:
        repo_root: Repository root containing ``versions.json`` and
            ``patches/series.json``.

    Returns:
        ``True`` when every glimmer-turbo entry matches the pinned upstream,
        ``False`` otherwise.

    Raises:
        SyncError: If configuration is invalid or an upstream patch cannot be
            fetched.
    """
    pinned = _load_versions(repo_root)
    series = _load_series(repo_root)
    owner, repository = _parse_github_repository(pinned.repository)
    all_ok = True
    for entry in series.entries:
        if entry.repository != pinned.repository:
            logger.debug(
                "skipping %s: origin repository %s is not %s",
                entry.path,
                entry.repository,
                pinned.repository,
            )
            continue
        entry_ok = True
        if entry.commit != pinned.commit:
            logger.warning(
                "%s: origin.commit %s does not match versions.json pin %s",
                entry.path,
                entry.commit,
                pinned.commit,
            )
            entry_ok = False
        target = repo_root / entry.path
        vendored_bytes = _read_optional_bytes(target)
        vendored_sha: str | None = None
        if vendored_bytes is None:
            logger.warning("%s: vendored patch file is missing", entry.path)
            entry_ok = False
        else:
            vendored_sha = _sha256_hex(vendored_bytes)
            if vendored_sha != entry.sha256:
                logger.warning(
                    "%s: vendored sha256 %s does not match series sha256 %s",
                    entry.path,
                    vendored_sha,
                    entry.sha256,
                )
                entry_ok = False
        url = _entry_upstream_url(
            entry,
            owner=owner,
            repository=repository,
            commit=pinned.commit,
        )
        upstream_bytes = _fetch_upstream_patch(url)
        upstream_sha = _sha256_hex(upstream_bytes)
        if vendored_bytes is not None and upstream_bytes != vendored_bytes:
            logger.warning(
                "%s: upstream patch at %s has sha256 %s, vendored file has sha256 %s",
                entry.path,
                pinned.commit,
                upstream_sha,
                vendored_sha,
            )
            entry_ok = False
        if entry_ok:
            _report(f"up to date {entry.path}")
        else:
            _report(f"out of sync {entry.path}")
            all_ok = False
    return all_ok


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser.

    Returns:
        The configured argument parser.
    """
    parser = argparse.ArgumentParser(
        prog="sync_upstream_patches.py",
        description=(
            "Sync or verify the vendored glimmer-turbo patches listed in "
            "patches/series.json against the pin in versions.json."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify vendored patches and metadata without writing",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root (default: derived from this script's location)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="increase log verbosity (-v: INFO, -vv: DEBUG)",
    )
    parser.add_argument(
        "--log-format",
        choices=("console", "json"),
        default="console",
        help="format for diagnostic logs written to stderr",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the patch sync or verification command.

    Args:
        argv: Command-line arguments without the program name; defaults to
            ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` on success, ``1`` on failure or drift.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(
        verbosity=args.verbose,
        json_output=args.log_format == "json",
    )
    repo_root: Path = args.repo_root
    try:
        if args.check:
            ok = check_patches(repo_root)
        else:
            sync_patches(repo_root)
            ok = True
    except SyncError as exc:
        logger.warning("%s", exc)
        return 1
    except Exception:
        # Application boundary: log unexpected failures and translate to exit code.
        logger.exception("unexpected failure")
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
