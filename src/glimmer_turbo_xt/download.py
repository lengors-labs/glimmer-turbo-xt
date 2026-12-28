"""Resumable HTTP downloads and safe archive extraction."""

from __future__ import annotations

import hashlib
import http.client
import logging
import shutil
import stat
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

from glimmer_turbo_xt import __version__
from glimmer_turbo_xt.exceptions import DownloadError
from glimmer_turbo_xt.hashing import sha256_file

__all__ = ["download_file", "extract_archive_safely"]

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 1024 * 1024
_PROGRESS_STEP = 100 * 1024 * 1024


def _validate_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise DownloadError(f"unsupported download URL scheme in {url!r}; expected http or https")
    if not parsed.netloc:
        raise DownloadError(f"download URL is missing a host: {url!r}")


def _safe_member_path(destination: Path, member_name: str) -> Path:
    normalized = member_name.replace("\\", "/")
    if not normalized or "\x00" in normalized:
        raise DownloadError(f"archive contains an invalid entry name: {member_name!r}")
    if normalized.startswith("/") or (
        len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha()
    ):
        raise DownloadError(f"archive entry uses an absolute path: {member_name!r}")
    pure = PurePosixPath(normalized)
    if any(part == ".." for part in pure.parts):
        raise DownloadError(f"archive entry escapes the destination: {member_name!r}")
    target = destination.joinpath(*pure.parts)
    root = destination.resolve()
    if not target.resolve().is_relative_to(root):
        raise DownloadError(f"archive entry escapes the destination: {member_name!r}")
    return target


def download_file(
    url: str,
    destination: Path,
    *,
    expected_sha256: str,
    description: str | None = None,
) -> Path:
    """Download a file with HTTP Range resume and SHA-256 verification.

    A partial download is kept in ``<destination>.part`` and resumed when
    possible. A destination that already matches ``expected_sha256`` is reused.

    Args:
        url: HTTP or HTTPS URL to download.
        destination: Final file path.
        expected_sha256: Expected lowercase SHA-256 hex digest.
        description: Optional label used in progress log messages.

    Returns:
        The verified destination path.

    Raises:
        DownloadError: If the URL is invalid, the request fails, or the
            downloaded data does not match the expected hash.
    """
    _validate_url(url)
    expected = expected_sha256.strip().lower()
    label = description or destination.name

    if destination.exists():
        try:
            existing_hash = sha256_file(destination)
        except OSError as exc:
            raise DownloadError(f"could not read existing file {destination}: {exc}") from exc
        if existing_hash.lower() == expected:
            logger.info("%s is already downloaded and verified: %s", label, destination)
            return destination
        raise DownloadError(
            f"existing file {destination} failed SHA-256 verification: "
            f"expected {expected}, got {existing_hash}"
        )

    part = destination.with_name(f"{destination.name}.part")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DownloadError(
            f"could not create download directory {destination.parent}: {exc}"
        ) from exc

    try:
        offset = part.stat().st_size if part.exists() else 0
    except OSError as exc:
        raise DownloadError(f"could not inspect partial download {part}: {exc}") from exc
    headers = {"User-Agent": f"glimmer-turbo-xt/{__version__}"}
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"
        logger.info("Resuming %s at %d bytes", label, offset)

    request = urllib.request.Request(url, headers=headers)  # noqa: S310
    try:
        response = urllib.request.urlopen(request, timeout=60)  # noqa: S310
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and offset > 0:
            try:
                part_hash = sha256_file(part)
            except OSError as read_exc:
                raise DownloadError(
                    f"could not read partial download {part}: {read_exc}"
                ) from read_exc
            if part_hash.lower() == expected:
                try:
                    part.replace(destination)
                except OSError as replace_exc:
                    raise DownloadError(
                        f"could not move completed download {part} to {destination}: {replace_exc}"
                    ) from replace_exc
                logger.info("Resumed download was already complete: %s", destination)
                return destination
            try:
                part.unlink(missing_ok=True)
            except OSError as unlink_exc:
                raise DownloadError(
                    f"could not remove invalid partial download {part}: {unlink_exc}"
                ) from unlink_exc
            logger.warning("Partial download %s was invalid; restarting", part)
            return download_file(
                url,
                destination,
                expected_sha256=expected,
                description=description,
            )
        raise DownloadError(f"failed to download {url}: HTTP {exc.code} {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise DownloadError(f"failed to download {url}: {exc.reason}") from exc
    except (http.client.HTTPException, OSError) as exc:
        raise DownloadError(f"failed to download {url}: {exc}") from exc

    digest = hashlib.sha256()
    written = 0
    total: int | None = None
    mode = "wb"

    with response:
        status = getattr(response, "status", None)
        if not isinstance(status, int):
            status = response.getcode()
        if offset > 0 and status == 206:
            try:
                with part.open("rb") as existing:
                    while chunk := existing.read(_CHUNK_SIZE):
                        digest.update(chunk)
            except OSError as exc:
                raise DownloadError(f"could not read partial download {part}: {exc}") from exc
            mode = "ab"
            written = offset
            content_range = response.headers.get("Content-Range", "")
            if "/" in content_range:
                total_part = content_range.rsplit("/", 1)[1].strip()
                if total_part.isdigit():
                    total = int(total_part)
        else:
            if offset > 0:
                logger.info("Server ignored Range for %s; restarting download", label)
            content_length = response.headers.get("Content-Length")
            if content_length is not None and content_length.strip().isdigit():
                total = int(content_length.strip())

        next_progress = _PROGRESS_STEP
        try:
            with part.open(mode) as handle:
                try:
                    while chunk := response.read(_CHUNK_SIZE):
                        handle.write(chunk)
                        digest.update(chunk)
                        written += len(chunk)
                        if total is not None and written >= next_progress:
                            percent = min(100, written * 100 // total)
                            logger.info(
                                "Downloading %s: %d%% (%d/%d bytes)",
                                label,
                                percent,
                                written,
                                total,
                            )
                            next_progress = written + _PROGRESS_STEP
                except http.client.IncompleteRead as exc:
                    partial = exc.partial
                    if partial:
                        try:
                            handle.write(partial)
                        except OSError as write_exc:
                            raise DownloadError(
                                f"failed while writing {part}: {write_exc}; "
                                f"partial file kept at {part} for resume"
                            ) from write_exc
                        digest.update(partial)
                        written += len(partial)
                    raise DownloadError(
                        f"download of {url} was truncated after {written} bytes; "
                        f"partial file kept at {part} for resume"
                    ) from exc
                except (http.client.HTTPException, OSError) as exc:
                    raise DownloadError(
                        f"download failed while reading {url} after {written} bytes: {exc}; "
                        f"partial file kept at {part} for resume"
                    ) from exc
        except OSError as exc:
            raise DownloadError(
                f"failed while writing {part}: {exc}; partial file kept at {part} for resume"
            ) from exc

    if total is not None and written < total:
        raise DownloadError(
            f"download of {url} was truncated ({written}/{total} bytes); "
            f"partial file kept at {part} for resume"
        )
    actual = digest.hexdigest()
    if actual.lower() != expected:
        try:
            part.unlink(missing_ok=True)
        except OSError as unlink_exc:
            logger.warning("could not remove corrupt partial file %s: %s", part, unlink_exc)
        raise DownloadError(
            f"downloaded file {destination.name} failed SHA-256 verification: "
            f"expected {expected}, got {actual}"
        )
    try:
        part.replace(destination)
    except OSError as exc:
        raise DownloadError(
            f"could not move completed download {part} to {destination}: {exc}"
        ) from exc
    logger.info("Downloaded and verified %s", destination)
    return destination


def _extract_zip(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as zip_file:
        entries = zip_file.infolist()
        for info in entries:
            _safe_member_path(destination, info.filename)
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise DownloadError(f"archive contains an unsupported symlink: {info.filename!r}")
        destination.mkdir(parents=True, exist_ok=True)
        for info in entries:
            target = _safe_member_path(destination, info.filename)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zip_file.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            mode = (info.external_attr >> 16) & 0o777
            if mode:
                try:
                    target.chmod(mode)
                except OSError:
                    logger.debug("could not restore permissions on %s", target)


def _extract_tar(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, "r:*") as tar_file:
        members = tar_file.getmembers()
        for member in members:
            _safe_member_path(destination, member.name)
            if member.issym() or member.islnk():
                raise DownloadError(f"archive contains an unsupported link: {member.name!r}")
            if not (member.isfile() or member.isdir()):
                raise DownloadError(f"archive contains an unsupported entry: {member.name!r}")
        destination.mkdir(parents=True, exist_ok=True)
        for member in members:
            target = _safe_member_path(destination, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            source = tar_file.extractfile(member)
            if source is None:
                raise DownloadError(f"could not read archive entry: {member.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            mode = member.mode & 0o777
            if mode:
                try:
                    target.chmod(mode)
                except OSError:
                    logger.debug("could not restore permissions on %s", target)


def extract_archive_safely(archive: Path, destination: Path) -> None:
    """Extract a zip or tar archive while rejecting unsafe entries.

    Args:
        archive: Archive file to extract.
        destination: Directory to extract into.

    Raises:
        DownloadError: If the archive format is unsupported or an entry would
            escape the destination, is a link/device, or extraction fails.
    """
    if not archive.is_file():
        raise DownloadError(f"archive not found: {archive}")
    if zipfile.is_zipfile(archive):
        extractor = _extract_zip
    elif tarfile.is_tarfile(archive):
        extractor = _extract_tar
    else:
        raise DownloadError(f"unsupported archive format: {archive}")
    try:
        extractor(archive, destination)
    except DownloadError:
        raise
    except (OSError, zipfile.BadZipFile, tarfile.TarError) as exc:
        raise DownloadError(f"failed to extract {archive}: {exc}") from exc
