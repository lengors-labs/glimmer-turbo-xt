"""Tests for resumable downloads and safe archive extraction."""

from __future__ import annotations

import email.message
import hashlib
import http.client
import io
import os
import stat
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest

from glimmer_turbo_xt import __version__, download
from glimmer_turbo_xt.exceptions import DownloadError


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _http_error(url: str, code: int, reason: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, reason, email.message.Message(), None)


class _FakeResponse:
    def __init__(
        self,
        *,
        chunks: list[bytes | BaseException],
        status: int | None = 200,
        getcode: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self.status = status
        self._getcode = getcode
        self.headers = headers or {}
        self.closed = False

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.closed = True

    def getcode(self) -> int:
        return self._getcode

    def read(self, _size: int = -1) -> bytes:
        if not self._chunks:
            return b""
        item = self._chunks.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _install_urlopen(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[_FakeResponse | BaseException],
) -> list[urllib.request.Request]:
    requests: list[urllib.request.Request] = []
    queue = list(responses)

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _FakeResponse:
        requests.append(request)
        assert timeout == 60
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    return requests


@pytest.mark.parametrize(
    ("url", "match"),
    [
        ("ftp://example.com/file", "unsupported download URL scheme"),
        ("file:///tmp/file", "unsupported download URL scheme"),
        ("https://", "missing a host"),
        ("https:///file", "missing a host"),
    ],
)
def test_download_file_validates_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    url: str,
    match: str,
) -> None:
    def fail_urlopen(*args: object, **kwargs: object) -> object:
        raise AssertionError("urlopen should not be called")

    monkeypatch.setattr(download.urllib.request, "urlopen", fail_urlopen)

    with pytest.raises(DownloadError, match=match):
        download.download_file(url, tmp_path / "file.bin", expected_sha256="0" * 64)


def test_download_file_reuses_verified_existing_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "existing.bin"
    destination.write_bytes(b"good")
    monkeypatch.setattr(
        download.urllib.request,
        "urlopen",
        lambda *a, **k: pytest.fail("should not download"),
    )

    result = download.download_file(
        "https://example.com/existing.bin",
        destination,
        expected_sha256=_sha(b"good").upper(),
    )

    assert result == destination


def test_download_file_rejects_existing_corrupt_file(tmp_path: Path) -> None:
    destination = tmp_path / "existing.bin"
    destination.write_bytes(b"bad")

    with pytest.raises(DownloadError, match=r"existing file .* failed SHA-256 verification"):
        download.download_file(
            "https://example.com/existing.bin",
            destination,
            expected_sha256=_sha(b"good"),
        )


def test_download_file_wraps_existing_file_read_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "existing.bin"
    destination.write_bytes(b"good")

    def fail_hash(path: Path) -> str:
        raise OSError("unreadable")

    monkeypatch.setattr(download, "sha256_file", fail_hash)

    with pytest.raises(DownloadError, match="could not read existing file"):
        download.download_file(
            "https://example.com/existing.bin",
            destination,
            expected_sha256=_sha(b"good"),
        )


def test_download_file_wraps_directory_creation_error(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")

    with pytest.raises(DownloadError, match="could not create download directory"):
        download.download_file(
            "https://example.com/file.bin",
            blocker / "file.bin",
            expected_sha256="0" * 64,
        )


def test_download_file_downloads_and_verifies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "nested" / "file.bin"
    response = _FakeResponse(
        chunks=[b"hello", b"world"],
        headers={"Content-Length": "10"},
    )
    requests = _install_urlopen(monkeypatch, [response])

    result = download.download_file(
        "https://example.com/file.bin",
        destination,
        expected_sha256=_sha(b"helloworld"),
        description="test file",
    )

    assert result == destination
    assert destination.read_bytes() == b"helloworld"
    assert not destination.with_name("file.bin.part").exists()
    assert response.closed is True
    assert len(requests) == 1
    headers = dict(requests[0].header_items())
    assert headers["User-agent"] == f"glimmer-turbo-xt/{__version__}"
    assert "Range" not in headers


def test_download_file_supports_getcode_and_invalid_content_length(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "file.bin"
    response = _FakeResponse(
        chunks=[b"data"],
        status=None,
        getcode=200,
        headers={"Content-Length": "not-a-number"},
    )
    _install_urlopen(monkeypatch, [response])

    download.download_file(
        "https://example.com/file.bin",
        destination,
        expected_sha256=_sha(b"data"),
    )

    assert destination.read_bytes() == b"data"


def test_download_file_resumes_with_range(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "file.bin"
    part = destination.with_name("file.bin.part")
    part.write_bytes(b"hello")
    response = _FakeResponse(
        chunks=[b"world"],
        status=206,
        headers={"Content-Range": "bytes 5-9/10"},
    )
    requests = _install_urlopen(monkeypatch, [response])

    download.download_file(
        "https://example.com/file.bin",
        destination,
        expected_sha256=_sha(b"helloworld"),
    )

    assert destination.read_bytes() == b"helloworld"
    assert dict(requests[0].header_items())["Range"] == "bytes=5-"


@pytest.mark.parametrize("content_range", [None, "bytes 5-9/*", "bytes 5-9/abc", "bytes 5-9"])
def test_download_file_resume_handles_content_range_variants(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    content_range: str | None,
) -> None:
    destination = tmp_path / "file.bin"
    part = destination.with_name("file.bin.part")
    part.write_bytes(b"hello")
    headers = {"Content-Range": content_range} if content_range is not None else {}
    response = _FakeResponse(chunks=[b"world"], status=206, headers=headers)
    _install_urlopen(monkeypatch, [response])

    download.download_file(
        "https://example.com/file.bin",
        destination,
        expected_sha256=_sha(b"helloworld"),
    )

    assert destination.read_bytes() == b"helloworld"


def test_download_file_restarts_when_server_ignores_range(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "file.bin"
    part = destination.with_name("file.bin.part")
    part.write_bytes(b"old-partial")
    response = _FakeResponse(chunks=[b"fresh"], status=200)
    _install_urlopen(monkeypatch, [response])

    download.download_file(
        "https://example.com/file.bin",
        destination,
        expected_sha256=_sha(b"fresh"),
    )

    assert destination.read_bytes() == b"fresh"


def test_download_file_logs_progress(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(download, "_PROGRESS_STEP", 4)
    destination = tmp_path / "file.bin"
    response = _FakeResponse(
        chunks=[b"abcd", b"efgh"],
        headers={"Content-Length": "8"},
    )
    _install_urlopen(monkeypatch, [response])

    with caplog.at_level("INFO", logger="glimmer_turbo_xt.download"):
        download.download_file(
            "https://example.com/file.bin",
            destination,
            expected_sha256=_sha(b"abcdefgh"),
            description="progress file",
        )

    assert "Downloading progress file: 50% (4/8 bytes)" in caplog.text
    assert "Downloading progress file: 100% (8/8 bytes)" in caplog.text


@pytest.mark.parametrize(
    ("partial", "expected_size"),
    [(b"partial", 7), (b"", 0)],
)
def test_download_file_incomplete_read_keeps_partial(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    partial: bytes,
    expected_size: int,
) -> None:
    destination = tmp_path / "file.bin"
    error = http.client.IncompleteRead(partial)
    response = _FakeResponse(chunks=[error])
    _install_urlopen(monkeypatch, [response])

    with pytest.raises(DownloadError, match="was truncated"):
        download.download_file(
            "https://example.com/file.bin",
            destination,
            expected_sha256=_sha(b"complete"),
        )

    part = destination.with_name("file.bin.part")
    assert part.read_bytes() == partial
    assert len(partial) == expected_size


@pytest.mark.parametrize(
    "error",
    [http.client.HTTPException("broken"), OSError("network lost")],
)
def test_download_file_read_errors_keep_partial(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: BaseException,
) -> None:
    destination = tmp_path / "file.bin"
    response = _FakeResponse(chunks=[error])
    _install_urlopen(monkeypatch, [response])

    with pytest.raises(DownloadError, match="download failed while reading"):
        download.download_file(
            "https://example.com/file.bin",
            destination,
            expected_sha256="0" * 64,
        )

    assert destination.with_name("file.bin.part").exists()


def test_download_file_wraps_write_open_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "file.bin"
    response = _FakeResponse(chunks=[b"data"])
    _install_urlopen(monkeypatch, [response])
    original_open = Path.open

    def fail_open(
        self: Path,
        mode: str = "r",
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if self.name.endswith(".part") and ("w" in mode or "a" in mode):
            raise OSError("open failed")
        return original_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_open)

    with pytest.raises(DownloadError, match="failed while writing"):
        download.download_file(
            "https://example.com/file.bin",
            destination,
            expected_sha256=_sha(b"data"),
        )


def test_download_file_detects_truncated_download(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "file.bin"
    response = _FakeResponse(chunks=[b"hi"], headers={"Content-Length": "10"})
    _install_urlopen(monkeypatch, [response])

    with pytest.raises(DownloadError, match=r"truncated \(2/10 bytes\)"):
        download.download_file(
            "https://example.com/file.bin",
            destination,
            expected_sha256=_sha(b"hi"),
        )

    assert destination.with_name("file.bin.part").exists()


def test_download_file_removes_corrupt_part_on_hash_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "file.bin"
    response = _FakeResponse(chunks=[b"wrong"])
    _install_urlopen(monkeypatch, [response])

    with pytest.raises(DownloadError, match="failed SHA-256 verification"):
        download.download_file(
            "https://example.com/file.bin",
            destination,
            expected_sha256=_sha(b"expected"),
        )

    assert not destination.with_name("file.bin.part").exists()


def test_download_file_logs_corrupt_part_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    destination = tmp_path / "file.bin"
    response = _FakeResponse(chunks=[b"wrong"])
    _install_urlopen(monkeypatch, [response])
    original_unlink = Path.unlink

    def fail_part_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name.endswith(".part"):
            raise OSError("busy")
        original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_part_unlink)

    with (
        caplog.at_level("WARNING", logger="glimmer_turbo_xt.download"),
        pytest.raises(DownloadError, match="failed SHA-256 verification"),
    ):
        download.download_file(
            "https://example.com/file.bin",
            destination,
            expected_sha256=_sha(b"expected"),
        )

    assert "could not remove corrupt partial file" in caplog.text


def test_download_file_wraps_replace_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "file.bin"
    response = _FakeResponse(chunks=[b"data"])
    _install_urlopen(monkeypatch, [response])

    def fail_replace(self: Path, target: Path) -> Path:
        raise OSError("cannot replace")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(DownloadError, match="could not move completed download"):
        download.download_file(
            "https://example.com/file.bin",
            destination,
            expected_sha256=_sha(b"data"),
        )


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (
            _http_error("https://example.com/f", 500, "Server Error"),
            "HTTP 500 Server Error",
        ),
        (
            _http_error("https://example.com/f", 416, "Range Not Satisfiable"),
            "HTTP 416 Range Not Satisfiable",
        ),
        (urllib.error.URLError("offline"), "failed to download .*: offline"),
        (http.client.HTTPException("bad response"), "failed to download"),
        (OSError("network error"), "failed to download"),
    ],
)
def test_download_file_wraps_urlopen_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: BaseException,
    match: str,
) -> None:
    _install_urlopen(monkeypatch, [error])

    with pytest.raises(DownloadError, match=match):
        download.download_file(
            "https://example.com/f",
            tmp_path / "file.bin",
            expected_sha256=_sha(b"data"),
        )


def test_download_file_416_moves_complete_part(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "file.bin"
    part = destination.with_name("file.bin.part")
    part.write_bytes(b"data")
    error = _http_error("https://example.com/f", 416, "Range Not Satisfiable")
    _install_urlopen(monkeypatch, [error])

    result = download.download_file(
        "https://example.com/f",
        destination,
        expected_sha256=_sha(b"data"),
    )

    assert result == destination
    assert destination.read_bytes() == b"data"
    assert not part.exists()


def test_download_file_416_replace_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    destination = tmp_path / "file.bin"
    part = destination.with_name("file.bin.part")
    part.write_bytes(b"data")
    error = _http_error("https://example.com/f", 416, "Range Not Satisfiable")
    _install_urlopen(monkeypatch, [error])

    def fail_replace(self: Path, target: Path) -> Path:
        raise OSError("cannot replace")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(DownloadError, match="could not move completed download"):
        download.download_file(
            "https://example.com/f",
            destination,
            expected_sha256=_sha(b"data"),
        )


def test_download_file_416_part_read_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    destination = tmp_path / "file.bin"
    part = destination.with_name("file.bin.part")
    part.write_bytes(b"data")
    error = _http_error("https://example.com/f", 416, "Range Not Satisfiable")
    _install_urlopen(monkeypatch, [error])

    def fail_hash(path: Path) -> str:
        raise OSError("unreadable")

    monkeypatch.setattr(download, "sha256_file", fail_hash)

    with pytest.raises(DownloadError, match="could not read partial download"):
        download.download_file(
            "https://example.com/f",
            destination,
            expected_sha256=_sha(b"data"),
        )


def test_download_file_416_unlink_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    destination = tmp_path / "file.bin"
    part = destination.with_name("file.bin.part")
    part.write_bytes(b"bad")
    error = _http_error("https://example.com/f", 416, "Range Not Satisfiable")
    _install_urlopen(monkeypatch, [error])
    original_unlink = Path.unlink

    def fail_part_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name.endswith(".part"):
            raise OSError("busy")
        original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_part_unlink)

    with pytest.raises(DownloadError, match="could not remove invalid partial download"):
        download.download_file(
            "https://example.com/f",
            destination,
            expected_sha256=_sha(b"data"),
        )


def test_download_file_416_invalid_part_restarts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    destination = tmp_path / "file.bin"
    part = destination.with_name("file.bin.part")
    part.write_bytes(b"bad")
    error = _http_error("https://example.com/f", 416, "Range Not Satisfiable")
    response = _FakeResponse(chunks=[b"data"])
    _install_urlopen(monkeypatch, [error, response])

    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.download"):
        result = download.download_file(
            "https://example.com/f",
            destination,
            expected_sha256=_sha(b"data"),
        )

    assert result == destination
    assert destination.read_bytes() == b"data"
    assert "was invalid; restarting" in caplog.text


def test_download_file_part_stat_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    destination = tmp_path / "file.bin"
    part = destination.with_name("file.bin.part")
    part.write_bytes(b"data")
    original_exists = Path.exists
    original_stat = Path.stat

    def fake_exists(self: Path) -> bool:
        if self == part:
            return True
        return original_exists(self)

    def fake_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if self == part:
            raise OSError("stat failed")
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", fake_exists)
    monkeypatch.setattr(Path, "stat", fake_stat)

    with pytest.raises(DownloadError, match="could not inspect partial download"):
        download.download_file(
            "https://example.com/f",
            destination,
            expected_sha256=_sha(b"data"),
        )


def test_safe_member_path_accepts_nested_path(tmp_path: Path) -> None:
    result = download._safe_member_path(tmp_path, "dir\\sub/file.txt")
    assert result == tmp_path / "dir" / "sub" / "file.txt"


@pytest.mark.parametrize(
    ("member", "match"),
    [
        ("", "invalid entry name"),
        ("bad\x00name", "invalid entry name"),
        ("/absolute/file", "absolute path"),
        ("C:/windows/file", "absolute path"),
        ("../escape", "escapes the destination"),
        ("dir/../../escape", "escapes the destination"),
    ],
)
def test_safe_member_path_rejects_unsafe_names(
    tmp_path: Path,
    member: str,
    match: str,
) -> None:
    with pytest.raises(DownloadError, match=match):
        download._safe_member_path(tmp_path, member)


def test_safe_member_path_rejects_symlink_escape(tmp_path: Path) -> None:
    destination = tmp_path / "dest"
    destination.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = destination / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")

    with pytest.raises(DownloadError, match="escapes the destination"):
        download._safe_member_path(destination, "link/file.txt")


def test_extract_archive_safely_rejects_missing_and_unknown(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="archive not found"):
        download.extract_archive_safely(tmp_path / "missing.zip", tmp_path / "out")

    unknown = tmp_path / "file.txt"
    unknown.write_text("not an archive", encoding="utf-8")
    with pytest.raises(DownloadError, match="unsupported archive format"):
        download.extract_archive_safely(unknown, tmp_path / "out")


def test_extract_zip_extracts_files_and_directories(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        info = zipfile.ZipInfo("sub/file.txt")
        info.external_attr = 0o644 << 16
        zip_file.writestr(info, b"zip content")
        zip_file.writestr(zipfile.ZipInfo("empty/"), b"")

    destination = tmp_path / "out"
    download.extract_archive_safely(archive, destination)

    assert (destination / "sub" / "file.txt").read_bytes() == b"zip content"
    assert (destination / "empty").is_dir()


def test_extract_zip_rejects_symlink(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        info = zipfile.ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zip_file.writestr(info, b"target")

    with pytest.raises(DownloadError, match="unsupported symlink"):
        download.extract_archive_safely(archive, tmp_path / "out")


def test_extract_zip_rejects_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr("../evil.txt", b"evil")

    with pytest.raises(DownloadError, match="escapes the destination"):
        download.extract_archive_safely(archive, tmp_path / "out")


def test_extract_zip_logs_chmod_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        info = zipfile.ZipInfo("file.txt")
        info.external_attr = 0o755 << 16
        zip_file.writestr(info, b"content")

    def fail_chmod(self: Path, mode: int) -> None:
        raise OSError("chmod not supported")

    monkeypatch.setattr(Path, "chmod", fail_chmod)

    with caplog.at_level("DEBUG", logger="glimmer_turbo_xt.download"):
        download.extract_archive_safely(archive, tmp_path / "out")

    assert (tmp_path / "out" / "file.txt").read_bytes() == b"content"
    assert "could not restore permissions" in caplog.text


def _add_tar_member(
    archive: Path,
    name: str,
    *,
    data: bytes = b"",
    kind: bytes = tarfile.REGTYPE,
    linkname: str = "",
    mode: int = 0o644,
) -> None:
    with tarfile.open(archive, "w") as tar_file:
        info = tarfile.TarInfo(name)
        info.type = kind
        info.linkname = linkname
        info.mode = mode
        if kind == tarfile.REGTYPE:
            info.size = len(data)
            tar_file.addfile(info, io.BytesIO(data))
        else:
            tar_file.addfile(info)


def test_extract_tar_extracts_files_and_directories(tmp_path: Path) -> None:
    archive = tmp_path / "archive.tar"
    with tarfile.open(archive, "w") as tar_file:
        directory = tarfile.TarInfo("sub/")
        directory.type = tarfile.DIRTYPE
        tar_file.addfile(directory)
        file_info = tarfile.TarInfo("sub/file.txt")
        file_info.size = 4
        file_info.mode = 0o640
        tar_file.addfile(file_info, io.BytesIO(b"data"))
        root_info = tarfile.TarInfo("mmproj.gguf")
        root_info.size = 3
        root_info.mode = 0
        tar_file.addfile(root_info, io.BytesIO(b"raw"))

    destination = tmp_path / "out"
    download.extract_archive_safely(archive, destination)

    assert (destination / "sub" / "file.txt").read_bytes() == b"data"
    assert (destination / "sub").is_dir()
    assert (destination / "mmproj.gguf").read_bytes() == b"raw"


@pytest.mark.parametrize(
    ("kind", "linkname", "match"),
    [
        (tarfile.SYMTYPE, "target", "unsupported link"),
        (tarfile.LNKTYPE, "target", "unsupported link"),
        (tarfile.FIFOTYPE, "", "unsupported entry"),
    ],
)
def test_extract_tar_rejects_unsupported_entries(
    tmp_path: Path,
    kind: bytes,
    linkname: str,
    match: str,
) -> None:
    archive = tmp_path / "archive.tar"
    _add_tar_member(archive, "entry", kind=kind, linkname=linkname)

    with pytest.raises(DownloadError, match=match):
        download.extract_archive_safely(archive, tmp_path / "out")


def test_extract_tar_rejects_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "archive.tar"
    _add_tar_member(archive, "../evil.txt", data=b"evil")

    with pytest.raises(DownloadError, match="escapes the destination"):
        download.extract_archive_safely(archive, tmp_path / "out")


def test_extract_tar_logs_chmod_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    archive = tmp_path / "archive.tar"
    _add_tar_member(archive, "file.txt", data=b"content", mode=0o755)

    def fail_chmod(self: Path, mode: int) -> None:
        raise OSError("chmod not supported")

    monkeypatch.setattr(Path, "chmod", fail_chmod)

    with caplog.at_level("DEBUG", logger="glimmer_turbo_xt.download"):
        download.extract_archive_safely(archive, tmp_path / "out")

    assert "could not restore permissions" in caplog.text


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (zipfile.BadZipFile("corrupt"), "failed to extract"),
        (tarfile.TarError("corrupt"), "failed to extract"),
        (OSError("io error"), "failed to extract"),
        (DownloadError("unsafe"), "unsafe"),
    ],
)
def test_extract_archive_safely_wraps_extractor_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: BaseException,
    match: str,
) -> None:
    archive = tmp_path / "archive.zip"
    archive.write_bytes(b"anything")

    def fake_extractor(archive_path: Path, destination: Path) -> None:
        raise error

    monkeypatch.setattr(download.zipfile, "is_zipfile", lambda path: True)
    monkeypatch.setattr(download, "_extract_zip", fake_extractor)

    with pytest.raises(DownloadError, match=match):
        download.extract_archive_safely(archive, tmp_path / "out")


def test_extract_archive_safely_selects_tar_extractor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    archive = tmp_path / "archive.tar"
    archive.write_bytes(b"anything")
    called: list[Path] = []

    def fake_tar(archive_path: Path, destination: Path) -> None:
        called.append(archive_path)

    monkeypatch.setattr(download.zipfile, "is_zipfile", lambda path: False)
    monkeypatch.setattr(download.tarfile, "is_tarfile", lambda path: True)
    monkeypatch.setattr(download, "_extract_tar", fake_tar)

    download.extract_archive_safely(archive, tmp_path / "out")

    assert called == [archive]


def test_extract_tar_extractfile_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    archive = tmp_path / "archive.tar"
    _add_tar_member(archive, "file.txt", data=b"data")

    class _FakeTar:
        def __enter__(self) -> _FakeTar:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def getmembers(self) -> list[tarfile.TarInfo]:
            info = tarfile.TarInfo("file.txt")
            info.type = tarfile.REGTYPE
            return [info]

        def extractfile(self, member: tarfile.TarInfo) -> None:
            return None

    monkeypatch.setattr(download.tarfile, "open", lambda *args, **kwargs: _FakeTar())

    with pytest.raises(DownloadError, match="could not read archive entry"):
        download._extract_tar(archive, tmp_path / "out")
