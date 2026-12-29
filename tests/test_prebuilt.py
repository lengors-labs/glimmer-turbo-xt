"""Tests for prebuilt release retrieval and validation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from glimmer_turbo_xt import prebuilt
from glimmer_turbo_xt.commands import CommandOutput
from glimmer_turbo_xt.exceptions import CommandError, DownloadError, PrebuiltError
from glimmer_turbo_xt.manifests import (
    LlamaCppPin,
    ReleaseAsset,
    VersionsManifest,
)
from glimmer_turbo_xt.prebuilt import (
    PrebuiltOutcome,
    ensure_prebuilt,
    prebuilt_fingerprint,
)

SHA = "a" * 64
BINARY_SHA = "b" * 64


def _asset(**overrides: Any) -> ReleaseAsset:
    values: dict[str, Any] = {
        "platform": "linux",
        "arch": "x86_64",
        "filename": "tool-1.0.0.tar.gz",
        "url": "https://example.com/tool-1.0.0.tar.gz",
        "sha256": SHA,
        "archive": "tar.gz",
    }
    values.update(overrides)
    return ReleaseAsset(**values)


def _versions(commit: str = "e922afc6eaafefa3aafe1ef5a806643171b46841") -> VersionsManifest:
    return VersionsManifest(
        schema_version=1,
        llama_cpp=LlamaCppPin(repository="https://github.com/ggml-org/llama.cpp", commit=commit),
        models={},
        releases=None,
    )


def _output(returncode: int = 0, stdout: str = "", stderr: str = "") -> CommandOutput:
    return CommandOutput(args=("binary",), returncode=returncode, stdout=stdout, stderr=stderr)


def test_prebuilt_fingerprint_is_stable_and_sensitive() -> None:
    asset = _asset()
    assert prebuilt_fingerprint(asset) == prebuilt_fingerprint(_asset())
    assert prebuilt_fingerprint(asset) != prebuilt_fingerprint(_asset(sha256=BINARY_SHA))
    assert prebuilt_fingerprint(asset) != prebuilt_fingerprint(_asset(filename="other.tar.gz"))


def test_previous_is_valid_checks_state_and_location(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    binary = work_dir / "prebuilt" / "linux-x86_64" / "extracted" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("", encoding="utf-8")
    fingerprint = "fingerprint"

    assert (
        prebuilt._previous_is_valid(previous_state=None, fingerprint=fingerprint, work_dir=work_dir)
        is None
    )
    assert (
        prebuilt._previous_is_valid(
            previous_state={"fingerprint": "other", "binary": str(binary)},
            fingerprint=fingerprint,
            work_dir=work_dir,
        )
        is None
    )
    assert (
        prebuilt._previous_is_valid(
            previous_state={"fingerprint": fingerprint, "binary": 123},
            fingerprint=fingerprint,
            work_dir=work_dir,
        )
        is None
    )
    assert (
        prebuilt._previous_is_valid(
            previous_state={"fingerprint": fingerprint, "binary": str(binary)},
            fingerprint=fingerprint,
            work_dir=work_dir,
        )
        == binary
    )

    missing_state = {"fingerprint": fingerprint, "binary": str(binary.with_name("missing"))}
    assert (
        prebuilt._previous_is_valid(
            previous_state=missing_state, fingerprint=fingerprint, work_dir=work_dir
        )
        is None
    )

    outside = tmp_path / "outside" / "llama-server"
    outside.parent.mkdir()
    outside.write_text("", encoding="utf-8")
    outside_state = {"fingerprint": fingerprint, "binary": str(outside)}
    assert (
        prebuilt._previous_is_valid(
            previous_state=outside_state, fingerprint=fingerprint, work_dir=work_dir
        )
        is None
    )


def test_locate_binary_prefers_bin_and_validates_existence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prebuilt, "binary_name", lambda: "llama-server")
    extract_dir = tmp_path / "extracted"
    extract_dir.mkdir()
    (extract_dir / "llama-server").write_text("", encoding="utf-8")

    assert prebuilt._locate_binary(extract_dir) == extract_dir / "llama-server"

    bin_dir = extract_dir / "bin"
    bin_dir.mkdir()
    preferred = bin_dir / "llama-server"
    preferred.write_text("", encoding="utf-8")
    assert prebuilt._locate_binary(extract_dir) == preferred

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(PrebuiltError, match="does not contain llama-server"):
        prebuilt._locate_binary(empty)


def test_locate_binary_sorts_remaining_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prebuilt, "binary_name", lambda: "llama-server")
    extract_dir = tmp_path / "extracted"
    (extract_dir / "z").mkdir(parents=True)
    (extract_dir / "a").mkdir()
    (extract_dir / "z" / "llama-server").write_text("", encoding="utf-8")
    chosen = extract_dir / "a" / "llama-server"
    chosen.write_text("", encoding="utf-8")

    assert prebuilt._locate_binary(extract_dir) == chosen


def test_validate_build_info_missing_returns_none(tmp_path: Path) -> None:
    extract_dir = tmp_path / "extracted"
    binary = extract_dir / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("", encoding="utf-8")

    assert prebuilt._validate_build_info(extract_dir, binary, _asset(), _versions()) is None


def test_validate_build_info_accepts_matching_metadata(tmp_path: Path) -> None:
    extract_dir = tmp_path / "extracted"
    binary = extract_dir / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("", encoding="utf-8")
    info = {
        "platform": "linux",
        "arch": "amd64",
        "llama": {"commit": "E922AFC6EAAFEFA3AAFE1EF5A806643171B46841"},
    }
    info_path = binary.parent / "BUILD-INFO.json"
    info_path.write_text(json.dumps(info), encoding="utf-8")

    assert prebuilt._validate_build_info(extract_dir, binary, _asset(), _versions()) == info_path
    assert (
        prebuilt._validate_build_info(
            extract_dir,
            binary,
            _asset(arch=""),
            _versions(),
        )
        == info_path
    )
    assert (
        prebuilt._validate_build_info(
            extract_dir,
            binary,
            _asset(arch="x86_64"),
            _versions(),
        )
        == info_path
    )


def test_validate_build_info_accepts_unknown_and_missing_fields(tmp_path: Path) -> None:
    extract_dir = tmp_path / "extracted"
    binary = extract_dir / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("", encoding="utf-8")
    root_info = extract_dir / "BUILD-INFO.json"
    root_info.write_text(
        json.dumps(
            {
                "platform": "solaris",
                "arch": 123,
                "llama": {"commit": "   "},
            }
        ),
        encoding="utf-8",
    )
    assert prebuilt._validate_build_info(extract_dir, binary, _asset(), _versions()) == root_info

    root_info.write_text(json.dumps({"llama": {"commit": 123}}), encoding="utf-8")
    assert prebuilt._validate_build_info(extract_dir, binary, _asset(), _versions()) == root_info

    root_info.write_text(
        json.dumps({"platform": None, "arch": None, "llama": None}), encoding="utf-8"
    )
    assert prebuilt._validate_build_info(extract_dir, binary, _asset(), _versions()) == root_info


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("{bad", "is not valid JSON"),
        ("[]", "must contain a JSON object"),
        (json.dumps({"platform": 123}), "'platform' must be a string"),
        (json.dumps({"platform": "windows"}), "reports platform 'windows'"),
        (json.dumps({"arch": "arm64"}), "reports architecture 'arm64'"),
        (json.dumps({"llama": []}), "'llama' must be an object"),
        (
            json.dumps({"llama": {"commit": "f" * 40}}),
            "was built from llama.cpp commit",
        ),
    ],
)
def test_validate_build_info_rejects_invalid_metadata(
    tmp_path: Path,
    content: str,
    match: str,
) -> None:
    extract_dir = tmp_path / "extracted"
    binary = extract_dir / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("", encoding="utf-8")
    (binary.parent / "BUILD-INFO.json").write_text(content, encoding="utf-8")

    with pytest.raises(PrebuiltError, match=match):
        prebuilt._validate_build_info(extract_dir, binary, _asset(), _versions())


def test_validate_build_info_wraps_read_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extract_dir = tmp_path / "extracted"
    binary = extract_dir / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("", encoding="utf-8")
    info_path = binary.parent / "BUILD-INFO.json"
    info_path.write_text("{}", encoding="utf-8")
    original_read_text = Path.read_text

    def fail_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == info_path:
            raise OSError("unreadable")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_read_text)

    with pytest.raises(PrebuiltError, match="could not read prebuilt"):
        prebuilt._validate_build_info(extract_dir, binary, _asset(), _versions())


def test_prebuilt_environment_windows_and_unix_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    binary = tmp_path / "bin" / "llama-server"

    monkeypatch.setattr(prebuilt.os, "name", "nt")
    monkeypatch.setattr(prebuilt.os, "environ", {"PATH": "", "GLIMMER_KEEP": "yes"})
    environment = prebuilt._prebuilt_environment(binary)
    assert environment["PATH"] == str(binary.parent)
    assert environment["GLIMMER_KEEP"] == "yes"

    monkeypatch.setattr(prebuilt.os, "environ", {"PATH": "C:\\Windows"})
    environment = prebuilt._prebuilt_environment(binary)
    assert environment["PATH"] == f"{binary.parent}{os.pathsep}C:\\Windows"

    monkeypatch.setattr(prebuilt.os, "environ", {"Path": "C:\\Windows"})
    environment = prebuilt._prebuilt_environment(binary)
    assert environment["Path"] == f"{binary.parent}{os.pathsep}C:\\Windows"
    assert "PATH" not in environment

    monkeypatch.setattr(prebuilt.os, "name", "posix")
    monkeypatch.setattr(prebuilt, "current_platform", lambda: "windows")
    monkeypatch.setattr(
        prebuilt.os,
        "environ",
        {"Path": "C:\\Windows", "GLIMMER_KEEP": "yes"},
    )
    environment = prebuilt._prebuilt_environment(binary)
    assert environment["Path"] == "C:\\Windows"
    assert environment["LD_LIBRARY_PATH"] == str(binary.parent)
    assert environment["GLIMMER_KEEP"] == "yes"

    monkeypatch.setattr(prebuilt, "current_platform", lambda: "darwin")
    environment = prebuilt._prebuilt_environment(binary)
    assert environment["DYLD_LIBRARY_PATH"] == str(binary.parent)
    assert "LD_LIBRARY_PATH" not in environment

    monkeypatch.setattr(prebuilt, "current_platform", lambda: "linux")
    monkeypatch.setattr(prebuilt.os, "environ", {"LD_LIBRARY_PATH": "/opt/lib"})
    environment = prebuilt._prebuilt_environment(binary)
    assert environment["LD_LIBRARY_PATH"] == f"{binary.parent}:/opt/lib"

    monkeypatch.setattr(prebuilt.os, "environ", {"LD_LIBRARY_PATH": ""})
    environment = prebuilt._prebuilt_environment(binary)
    assert environment["LD_LIBRARY_PATH"] == str(binary.parent)


def test_verify_binary_version_skips_non_executable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_capture(*args: object, **kwargs: object) -> CommandOutput:
        raise AssertionError("should not execute")

    monkeypatch.setattr(prebuilt, "run_capture", fail_capture)

    assert prebuilt._verify_binary_version(tmp_path / "bin", is_executable=False) is None


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (_output(0, stdout="llama-server v1\nsecond line\n"), "llama-server v1"),
        (_output(0, stdout="", stderr="stderr version\n"), "stderr version"),
        (_output(0, stdout="", stderr=""), None),
    ],
)
def test_verify_binary_version_reads_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    output: CommandOutput,
    expected: str | None,
) -> None:
    captured: dict[str, Any] = {}

    def fake_capture(
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandOutput:
        captured["args"] = args
        captured["env"] = env
        captured["timeout"] = timeout
        return output

    monkeypatch.setattr(prebuilt, "run_capture", fake_capture)
    binary = tmp_path / "llama-server"
    binary.write_text("", encoding="utf-8")

    assert prebuilt._verify_binary_version(binary, is_executable=True) == expected
    assert captured["args"] == [str(binary), "--version"]
    assert captured["timeout"] == 30.0
    assert isinstance(captured["env"], dict)


def test_verify_binary_version_wraps_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    binary = tmp_path / "llama-server"

    def fail_start(*args: object, **kwargs: object) -> CommandOutput:
        raise CommandError("cannot execute")

    monkeypatch.setattr(prebuilt, "run_capture", fail_start)
    with pytest.raises(PrebuiltError, match="could not be executed for --version"):
        prebuilt._verify_binary_version(binary, is_executable=True)

    for output, detail in (
        (_output(2, stderr="boom"), "boom"),
        (_output(2, stdout="out only"), "out only"),
        (_output(2), "no output"),
    ):
        monkeypatch.setattr(prebuilt, "run_capture", lambda *a, __o=output, **k: __o)
        with pytest.raises(PrebuiltError, match="--version failed with exit code 2") as exc_info:
            prebuilt._verify_binary_version(binary, is_executable=True)
        assert detail in str(exc_info.value)


def _install_success_fakes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    build_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    monkeypatch.setattr(prebuilt, "binary_name", lambda: "llama-server")
    monkeypatch.setattr(
        prebuilt,
        "run_capture",
        lambda *a, **k: _output(0, stdout="llama-server version 123\n"),
    )
    calls: dict[str, Any] = {}

    def fake_download(
        url: str,
        destination: Path,
        *,
        expected_sha256: str,
        description: str | None = None,
    ) -> Path:
        calls["download"] = {
            "url": url,
            "destination": destination,
            "expected_sha256": expected_sha256,
            "description": description,
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"archive")
        return destination

    def fake_extract(archive: Path, destination: Path) -> None:
        calls["extract"] = (archive, destination)
        bin_dir = destination / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        binary = bin_dir / "llama-server"
        binary.write_text("binary", encoding="utf-8")
        if build_info is not None:
            (bin_dir / "BUILD-INFO.json").write_text(json.dumps(build_info), encoding="utf-8")

    monkeypatch.setattr(prebuilt, "download_file", fake_download)
    monkeypatch.setattr(prebuilt, "extract_archive_safely", fake_extract)
    return calls


def test_ensure_prebuilt_reuses_valid_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    asset = _asset()
    work_dir = tmp_path / "work"
    binary = work_dir / "prebuilt" / "linux-x86_64" / "extracted" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("", encoding="utf-8")
    previous_state = {
        "fingerprint": prebuilt_fingerprint(asset),
        "binary": str(binary),
        "custom": "kept",
    }
    monkeypatch.setattr(
        prebuilt,
        "download_file",
        lambda *a, **k: pytest.fail("should not download"),
    )

    outcome = ensure_prebuilt(
        work_dir=work_dir,
        asset=asset,
        versions=_versions(),
        force=False,
        previous_state=previous_state,
    )

    assert outcome == PrebuiltOutcome(
        binary=binary,
        bin_dir=binary.parent,
        state=previous_state,
    )


def test_ensure_prebuilt_downloads_extracts_and_validates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    asset = _asset()
    build_info = {
        "platform": "linux",
        "arch": "x86_64",
        "llama": {"commit": "e922afc6eaafefa3aafe1ef5a806643171b46841"},
    }
    calls = _install_success_fakes(monkeypatch, tmp_path, build_info=build_info)
    work_dir = tmp_path / "work"

    outcome = ensure_prebuilt(
        work_dir=work_dir,
        asset=asset,
        versions=_versions(),
        force=False,
        previous_state=None,
    )

    root = work_dir / "prebuilt" / "linux-x86_64"
    archive = root / asset.filename
    extract_dir = root / "extracted"
    assert calls["download"]["url"] == asset.url
    assert calls["download"]["destination"] == archive
    assert calls["download"]["expected_sha256"] == SHA
    assert calls["extract"] == (archive, extract_dir)
    assert outcome.binary == extract_dir / "bin" / "llama-server"
    assert outcome.bin_dir == outcome.binary.parent
    assert outcome.state["fingerprint"] == prebuilt_fingerprint(asset)
    assert outcome.state["asset_hash"] == SHA
    assert outcome.state["archive"] == str(archive)
    assert outcome.state["extract_dir"] == str(extract_dir)
    assert outcome.state["binary"] == str(outcome.binary)
    assert outcome.state["build_info"] == str(extract_dir / "bin" / "BUILD-INFO.json")
    assert outcome.state["verified_version"] == "llama-server version 123"
    assert isinstance(outcome.state["installed_at"], str)


def test_ensure_prebuilt_cached_archive_valid_is_kept(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    archive_bytes = b"cached"
    asset = _asset(sha256=hashlib.sha256(archive_bytes).hexdigest())
    calls: dict[str, Any] = {}
    _install_success_fakes(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    root = work_dir / "prebuilt" / "linux-x86_64"
    archive = root / asset.filename
    archive.parent.mkdir(parents=True)
    archive.write_bytes(archive_bytes)

    def recording_download(
        url: str,
        destination: Path,
        *,
        expected_sha256: str,
        description: str | None = None,
    ) -> Path:
        calls["download"] = True
        assert destination.exists()
        assert destination.read_bytes() == archive_bytes
        return destination

    monkeypatch.setattr(prebuilt, "download_file", recording_download)

    ensure_prebuilt(
        work_dir=work_dir,
        asset=asset,
        versions=_versions(),
        force=False,
        previous_state=None,
    )

    assert calls["download"] is True
    assert archive.read_bytes() == archive_bytes


def test_ensure_prebuilt_removes_invalid_cached_archive(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    asset = _asset(sha256=hashlib.sha256(b"expected").hexdigest())
    _install_success_fakes(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    root = work_dir / "prebuilt" / "linux-x86_64"
    archive = root / asset.filename
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"corrupt")
    removed: list[bool] = []
    original_download = prebuilt.download_file

    def recording_download(
        url: str,
        destination: Path,
        *,
        expected_sha256: str,
        description: str | None = None,
    ) -> Path:
        removed.append(not destination.exists())
        return original_download(
            url,
            destination,
            expected_sha256=expected_sha256,
            description=description,
        )

    monkeypatch.setattr(prebuilt, "download_file", recording_download)

    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.prebuilt"):
        ensure_prebuilt(
            work_dir=work_dir,
            asset=asset,
            versions=_versions(),
            force=False,
            previous_state=None,
        )

    assert removed == [True]
    assert "failed SHA-256 verification" in caplog.text


def test_ensure_prebuilt_reports_archive_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    asset = _asset()
    work_dir = tmp_path / "work"
    root = work_dir / "prebuilt" / "linux-x86_64"
    archive = root / asset.filename
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"data")

    def fail_hash(path: Path) -> str:
        raise OSError("unreadable")

    monkeypatch.setattr(prebuilt, "sha256_file", fail_hash)
    with pytest.raises(PrebuiltError, match="could not verify cached prebuilt archive"):
        ensure_prebuilt(
            work_dir=work_dir,
            asset=asset,
            versions=_versions(),
            force=False,
            previous_state=None,
        )

    monkeypatch.undo()
    asset = _asset(sha256=hashlib.sha256(b"other").hexdigest())
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_bytes(b"data")

    def fail_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        raise OSError("busy")

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    with pytest.raises(PrebuiltError, match="could not remove invalid cached archive"):
        ensure_prebuilt(
            work_dir=work_dir,
            asset=asset,
            versions=_versions(),
            force=False,
            previous_state=None,
        )


def test_ensure_prebuilt_reports_download_extract_and_cleanup_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    asset = _asset()
    work_dir = tmp_path / "work"

    def fail_download(*args: object, **kwargs: object) -> Path:
        raise DownloadError("network down")

    monkeypatch.setattr(prebuilt, "download_file", fail_download)
    with pytest.raises(PrebuiltError, match="could not download prebuilt release"):
        ensure_prebuilt(
            work_dir=work_dir,
            asset=asset,
            versions=_versions(),
            force=False,
            previous_state=None,
        )

    _install_success_fakes(monkeypatch, tmp_path)
    extract_dir = work_dir / "prebuilt" / "linux-x86_64" / "extracted"
    extract_dir.mkdir(parents=True)
    original_rmtree = prebuilt.shutil.rmtree

    def fail_rmtree(path: Path, *args: object, **kwargs: object) -> None:
        raise OSError("busy")

    monkeypatch.setattr(prebuilt.shutil, "rmtree", fail_rmtree)
    with pytest.raises(PrebuiltError, match="could not remove previous extraction"):
        ensure_prebuilt(
            work_dir=work_dir,
            asset=asset,
            versions=_versions(),
            force=False,
            previous_state=None,
        )

    monkeypatch.setattr(prebuilt.shutil, "rmtree", original_rmtree)

    def fail_extract(archive: Path, destination: Path) -> None:
        raise DownloadError("bad archive")

    monkeypatch.setattr(prebuilt, "extract_archive_safely", fail_extract)
    with pytest.raises(PrebuiltError, match="could not extract prebuilt archive"):
        ensure_prebuilt(
            work_dir=work_dir,
            asset=asset,
            versions=_versions(),
            force=False,
            previous_state=None,
        )


def test_ensure_prebuilt_reports_missing_binary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    asset = _asset()
    monkeypatch.setattr(prebuilt, "binary_name", lambda: "llama-server")
    monkeypatch.setattr(
        prebuilt,
        "download_file",
        lambda url, destination, **kwargs: destination,
    )

    def empty_extract(archive: Path, destination: Path) -> None:
        destination.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(prebuilt, "extract_archive_safely", empty_extract)

    with pytest.raises(PrebuiltError, match="does not contain llama-server"):
        ensure_prebuilt(
            work_dir=tmp_path / "work",
            asset=asset,
            versions=_versions(),
            force=False,
            previous_state=None,
        )


def test_ensure_prebuilt_posix_chmod_failure_skips_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    asset = _asset()
    _install_success_fakes(monkeypatch, tmp_path)
    monkeypatch.setattr(prebuilt.os, "name", "posix")
    monkeypatch.setattr(prebuilt.os, "access", lambda path, mode: False)

    def fail_chmod(self: Path, mode: int) -> None:
        raise OSError("chmod denied")

    monkeypatch.setattr(Path, "chmod", fail_chmod)

    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.prebuilt"):
        outcome = ensure_prebuilt(
            work_dir=tmp_path / "work",
            asset=asset,
            versions=_versions(),
            force=False,
            previous_state=None,
        )

    assert outcome.state["verified_version"] is None
    assert "could not mark prebuilt binary executable" in caplog.text


def test_ensure_prebuilt_windows_skips_chmod_and_verifies_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    asset = _asset()
    calls = _install_success_fakes(monkeypatch, tmp_path)
    monkeypatch.setattr(prebuilt.os, "name", "nt")
    captured_env: dict[str, str] = {}

    def fail_chmod(self: Path, mode: int) -> None:
        raise AssertionError("chmod should not run on Windows")

    def fake_capture(
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandOutput:
        if env is not None:
            captured_env.update(env)
        return _output(0, stdout="version")

    monkeypatch.setattr(Path, "chmod", fail_chmod)
    monkeypatch.setattr(prebuilt, "run_capture", fake_capture)

    outcome = ensure_prebuilt(
        work_dir=tmp_path / "work",
        asset=asset,
        versions=_versions(),
        force=False,
        previous_state=None,
    )

    assert calls["extract"][1].is_dir()
    assert outcome.state["verified_version"] == "version"
    assert captured_env["PATH"].startswith(f"{outcome.binary.parent}{os.pathsep}")
