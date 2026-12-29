"""Unit tests for patch verification and ordered application."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from glimmer_turbo_xt import patches
from glimmer_turbo_xt.commands import CommandOutput
from glimmer_turbo_xt.exceptions import CommandError, PatchError
from glimmer_turbo_xt.manifests import PatchEntry, PatchOrigin, PatchSeries
from glimmer_turbo_xt.patches import (
    VerifiedPatch,
    apply_patch_stage,
    patches_fingerprint,
    verify_patch_series,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_patch(root: Path, relative: str, content: bytes = b"diff --git a/x b/x\n") -> PatchEntry:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return PatchEntry(
        path=relative,
        sha256=_sha(content),
        purpose="test patch",
        origin=PatchOrigin(repository="https://example.com/repo", commit=None),
    )


def _series(*entries: PatchEntry, schema_version: int = 1) -> PatchSeries:
    return PatchSeries(schema_version=schema_version, patches=tuple(entries))


def _output(
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
    args: tuple[str, ...] = ("git",),
) -> CommandOutput:
    return CommandOutput(args=args, returncode=returncode, stdout=stdout, stderr=stderr)


def test_verify_patch_series_returns_order_and_lowercase_hashes(tmp_path: Path) -> None:
    first = _write_patch(tmp_path, "patches/one.patch", b"one\n")
    second = _write_patch(tmp_path, "patches/two.patch", b"two\n")
    second = PatchEntry(
        path=second.path,
        sha256=second.sha256.upper(),
        purpose=second.purpose,
        origin=second.origin,
    )

    verified = verify_patch_series(tmp_path, _series(first, second))

    assert [patch.relative_path for patch in verified] == [
        "patches/one.patch",
        "patches/two.patch",
    ]
    assert verified[0].path == (tmp_path / "patches/one.patch").resolve()
    assert verified[0].sha256 == first.sha256
    assert verified[1].sha256 == second.sha256.lower()


@pytest.mark.parametrize(
    "path",
    [
        "/absolute.patch",
        "C:\\absolute.patch",
        "C:/absolute.patch",
        "\\\\server\\share\\patch.patch",
        "../escape.patch",
        "..\\escape.patch",
        "patches/../../escape.patch",
        "",
    ],
)
def test_verify_patch_series_rejects_non_relative_paths(tmp_path: Path, path: str) -> None:
    entry = PatchEntry(path=path, sha256="0" * 64, purpose=None, origin=None)
    with pytest.raises(PatchError, match="must be relative to the repository root"):
        verify_patch_series(tmp_path, _series(entry))


def test_verify_patch_series_accepts_windows_separators_for_relative_paths(
    tmp_path: Path,
) -> None:
    entry = _write_patch(tmp_path, "patches/one.patch", b"one\n")
    windows_entry = PatchEntry(
        path="patches\\one.patch",
        sha256=entry.sha256,
        purpose=entry.purpose,
        origin=entry.origin,
    )

    verified = verify_patch_series(tmp_path, _series(windows_entry))

    assert [patch.relative_path for patch in verified] == ["patches\\one.patch"]
    assert verified[0].path == (tmp_path / "patches" / "one.patch").resolve()


def test_verify_patch_series_rejects_missing_file(tmp_path: Path) -> None:
    entry = PatchEntry(
        path="patches/missing.patch",
        sha256="0" * 64,
        purpose=None,
        origin=None,
    )

    with pytest.raises(PatchError, match="patch file is missing"):
        verify_patch_series(tmp_path, _series(entry))


def test_verify_patch_series_rejects_hash_mismatch(tmp_path: Path) -> None:
    _write_patch(tmp_path, "patches/one.patch", b"actual\n")
    entry = PatchEntry(
        path="patches/one.patch",
        sha256="0" * 64,
        purpose=None,
        origin=None,
    )

    with pytest.raises(PatchError, match=r"SHA-256 mismatch for patch patches/one\.patch"):
        verify_patch_series(tmp_path, _series(entry))


def test_verify_patch_series_wraps_hash_read_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = _write_patch(tmp_path, "patches/one.patch")

    def fail_hash(path: Path) -> str:
        raise OSError("permission denied")

    monkeypatch.setattr(patches, "sha256_file", fail_hash)

    with pytest.raises(PatchError, match=r"could not read patch file patches/one\.patch"):
        verify_patch_series(tmp_path, _series(entry))


def test_verify_patch_series_rejects_escaping_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "escape.patch").write_bytes(b"escape\n")
    root = tmp_path / "repo"
    (root / "patches").mkdir(parents=True)
    link = root / "patches" / "escape.patch"
    try:
        link.symlink_to(outside / "escape.patch")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")
    entry = PatchEntry(
        path="patches/escape.patch",
        sha256=_sha(b"escape\n"),
        purpose=None,
        origin=None,
    )

    with pytest.raises(PatchError, match="escapes the repository root"):
        verify_patch_series(root, _series(entry))


def test_patches_fingerprint_is_stable_and_order_sensitive() -> None:
    first = VerifiedPatch(Path("/a"), "patches/a.patch", "1" * 64)
    second = VerifiedPatch(Path("/b"), "patches/b.patch", "2" * 64)

    first_pass = patches_fingerprint([first, second])
    second_pass = patches_fingerprint([first, second])
    assert first_pass == second_pass
    assert patches_fingerprint([first, second]) != patches_fingerprint([second, first])
    assert patches_fingerprint([first]) != patches_fingerprint(
        [VerifiedPatch(Path("/a"), "patches/a.patch", "3" * 64)]
    )


def test_run_git_wraps_command_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_capture(*args: object, **kwargs: object) -> CommandOutput:
        raise CommandError("cannot start")

    monkeypatch.setattr(patches, "run_capture", fail_capture)

    with pytest.raises(PatchError, match="could not run git"):
        patches._run_git(Path("git"), ["status"], cwd=Path())


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (_output(stderr="err text", stdout="out text"), "err text"),
        (_output(stderr="", stdout="out text"), "out text"),
        (_output(returncode=7), "git exited with code 7"),
    ],
)
def test_git_detail_prefers_stderr_then_stdout(
    output: CommandOutput,
    expected: str,
) -> None:
    assert patches._git_detail(output) == expected


def test_reset_source_runs_reset_and_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_git(git: Path, args: list[str], *, cwd: Path) -> CommandOutput:
        calls.append(args)
        return _output()

    monkeypatch.setattr(patches, "_run_git", fake_git)

    patches._reset_source(Path("git"), Path("/source"))

    assert calls == [["reset", "--hard", "HEAD"], ["clean", "-fdq"]]


@pytest.mark.parametrize(
    ("responses", "match"),
    [
        ([_output(1, stderr="reset failed")], "could not reset managed llama.cpp source"),
        (
            [_output(), _output(1, stdout="clean failed")],
            "could not clean managed llama.cpp source",
        ),
    ],
)
def test_reset_source_reports_failures(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[CommandOutput],
    match: str,
) -> None:
    iterator = iter(responses)
    monkeypatch.setattr(
        patches,
        "_run_git",
        lambda git, args, *, cwd: next(iterator),
    )

    with pytest.raises(PatchError, match=match):
        patches._reset_source(Path("git"), Path("/source"))


def _verified(tmp_path: Path, relative: str = "patches/one.patch") -> VerifiedPatch:
    entry = _write_patch(tmp_path, relative)
    return VerifiedPatch(
        path=(tmp_path / relative).resolve(),
        relative_path=relative,
        sha256=entry.sha256,
    )


def test_apply_one_patch_skips_already_applied(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []
    patch = _verified(tmp_path)

    def fake_git(git: Path, args: list[str], *, cwd: Path) -> CommandOutput:
        calls.append(args)
        return _output()

    monkeypatch.setattr(patches, "_run_git", fake_git)

    patches._apply_one_patch(
        git=Path("git"),
        source_dir=tmp_path,
        source_commit="abc",
        patch=patch,
    )

    assert calls == [["apply", "--reverse", "--check", "--whitespace=nowarn", str(patch.path)]]


def test_apply_one_patch_reports_apply_check_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []
    patch = _verified(tmp_path)
    responses = iter(
        [
            _output(1),
            _output(1, stderr="patch does not apply"),
        ]
    )

    def fake_git(git: Path, args: list[str], *, cwd: Path) -> CommandOutput:
        calls.append(args)
        return next(responses)

    monkeypatch.setattr(patches, "_run_git", fake_git)

    with pytest.raises(
        PatchError,
        match=(
            r"patch patches/one.patch does not apply to llama\.cpp commit abc: "
            r"patch does not apply"
        ),
    ):
        patches._apply_one_patch(
            git=Path("git"),
            source_dir=tmp_path,
            source_commit="abc",
            patch=patch,
        )

    assert calls[-1] == ["apply", "--check", "--whitespace=nowarn", str(patch.path)]


def test_apply_one_patch_reports_apply_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    patch = _verified(tmp_path)
    responses = iter([_output(1), _output(0), _output(1, stderr="write failed")])
    monkeypatch.setattr(patches, "_run_git", lambda git, args, *, cwd: next(responses))

    with pytest.raises(PatchError, match="failed to apply cleanly: write failed"):
        patches._apply_one_patch(
            git=Path("git"),
            source_dir=tmp_path,
            source_commit="abc",
            patch=patch,
        )


def test_apply_one_patch_applies_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []
    patch = _verified(tmp_path)
    responses = iter([_output(1), _output(0), _output(0)])

    def fake_git(git: Path, args: list[str], *, cwd: Path) -> CommandOutput:
        calls.append(args)
        return next(responses)

    monkeypatch.setattr(patches, "_run_git", fake_git)

    patches._apply_one_patch(
        git=Path("git"),
        source_dir=tmp_path,
        source_commit="abc",
        patch=patch,
    )

    assert calls[-1] == ["apply", "--whitespace=nowarn", str(patch.path)]


def test_apply_verified_patches_resets_source_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    first = _verified(tmp_path, "patches/one.patch")
    second = _verified(tmp_path, "patches/two.patch")
    applied: list[str] = []
    resets: list[Path] = []

    def fake_apply_one(
        *,
        git: Path,
        source_dir: Path,
        source_commit: str,
        patch: VerifiedPatch,
    ) -> None:
        applied.append(patch.relative_path)
        if patch.relative_path.endswith("two.patch"):
            raise PatchError("boom")

    def fake_reset(git: Path, source_dir: Path) -> None:
        resets.append(source_dir)

    monkeypatch.setattr(patches, "_apply_one_patch", fake_apply_one)
    monkeypatch.setattr(patches, "_reset_source", fake_reset)

    with pytest.raises(PatchError, match="boom"):
        patches._apply_verified_patches(
            git=Path("git"),
            source_dir=tmp_path,
            source_commit="abc",
            verified=[first, second],
        )

    assert applied == ["patches/one.patch", "patches/two.patch"]
    assert resets == [tmp_path]


def test_apply_verified_patches_logs_reset_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    patch = _verified(tmp_path)

    def fail_apply(**kwargs: object) -> None:
        raise PatchError("apply failed")

    def fail_reset(git: Path, source_dir: Path) -> None:
        raise PatchError("reset failed")

    monkeypatch.setattr(patches, "_apply_one_patch", fail_apply)
    monkeypatch.setattr(patches, "_reset_source", fail_reset)

    with (
        caplog.at_level("WARNING", logger="glimmer_turbo_xt.patches"),
        pytest.raises(PatchError, match="apply failed"),
    ):
        patches._apply_verified_patches(
            git=Path("git"),
            source_dir=tmp_path,
            source_commit="abc",
            verified=[patch],
        )

    assert "could not reset managed source after failure: reset failed" in caplog.text


def test_apply_patch_stage_stock_resets_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    resets: list[Path] = []
    monkeypatch.setattr(patches, "_reset_source", lambda git, source_dir: resets.append(source_dir))

    state = apply_patch_stage(
        repo_root=tmp_path,
        source_dir=tmp_path / "source",
        source_commit="abc",
        series=_series(),
        stock=True,
        force=False,
        previous_state=None,
        git=Path("git"),
    )

    assert resets == [tmp_path / "source"]
    assert state["stock"] is True
    assert state["series_hash"] is None
    assert state["entries"] == []
    assert state["source_commit"] == "abc"
    assert isinstance(state["applied_at"], str)
    assert state["fingerprint"] == patches.sha256_json({"stock": True, "entries": []})


def test_apply_patch_stage_applies_and_records_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    entry = _write_patch(tmp_path, "patches/one.patch", b"one\n")
    verified = verify_patch_series(tmp_path, _series(entry))
    actions: list[str] = []

    monkeypatch.setattr(patches, "_reset_source", lambda git, source_dir: actions.append("reset"))

    def fake_apply(**kwargs: object) -> None:
        actions.append("apply")

    monkeypatch.setattr(patches, "_apply_verified_patches", fake_apply)

    state = apply_patch_stage(
        repo_root=tmp_path,
        source_dir=tmp_path / "source",
        source_commit="abc",
        series=_series(entry),
        stock=False,
        force=False,
        previous_state=None,
        git=Path("git"),
    )

    assert actions == ["reset", "apply"]
    assert state["stock"] is False
    assert state["series_hash"] == patches_fingerprint(verified)
    assert state["entries"] == [{"path": "patches/one.patch", "sha256": _sha(b"one\n")}]
    assert state["fingerprint"] == patches.sha256_json(
        {"stock": False, "entries": state["entries"]}
    )
    assert state["source_commit"] == "abc"


@pytest.mark.parametrize(
    "previous",
    [
        {"stock": True, "series_hash": None, "source_commit": "abc"},
        {"stock": False, "series_hash": "wrong", "source_commit": "abc"},
        {"stock": False, "series_hash": None, "source_commit": "abc"},
        {"stock": False, "series_hash": "__MATCH__", "source_commit": "other"},
    ],
)
def test_apply_patch_stage_resets_when_previous_state_mismatches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    previous: dict[str, Any],
) -> None:
    entry = _write_patch(tmp_path, "patches/one.patch", b"one\n")
    series = _series(entry)
    verified = verify_patch_series(tmp_path, series)
    match_hash = patches_fingerprint(verified)
    if previous["series_hash"] == "__MATCH__":
        previous["series_hash"] = match_hash
    elif previous["series_hash"] is None and previous["stock"] is False:
        pass
    actions: list[str] = []
    monkeypatch.setattr(patches, "_reset_source", lambda git, source_dir: actions.append("reset"))
    monkeypatch.setattr(
        patches,
        "_apply_verified_patches",
        lambda **kwargs: actions.append("apply"),
    )

    apply_patch_stage(
        repo_root=tmp_path,
        source_dir=tmp_path / "source",
        source_commit="abc",
        series=series,
        stock=False,
        force=False,
        previous_state=previous,
        git=Path("git"),
    )

    assert actions == ["reset", "apply"]


@pytest.mark.parametrize("force", [False, True])
def test_apply_patch_stage_skips_when_state_matches_unless_forced(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    force: bool,
) -> None:
    entry = _write_patch(tmp_path, "patches/one.patch", b"one\n")
    series = _series(entry)
    verified = verify_patch_series(tmp_path, series)
    actions: list[str] = []
    monkeypatch.setattr(patches, "_reset_source", lambda git, source_dir: actions.append("reset"))
    monkeypatch.setattr(
        patches,
        "_apply_verified_patches",
        lambda **kwargs: actions.append("apply"),
    )
    previous = {
        "stock": False,
        "series_hash": patches_fingerprint(verified),
        "source_commit": "abc",
        "applied_at": "2026-01-01T00:00:00+00:00",
    }

    state = apply_patch_stage(
        repo_root=tmp_path,
        source_dir=tmp_path / "source",
        source_commit="abc",
        series=series,
        stock=False,
        force=force,
        previous_state=previous,
        git=Path("git"),
    )

    assert actions == (["reset", "apply"] if force else [])
    assert state["stock"] is False
    assert state["series_hash"] == previous["series_hash"]
    if force:
        assert state["applied_at"] != previous["applied_at"]
    else:
        assert state["applied_at"] == previous["applied_at"]


def test_apply_patch_stage_skip_generates_applied_at_when_previous_invalid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    entry = _write_patch(tmp_path, "patches/one.patch", b"one\n")
    series = _series(entry)
    verified = verify_patch_series(tmp_path, series)
    monkeypatch.setattr(patches, "_reset_source", lambda git, source_dir: None)
    monkeypatch.setattr(patches, "_apply_verified_patches", lambda **kwargs: None)
    previous = {
        "stock": False,
        "series_hash": patches_fingerprint(verified),
        "source_commit": "abc",
        "applied_at": 123,
    }

    state = apply_patch_stage(
        repo_root=tmp_path,
        source_dir=tmp_path / "source",
        source_commit="abc",
        series=series,
        stock=False,
        force=False,
        previous_state=previous,
        git=Path("git"),
    )

    assert isinstance(state["applied_at"], str)


def test_apply_patch_stage_propagates_verification_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    entry = PatchEntry(path="missing.patch", sha256="0" * 64, purpose=None, origin=None)
    monkeypatch.setattr(patches, "_reset_source", lambda git, source_dir: None)

    with pytest.raises(PatchError, match="patch file is missing"):
        apply_patch_stage(
            repo_root=tmp_path,
            source_dir=tmp_path / "source",
            source_commit="abc",
            series=_series(entry),
            stock=False,
            force=False,
            previous_state=None,
            git=Path("git"),
        )
