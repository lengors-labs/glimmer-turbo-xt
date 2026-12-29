"""Tests for llama.cpp source resolution and worktree management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from glimmer_turbo_xt import source
from glimmer_turbo_xt.commands import CommandOutput
from glimmer_turbo_xt.exceptions import CommandError, SourceError
from glimmer_turbo_xt.manifests import LlamaCppPin, VersionsManifest
from glimmer_turbo_xt.source import (
    SourceInfo,
    cleanup_managed_source,
    managed_source_dir,
    resolve_source,
)

PINNED = "e922afc6eaafefa3aafe1ef5a806643171b46841"
OTHER_SHA = "b" * 40
REPOSITORY = "https://github.com/ggml-org/llama.cpp"


def _out(
    returncode: int = 0, stdout: str = "", stderr: str = "", args: tuple[str, ...] = ("git",)
) -> CommandOutput:
    return CommandOutput(args=args, returncode=returncode, stdout=stdout, stderr=stderr)


def _versions(commit: str = PINNED) -> VersionsManifest:
    return VersionsManifest(
        schema_version=1,
        llama_cpp=LlamaCppPin(repository=REPOSITORY, commit=commit),
        models={},
        releases=None,
    )


def _source_info(tmp_path: Path) -> SourceInfo:
    return SourceInfo(
        path=tmp_path / "llama.cpp",
        commit=PINNED,
        ref="pinned",
        requested_ref="pinned",
        repository=REPOSITORY,
        kind="remote",
        origin_path="/origin",
        reused=True,
    )


def test_source_info_to_state_and_managed_dir(tmp_path: Path) -> None:
    info = _source_info(tmp_path)

    state = info.to_state()
    first = state["fingerprint"]
    second = info.to_state()["fingerprint"]

    assert state["kind"] == "remote"
    assert state["repository"] == REPOSITORY
    assert state["requested_ref"] == "pinned"
    assert state["ref"] == "pinned"
    assert state["resolved_commit"] == PINNED
    assert state["path"] == str(tmp_path / "llama.cpp")
    assert state["origin_path"] == "/origin"
    assert isinstance(state["resolved_at"], str)
    assert first == second
    assert len(str(first)) == 64
    assert managed_source_dir(tmp_path) == tmp_path / "work" / "llama.cpp"


def test_run_git_wraps_command_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_capture(*args: object, **kwargs: object) -> CommandOutput:
        raise CommandError("cannot start")

    monkeypatch.setattr(source, "run_capture", fail_capture)

    with pytest.raises(SourceError, match="could not run git"):
        source._run_git(Path("git"), ["status"])


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (_out(stderr="err", stdout="out"), "err"),
        (_out(stderr="", stdout="out"), "out"),
        (_out(returncode=4), "git exited with code 4"),
    ],
)
def test_git_error_helper(output: CommandOutput, expected: str) -> None:
    assert source._git_error(output) == expected


def test_git_output_and_checked_helpers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(source, "_run_git", lambda *a, **k: _out(stdout=" value \n"))
    assert source._git_output(Path("git"), ["rev-parse", "HEAD"]) == "value"

    monkeypatch.setattr(source, "_run_git", lambda *a, **k: _out(returncode=1))
    assert source._git_output(Path("git"), ["rev-parse", "HEAD"]) is None
    monkeypatch.setattr(source, "_run_git", lambda *a, **k: _out(stdout="   \n"))
    assert source._git_output(Path("git"), ["rev-parse", "HEAD"]) is None

    monkeypatch.setattr(source, "_run_git", lambda *a, **k: _out(returncode=2, stderr="bad"))
    with pytest.raises(SourceError, match="context: bad"):
        source._git_checked(Path("git"), ["status"], context="context")

    monkeypatch.setattr(source, "_run_git", lambda *a, **k: _out(stdout="ok"))
    assert source._git_checked(Path("git"), ["status"], context="context").stdout == "ok"


def test_git_common_dir_resolves_or_returns_none(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    common_dir = tmp_path / "repo" / ".git"
    monkeypatch.setattr(
        source,
        "_git_output",
        lambda *a, **k: str(common_dir),
    )
    assert source._git_common_dir(Path("git"), tmp_path) == common_dir.resolve()

    monkeypatch.setattr(source, "_git_output", lambda *a, **k: None)
    assert source._git_common_dir(Path("git"), tmp_path) is None

    monkeypatch.setattr(source, "_git_output", lambda *a, **k: str(common_dir))
    original_resolve = Path.resolve

    def fail_resolve(self: Path, *args: Any, **kwargs: Any) -> Path:
        if self == common_dir:
            raise OSError("cannot resolve")
        return original_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", fail_resolve)
    assert source._git_common_dir(Path("git"), tmp_path) is None


def test_cleanup_managed_source_missing_and_plain_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    cleanup_managed_source(missing)
    assert not missing.exists()

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "file").write_text("", encoding="utf-8")
    cleanup_managed_source(plain, git=Path("git"))
    assert not plain.exists()


def test_cleanup_managed_source_without_git_removes_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: /repo/.git/worktrees/x", encoding="utf-8")
    monkeypatch.setattr(source.shutil, "which", lambda name: None)

    cleanup_managed_source(worktree)

    assert not worktree.exists()


def test_cleanup_managed_source_worktree_remove_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: x", encoding="utf-8")
    calls: list[list[str]] = []
    common_dir = tmp_path / "repo" / ".git"
    monkeypatch.setattr(source, "_git_common_dir", lambda git, path: common_dir)

    def fake_run_git(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        calls.append(args)
        source.shutil.rmtree(worktree)
        return _out()

    monkeypatch.setattr(source, "_run_git", fake_run_git)

    cleanup_managed_source(worktree, git=Path("git"))

    assert calls == [["-C", str(common_dir.parent), "worktree", "remove", "--force", str(worktree)]]
    assert not worktree.exists()


def test_cleanup_managed_source_prunes_when_worktree_remove_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: x", encoding="utf-8")
    calls: list[list[str]] = []
    common_dir = tmp_path / "repo" / "bare.git"
    monkeypatch.setattr(source, "_git_common_dir", lambda git, path: common_dir)

    def fake_run_git(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        calls.append(args)
        return _out(returncode=1)

    monkeypatch.setattr(source, "_run_git", fake_run_git)

    def fail_rmtree(path: Path) -> None:
        raise OSError("busy")

    monkeypatch.setattr(source.shutil, "rmtree", fail_rmtree)

    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.source"):
        cleanup_managed_source(worktree, git=Path("git"))

    assert calls == [
        ["-C", str(common_dir), "worktree", "remove", "--force", str(worktree)],
        ["-C", str(common_dir), "worktree", "prune"],
    ]
    assert "could not remove managed source directory" in caplog.text


def test_cleanup_managed_source_rmtree_when_no_common_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: x", encoding="utf-8")
    monkeypatch.setattr(source, "_git_common_dir", lambda git, path: None)

    cleanup_managed_source(worktree, git=Path("git"))

    assert not worktree.exists()


def test_parse_ls_remote_and_peeled_sha() -> None:
    stdout = "sha1\trefs/tags/v1\n\nbadline\n  sha2\trefs/tags/v1^{}  \n"
    entries = source._parse_ls_remote(stdout)

    assert entries == [
        ("sha1", "refs/tags/v1"),
        ("sha2", "refs/tags/v1^{}"),
    ]
    assert source._peeled_sha(entries, "refs/tags/v1") == "sha2"
    assert source._peeled_sha([("sha1", "refs/tags/v1")], "refs/tags/v1") == "sha1"
    assert source._peeled_sha([], "refs/tags/v1") is None


def test_peel_tag_commit_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(source, "_ls_remote", lambda *a, **k: _out(returncode=1))
    assert (
        source._peel_tag_commit(Path("git"), REPOSITORY, "refs/tags/v1", "fallback") == "fallback"
    )

    monkeypatch.setattr(
        source,
        "_ls_remote",
        lambda *a, **k: _out(stdout="tagsha\trefs/tags/v1\npeeled\trefs/tags/v1^{}\n"),
    )
    assert source._peel_tag_commit(Path("git"), REPOSITORY, "refs/tags/v1", "fallback") == "peeled"

    monkeypatch.setattr(source, "_ls_remote", lambda *a, **k: _out(stdout="tagsha\trefs/tags/v1\n"))
    assert source._peel_tag_commit(Path("git"), REPOSITORY, "refs/tags/v1", "fallback") == "tagsha"

    monkeypatch.setattr(source, "_ls_remote", lambda *a, **k: _out(stdout=""))
    assert (
        source._peel_tag_commit(Path("git"), REPOSITORY, "refs/tags/v1", "fallback") == "fallback"
    )


def test_resolve_remote_ref_sha_and_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SourceError, match="internal error"):
        source._resolve_remote_ref(Path("git"), REPOSITORY, "pinned")

    sha = "A" * 40
    assert source._resolve_remote_ref(Path("git"), REPOSITORY, sha) == (
        sha.lower(),
        sha.lower(),
        sha.lower(),
    )


def test_resolve_remote_ref_latest_with_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_ls_remote(
        git: Path,
        repository: str,
        *patterns: str,
        **kwargs: Any,
    ) -> CommandOutput:
        calls.append(tuple(kwargs.get("extra_args", ())) + patterns)
        return _out(stdout="tagsha\trefs/tags/b9999\n")

    monkeypatch.setattr(source, "_ls_remote", fake_ls_remote)
    monkeypatch.setattr(
        source,
        "_peel_tag_commit",
        lambda git, repo, tag_ref, fallback: f"peeled-{tag_ref}",
    )

    assert source._resolve_remote_ref(Path("git"), REPOSITORY, "latest") == (
        "b9999",
        "refs/tags/b9999",
        "peeled-refs/tags/b9999",
    )
    assert calls == [("--tags", "--refs", "--sort=-v:refname")]


def test_resolve_remote_ref_latest_falls_back_to_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_ls_remote(
        git: Path,
        repository: str,
        *patterns: str,
        **kwargs: Any,
    ) -> CommandOutput:
        extra = tuple(kwargs.get("extra_args", ()))
        if extra == ("--tags", "--refs", "--sort=-v:refname"):
            return _out(stdout="")
        if patterns == ("HEAD",):
            return _out(stdout=f"{OTHER_SHA}\tHEAD\n")
        raise AssertionError((patterns, extra))

    monkeypatch.setattr(source, "_ls_remote", fake_ls_remote)

    assert source._resolve_remote_ref(Path("git"), REPOSITORY, "latest") == (
        "HEAD",
        "HEAD",
        OTHER_SHA,
    )


def test_resolve_remote_ref_latest_non_tag_entry_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_ls_remote(
        git: Path,
        repository: str,
        *patterns: str,
        **kwargs: Any,
    ) -> CommandOutput:
        return _out(stdout=f"{OTHER_SHA}\tHEAD\n")

    monkeypatch.setattr(source, "_ls_remote", fake_ls_remote)

    assert source._resolve_remote_ref(Path("git"), REPOSITORY, "latest") == (
        "HEAD",
        "HEAD",
        OTHER_SHA,
    )


@pytest.mark.parametrize(
    ("tags_result", "head_result", "match"),
    [
        (
            _out(returncode=2, stderr="tags error"),
            _out(returncode=2, stderr="head error"),
            "tags error",
        ),
        (
            _out(stdout=""),
            _out(returncode=2, stderr="head error"),
            "head error",
        ),
        (
            _out(stdout=""),
            _out(stdout=""),
            "could not resolve HEAD",
        ),
    ],
)
def test_resolve_remote_ref_latest_errors(
    monkeypatch: pytest.MonkeyPatch,
    tags_result: CommandOutput,
    head_result: CommandOutput,
    match: str,
) -> None:
    def fake_ls_remote(
        git: Path,
        repository: str,
        *patterns: str,
        **kwargs: Any,
    ) -> CommandOutput:
        if kwargs.get("extra_args"):
            return tags_result
        return head_result

    monkeypatch.setattr(source, "_ls_remote", fake_ls_remote)

    with pytest.raises(SourceError, match=match):
        source._resolve_remote_ref(Path("git"), REPOSITORY, "latest")


def test_resolve_remote_ref_explicit_refs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        source,
        "_ls_remote",
        lambda *a, **k: _out(
            stdout=f"{OTHER_SHA}\trefs/pull/1/head\npeeled\trefs/pull/1/head^{{}}\n"
        ),
    )
    assert source._resolve_remote_ref(Path("git"), REPOSITORY, "refs/pull/1/head") == (
        "refs/pull/1/head",
        "refs/pull/1/head",
        "peeled",
    )

    monkeypatch.setattr(source, "_ls_remote", lambda *a, **k: _out(returncode=1))
    assert source._resolve_remote_ref(Path("git"), REPOSITORY, "refs/pull/1/head") == (
        "refs/pull/1/head",
        "refs/pull/1/head",
        None,
    )


def test_resolve_remote_ref_tags_and_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        source,
        "_ls_remote",
        lambda *a, **k: _out(stdout="tagsha\trefs/tags/b1\npeeled\trefs/tags/b1^{}\n"),
    )
    assert source._resolve_remote_ref(Path("git"), REPOSITORY, "b1") == (
        "b1",
        "refs/tags/b1",
        "peeled",
    )

    monkeypatch.setattr(
        source,
        "_ls_remote",
        lambda *a, **k: _out(stdout="branchsha\trefs/heads/main\n"),
    )
    assert source._resolve_remote_ref(Path("git"), REPOSITORY, "main") == (
        "main",
        "refs/heads/main",
        "branchsha",
    )

    monkeypatch.setattr(source, "_ls_remote", lambda *a, **k: _out(stdout=""))
    with pytest.raises(SourceError, match="was not found"):
        source._resolve_remote_ref(Path("git"), REPOSITORY, "main")

    monkeypatch.setattr(source, "_ls_remote", lambda *a, **k: _out(returncode=1, stderr="nope"))
    with pytest.raises(SourceError, match=r"could not resolve llama\.cpp ref"):
        source._resolve_remote_ref(Path("git"), REPOSITORY, "main")


def test_is_standalone_git_repo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "repo"
    path.mkdir()
    assert source._is_standalone_git_repo(Path("git"), path) is False

    (path / ".git").mkdir()
    monkeypatch.setattr(source, "_git_output", lambda *a, **k: "false")
    assert source._is_standalone_git_repo(Path("git"), path) is False

    monkeypatch.setattr(source, "_git_output", lambda *a, **k: "true")
    assert source._is_standalone_git_repo(Path("git"), path) is True


def test_remote_skip_matches_checks_all_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    managed = tmp_path / "managed"
    (managed / ".git").mkdir(parents=True)
    (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")

    def fake_git_output(git: Path, args: list[str], *, cwd: Path | None = None) -> str | None:
        if args == ["rev-parse", "HEAD"]:
            return PINNED
        return "true"

    monkeypatch.setattr(source, "_git_output", fake_git_output)
    previous: dict[str, Any] = {
        "kind": "remote",
        "repository": REPOSITORY,
        "requested_ref": "pinned",
        "ref": "pinned",
        "resolved_commit": PINNED,
    }

    def check(previous_state: dict[str, Any] | None) -> bool:
        return source._remote_skip_matches(
            git=Path("git"),
            managed=managed,
            previous_state=previous_state,
            repository=REPOSITORY,
            llama_ref="pinned",
            resolved_label="pinned",
            target_commit=PINNED,
        )

    assert check(previous) is True
    assert check(None) is False
    for key, value in (
        ("kind", "other"),
        ("repository", "other"),
        ("requested_ref", "other"),
        ("ref", "other"),
        ("resolved_commit", "other"),
    ):
        mismatched = dict(previous)
        mismatched[key] = value
        assert check(mismatched) is False

    (managed / "CMakeLists.txt").unlink()
    assert check(previous) is False
    (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")

    monkeypatch.setattr(source, "_git_output", lambda *a, **k: OTHER_SHA)
    assert check(previous) is False


def _make_managed_repo(work_dir: Path) -> Path:
    managed = managed_source_dir(work_dir)
    (managed / ".git").mkdir(parents=True)
    (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
    return managed


def test_resolve_remote_source_reuses_matching_checkout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    managed = _make_managed_repo(work_dir)

    def fake_git_output(git: Path, args: list[str], *, cwd: Path | None = None) -> str | None:
        if args == ["rev-parse", "HEAD"]:
            return PINNED
        return "true"

    monkeypatch.setattr(source, "_git_output", fake_git_output)
    monkeypatch.setattr(source, "_run_git", lambda *a, **k: pytest.fail("should not run git"))
    previous = {
        "kind": "remote",
        "repository": REPOSITORY,
        "requested_ref": "pinned",
        "ref": "pinned",
        "resolved_commit": PINNED,
    }

    info = source._resolve_remote_source(
        git=Path("git"),
        work_dir=work_dir,
        versions=_versions(),
        llama_ref="pinned",
        force=False,
        previous_state=previous,
    )

    assert info == SourceInfo(
        path=managed,
        commit=PINNED,
        ref="pinned",
        requested_ref="pinned",
        repository=REPOSITORY,
        kind="remote",
        reused=True,
    )


def test_resolve_remote_source_fresh_pinned_fetch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)
    calls: list[list[str]] = []

    def fake_run_git(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        calls.append(args)
        if args[0] == "init":
            managed.mkdir(parents=True, exist_ok=True)
        if args[0] == "fetch":
            managed.mkdir(parents=True, exist_ok=True)
            (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
        if args == ["rev-parse", "HEAD"]:
            return _out(stdout=f"{PINNED}\n")
        return _out()

    monkeypatch.setattr(source, "_run_git", fake_run_git)

    info = source._resolve_remote_source(
        git=Path("git"),
        work_dir=work_dir,
        versions=_versions(),
        llama_ref="pinned",
        force=False,
        previous_state=None,
    )

    assert info.path == managed
    assert info.commit == PINNED
    assert info.ref == "pinned"
    assert info.kind == "remote"
    assert info.reused is False
    assert ["init", "-q", str(managed)] in calls
    assert ["fetch", "--depth", "1", "--force", REPOSITORY, PINNED] in calls
    assert [
        "-c",
        "advice.detachedHead=false",
        "checkout",
        "--force",
        "--detach",
        "FETCH_HEAD",
    ] in calls
    assert ["reset", "--hard", "HEAD"] in calls
    assert ["clean", "-fdq"] in calls


def test_resolve_remote_source_fetch_retries_without_depth(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)
    calls: list[list[str]] = []

    def fake_run_git(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        calls.append(args)
        if args[0] == "fetch":
            managed.mkdir(parents=True, exist_ok=True)
            (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
            if "--depth" in args:
                return _out(returncode=1)
            return _out()
        if args == ["rev-parse", "HEAD"]:
            return _out(stdout=f"{PINNED}\n")
        return _out()

    monkeypatch.setattr(source, "_run_git", fake_run_git)

    info = source._resolve_remote_source(
        git=Path("git"),
        work_dir=work_dir,
        versions=_versions(),
        llama_ref="pinned",
        force=False,
        previous_state=None,
    )

    assert info.commit == PINNED
    assert ["fetch", "--force", REPOSITORY, PINNED] in calls


def test_resolve_remote_source_fetch_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)

    def fake_run_git(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        if args[0] == "init":
            managed.mkdir(parents=True, exist_ok=True)
            return _out()
        if args[0] == "fetch":
            return _out(returncode=1, stderr="fetch failed")
        return _out()

    monkeypatch.setattr(source, "_run_git", fake_run_git)

    with pytest.raises(SourceError, match=r"failed to fetch llama\.cpp ref"):
        source._resolve_remote_source(
            git=Path("git"),
            work_dir=work_dir,
            versions=_versions(),
            llama_ref="pinned",
            force=False,
            previous_state=None,
        )


def test_resolve_remote_source_init_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"

    monkeypatch.setattr(
        source,
        "_run_git",
        lambda *a, **k: _out(returncode=1, stderr="init failed"),
    )

    with pytest.raises(SourceError, match=r"could not initialize llama\.cpp checkout"):
        source._resolve_remote_source(
            git=Path("git"),
            work_dir=work_dir,
            versions=_versions(),
            llama_ref="pinned",
            force=False,
            previous_state=None,
        )


def _run_fetch_scenario(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    override: dict[tuple[str, ...], CommandOutput] | None = None,
    create_cmake: bool = True,
    head_output: str | None = PINNED,
) -> SourceInfo:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)
    overrides = override or {}

    def fake_run_git(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        key = tuple(args)
        if key in overrides:
            return overrides[key]
        if args[0] == "fetch":
            managed.mkdir(parents=True, exist_ok=True)
            if create_cmake:
                (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
            return _out()
        if args == ["rev-parse", "HEAD"]:
            return (
                _out(stdout=f"{head_output}\n") if head_output is not None else _out(returncode=1)
            )
        return _out()

    monkeypatch.setattr(source, "_run_git", fake_run_git)
    return source._resolve_remote_source(
        git=Path("git"),
        work_dir=work_dir,
        versions=_versions(),
        llama_ref="pinned",
        force=False,
        previous_state=None,
    )


@pytest.mark.parametrize(
    ("override", "match"),
    [
        (
            {
                (
                    "-c",
                    "advice.detachedHead=false",
                    "checkout",
                    "--force",
                    "--detach",
                    "FETCH_HEAD",
                ): _out(returncode=1, stderr="checkout failed")
            },
            "could not check out llama.cpp FETCH_HEAD",
        ),
        (
            {("reset", "--hard", "HEAD"): _out(returncode=1, stderr="reset failed")},
            "could not reset managed llama.cpp source: reset failed",
        ),
        (
            {("clean", "-fdq"): _out(returncode=1, stderr="clean failed")},
            "could not clean managed llama.cpp source: clean failed",
        ),
    ],
)
def test_resolve_remote_source_command_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    override: dict[tuple[str, ...], CommandOutput],
    match: str,
) -> None:
    with pytest.raises(SourceError, match=match):
        _run_fetch_scenario(monkeypatch, tmp_path, override=override)


@pytest.mark.parametrize(
    ("head_output", "match"),
    [
        (None, "could not determine checked-out llama.cpp commit"),
        ("not-a-sha", "could not determine checked-out llama.cpp commit"),
        (OTHER_SHA, "pinned llama.cpp commit mismatch"),
    ],
)
def test_resolve_remote_source_commit_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    head_output: str | None,
    match: str,
) -> None:
    with pytest.raises(SourceError, match=match):
        _run_fetch_scenario(monkeypatch, tmp_path, head_output=head_output)


def test_resolve_remote_source_requires_cmake(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with pytest.raises(SourceError, match=r"does not contain CMakeLists\.txt"):
        _run_fetch_scenario(monkeypatch, tmp_path, create_cmake=False)


def test_resolve_remote_source_cleans_stale_managed_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)
    managed.mkdir(parents=True)
    (managed / "stale.txt").write_text("stale", encoding="utf-8")

    info = _run_fetch_scenario(monkeypatch, tmp_path)

    assert info.commit == PINNED
    assert not (managed / "stale.txt").exists()
    assert (managed / "CMakeLists.txt").is_file()


def test_resolve_remote_source_reports_stale_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)
    managed.mkdir(parents=True)
    monkeypatch.setattr(source, "cleanup_managed_source", lambda path, git=None: None)

    with pytest.raises(SourceError, match="could not remove stale managed source directory"):
        source._resolve_remote_source(
            git=Path("git"),
            work_dir=work_dir,
            versions=_versions(),
            llama_ref="pinned",
            force=False,
            previous_state=None,
        )


def test_resolve_remote_source_detached_ref_moved_logs_debug(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)
    monkeypatch.setattr(
        source,
        "_resolve_remote_ref",
        lambda git, repository, llama_ref: ("main", "refs/heads/main", "a" * 40),
    )

    def fake_run_git(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        if args[0] == "fetch":
            managed.mkdir(parents=True, exist_ok=True)
            (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
            return _out()
        if args == ["rev-parse", "HEAD"]:
            return _out(stdout=f"{OTHER_SHA}\n")
        return _out()

    monkeypatch.setattr(source, "_run_git", fake_run_git)

    with caplog.at_level("DEBUG", logger="glimmer_turbo_xt.source"):
        info = source._resolve_remote_source(
            git=Path("git"),
            work_dir=work_dir,
            versions=_versions(),
            llama_ref="main",
            force=False,
            previous_state=None,
        )

    assert info.commit == OTHER_SHA
    assert info.requested_ref == "main"
    assert info.ref == "main"
    assert "resolved ref moved between ls-remote and fetch" in caplog.text


def test_resolve_remote_source_detached_ref_without_known_commit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)
    monkeypatch.setattr(
        source,
        "_resolve_remote_ref",
        lambda git, repository, llama_ref: ("refs/pull/1/head", "refs/pull/1/head", None),
    )

    def fake_run_git(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        if args[0] == "fetch":
            managed.mkdir(parents=True, exist_ok=True)
            (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
            return _out()
        if args == ["rev-parse", "HEAD"]:
            return _out(stdout=f"{OTHER_SHA}\n")
        return _out()

    monkeypatch.setattr(source, "_run_git", fake_run_git)

    info = source._resolve_remote_source(
        git=Path("git"),
        work_dir=work_dir,
        versions=_versions(),
        llama_ref="refs/pull/1/head",
        force=False,
        previous_state=None,
    )

    assert info.commit == OTHER_SHA


def test_validate_llama_path_success_and_force_dirty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    checkout = (tmp_path / "checkout").resolve()
    checkout.mkdir()
    (checkout / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
    responses: dict[tuple[str, ...], CommandOutput] = {
        ("rev-parse", "--is-inside-work-tree"): _out(stdout="true\n"),
        ("rev-parse", "--show-toplevel"): _out(stdout=f"{checkout}\n"),
        ("status", "--porcelain", "--untracked-files=no"): _out(stdout=""),
        ("rev-parse", "HEAD"): _out(stdout=f"{PINNED.upper()}\n"),
    }

    def fake_run_git(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        return responses[tuple(args)]

    monkeypatch.setattr(source, "_run_git", fake_run_git)
    assert source._validate_llama_path(Path("git"), checkout, force=False) == PINNED

    responses[("status", "--porcelain", "--untracked-files=no")] = _out(stdout=" M file\n")
    with pytest.raises(SourceError, match="has uncommitted tracked changes"):
        source._validate_llama_path(Path("git"), checkout, force=False)

    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.source"):
        assert source._validate_llama_path(Path("git"), checkout, force=True) == PINNED
    assert "ignoring uncommitted changes" in caplog.text


@pytest.mark.parametrize(
    ("setup", "responses", "match"),
    [
        ("missing_dir", {}, "is not an existing directory"),
        ("missing_cmake", {}, "missing CMakeLists.txt"),
        (
            "ok",
            {("rev-parse", "--is-inside-work-tree"): _out(returncode=1)},
            "is not a Git checkout",
        ),
        (
            "ok",
            {("rev-parse", "--is-inside-work-tree"): _out(stdout="false")},
            "is not a Git checkout",
        ),
        (
            "ok",
            {("rev-parse", "--show-toplevel"): _out(returncode=1)},
            "must point to the repository root",
        ),
        (
            "ok",
            {
                ("status", "--porcelain", "--untracked-files=no"): _out(
                    returncode=1, stderr="status err"
                )
            },
            "could not inspect --llama-path checkout",
        ),
        (
            "ok",
            {("rev-parse", "HEAD"): _out(returncode=1)},
            "could not determine HEAD commit",
        ),
        (
            "ok",
            {("rev-parse", "HEAD"): _out(stdout="not-a-sha")},
            "could not determine HEAD commit",
        ),
    ],
)
def test_validate_llama_path_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    setup: str,
    responses: dict[tuple[str, ...], CommandOutput],
    match: str,
) -> None:
    checkout = (tmp_path / "checkout").resolve()
    if setup != "missing_dir":
        checkout.mkdir()
    if setup == "ok":
        (checkout / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
    defaults: dict[tuple[str, ...], CommandOutput] = {
        ("rev-parse", "--is-inside-work-tree"): _out(stdout="true\n"),
        ("rev-parse", "--show-toplevel"): _out(stdout=f"{checkout}\n"),
        ("status", "--porcelain", "--untracked-files=no"): _out(stdout=""),
        ("rev-parse", "HEAD"): _out(stdout=f"{PINNED}\n"),
    }
    defaults.update(responses)
    monkeypatch.setattr(source, "_run_git", lambda git, args, **k: defaults[tuple(args)])

    with pytest.raises(SourceError, match=match):
        source._validate_llama_path(Path("git"), checkout, force=False)


def test_worktree_matches_all_conditions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / ".git").write_text("gitdir: x", encoding="utf-8")
    (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
    origin = tmp_path / "origin"
    origin.mkdir()
    previous = {
        "kind": "llama-path",
        "origin_path": str(origin),
        "resolved_commit": PINNED,
    }

    def check(previous_state: dict[str, Any] | None) -> bool:
        return source._worktree_matches(
            git=Path("git"),
            managed=managed,
            origin_path=origin,
            previous_state=previous_state,
            commit=PINNED,
        )

    monkeypatch.setattr(source, "_git_common_dir", lambda git, path: tmp_path / "common")
    monkeypatch.setattr(source, "_git_output", lambda *a, **k: PINNED)

    assert check(previous) is True
    assert check(None) is False
    assert check({"kind": "remote", "origin_path": str(origin)}) is False
    assert (
        check(
            {
                "kind": "llama-path",
                "origin_path": "/other",
                "resolved_commit": PINNED,
            }
        )
        is False
    )
    assert (
        check(
            {
                "kind": "llama-path",
                "origin_path": str(origin),
                "resolved_commit": "other",
            }
        )
        is False
    )

    (managed / ".git").unlink()
    assert check(previous) is False
    (managed / ".git").write_text("gitdir: x", encoding="utf-8")

    (managed / "CMakeLists.txt").unlink()
    assert check(previous) is False
    (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")

    monkeypatch.setattr(source, "_git_common_dir", lambda git, path: None)
    assert check(previous) is False

    monkeypatch.setattr(source, "_git_common_dir", lambda git, path: tmp_path / "common")
    monkeypatch.setattr(source, "_git_output", lambda *a, **k: OTHER_SHA)
    assert check(previous) is False


def test_resolve_llama_path_source_validation_and_reuse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")

    with pytest.raises(SourceError, match="must not point to the managed work source directory"):
        source._resolve_llama_path_source(
            git=Path("git"),
            work_dir=work_dir,
            llama_path=managed,
            force=False,
            previous_state=None,
        )
    inside = managed / "nested"
    with pytest.raises(SourceError, match="must not point to the managed work source directory"):
        source._resolve_llama_path_source(
            git=Path("git"),
            work_dir=work_dir,
            llama_path=inside,
            force=False,
            previous_state=None,
        )

    monkeypatch.setattr(source, "_validate_llama_path", lambda git, path, *, force: PINNED)
    monkeypatch.setattr(source, "_worktree_matches", lambda **kwargs: True)
    info = source._resolve_llama_path_source(
        git=Path("git"),
        work_dir=work_dir,
        llama_path=origin,
        force=False,
        previous_state={"kind": "llama-path"},
    )

    assert info == SourceInfo(
        path=managed,
        commit=PINNED,
        ref="HEAD",
        requested_ref="pinned",
        repository=str(origin.resolve()),
        kind="llama-path",
        origin_path=str(origin.resolve()),
        reused=True,
    )


def test_resolve_llama_path_source_worktree_creation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
    monkeypatch.setattr(source, "_validate_llama_path", lambda git, path, *, force: PINNED)
    monkeypatch.setattr(source, "_worktree_matches", lambda **kwargs: False)
    calls: list[list[str]] = []

    def fake_run_git(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        calls.append(args)
        if "worktree" in args:
            managed.mkdir(parents=True, exist_ok=True)
            (managed / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
        return _out()

    monkeypatch.setattr(source, "_run_git", fake_run_git)

    info = source._resolve_llama_path_source(
        git=Path("git"),
        work_dir=work_dir,
        llama_path=origin,
        force=False,
        previous_state=None,
    )

    assert info.path == managed
    assert info.commit == PINNED
    assert info.ref == "HEAD"
    assert info.requested_ref == "pinned"
    assert info.kind == "llama-path"
    assert info.origin_path == str(origin.resolve())
    assert info.reused is False
    assert calls[0][:3] == ["-C", str(origin.resolve()), "worktree"]
    assert "add" in calls[0]
    assert "--detach" in calls[0]
    assert calls[0][-2:] == [str(managed), PINNED]


def test_resolve_llama_path_source_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    managed = managed_source_dir(work_dir)
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
    monkeypatch.setattr(source, "_validate_llama_path", lambda git, path, *, force: PINNED)
    monkeypatch.setattr(source, "_worktree_matches", lambda **kwargs: False)

    managed.mkdir(parents=True)
    monkeypatch.setattr(source, "cleanup_managed_source", lambda path, git=None: None)
    with pytest.raises(SourceError, match="could not remove existing managed source directory"):
        source._resolve_llama_path_source(
            git=Path("git"),
            work_dir=work_dir,
            llama_path=origin,
            force=False,
            previous_state=None,
        )

    monkeypatch.setattr(
        source,
        "cleanup_managed_source",
        lambda path, git=None: source.shutil.rmtree(path) if path.exists() else None,
    )
    monkeypatch.setattr(
        source, "_run_git", lambda *a, **k: _out(returncode=1, stderr="worktree failed")
    )
    with pytest.raises(SourceError, match="could not create a git worktree"):
        source._resolve_llama_path_source(
            git=Path("git"),
            work_dir=work_dir,
            llama_path=origin,
            force=False,
            previous_state=None,
        )

    def create_without_cmake(
        git: Path,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: float | None = 300.0,
    ) -> CommandOutput:
        managed.mkdir(parents=True, exist_ok=True)
        return _out()

    monkeypatch.setattr(source, "_run_git", create_without_cmake)
    with pytest.raises(SourceError, match=r"is missing CMakeLists\.txt"):
        source._resolve_llama_path_source(
            git=Path("git"),
            work_dir=work_dir,
            llama_path=origin,
            force=False,
            previous_state=None,
        )
    assert not managed.exists()


def test_resolve_source_dispatches_by_llama_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sentinel = _source_info(tmp_path)
    calls: list[dict[str, Any]] = []

    def fake_llama_path(**kwargs: Any) -> SourceInfo:
        calls.append({"which": "path", **kwargs})
        return sentinel

    def fake_remote(**kwargs: Any) -> SourceInfo:
        calls.append({"which": "remote", **kwargs})
        return sentinel

    monkeypatch.setattr(source, "_resolve_llama_path_source", fake_llama_path)
    monkeypatch.setattr(source, "_resolve_remote_source", fake_remote)

    result = resolve_source(
        work_dir=tmp_path,
        versions=_versions(),
        llama_ref="pinned",
        llama_path=tmp_path / "origin",
        force=False,
        previous_state=None,
        git=Path("git"),
    )
    assert result is sentinel
    assert calls[-1]["which"] == "path"
    assert calls[-1]["llama_path"] == tmp_path / "origin"

    result = resolve_source(
        work_dir=tmp_path,
        versions=_versions(),
        llama_ref="latest",
        llama_path=None,
        force=True,
        previous_state={"x": 1},
        git=Path("git"),
    )
    assert result is sentinel
    assert calls[-1]["which"] == "remote"
    assert calls[-1]["llama_ref"] == "latest"
    assert calls[-1]["force"] is True
