"""Tests for the ordered patch series manifest."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from glimmer_turbo_xt.hashing import sha256_file
from glimmer_turbo_xt.manifests import load_patch_series, load_versions_manifest
from glimmer_turbo_xt.patches import verify_patch_series

REPO_ROOT = Path(__file__).resolve().parents[1]
NEW_PATCH = "patches/glimmer-turbo/glimmer-spec-tree-args.patch"
EXPECTED_PATCHES = [
    "patches/glimmer-turbo/glimmer-turbo.patch",
    "patches/glimmer-turbo/glimmer-w8-attn.patch",
    "patches/glimmer-turbo/glimmer-mask-free-attn.patch",
    "patches/glimmer-turbo/glimmer-chat-cache.patch",
    NEW_PATCH,
]
PINNED_LLAMA_CPP_COMMIT = "e922afc6eaafefa3aafe1ef5a806643171b46841"
UPSTREAM_REPOSITORY = "https://github.com/NevermindNilas/glimmer-turbo"
UPSTREAM_COMMIT = "d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98"
LOCAL_REPOSITORY = "https://github.com/lengors-labs/glimmer-turbo-xt"


def test_patch_series_includes_verified_spec_tree_args_patch() -> None:
    series = load_patch_series(REPO_ROOT)
    entries = {item.path: item for item in series.patches}
    assert NEW_PATCH in entries

    entry = entries[NEW_PATCH]
    assert entry.sha256 == sha256_file(REPO_ROOT / NEW_PATCH)
    assert entry.purpose is not None
    assert "local glimmer-turbo-xt patch" in entry.purpose.lower()
    assert entry.origin is not None
    assert entry.origin.repository == LOCAL_REPOSITORY
    assert entry.origin.commit is None

    verified = verify_patch_series(REPO_ROOT, series)
    assert [patch.relative_path for patch in verified] == [item.path for item in series.patches]
    verified_by_path = {patch.relative_path: patch for patch in verified}
    assert verified_by_path[NEW_PATCH].sha256 == entry.sha256


def test_spec_tree_args_patch_declares_the_new_flags() -> None:
    patch_text = (REPO_ROOT / NEW_PATCH).read_text(encoding="utf-8")
    assert '"--spec-tree-n"' in patch_text
    assert '"--spec-tree-grow"' in patch_text
    assert "common_draft_tree_parse_grow" in patch_text
    assert "common_speculative_apply_tree_params" in patch_text


def test_patch_series_manifest_is_complete_and_ordered() -> None:
    series = load_patch_series(REPO_ROOT)

    assert series.schema_version == 1
    assert [entry.path for entry in series.patches] == EXPECTED_PATCHES
    assert len({entry.path for entry in series.patches}) == len(EXPECTED_PATCHES)


def test_every_patch_file_matches_manifest_hash_and_origin() -> None:
    raw_versions = json.loads((REPO_ROOT / "versions.json").read_text(encoding="utf-8"))
    pinned = load_versions_manifest(REPO_ROOT)
    series = load_patch_series(REPO_ROOT)

    assert pinned.llama_cpp.commit == PINNED_LLAMA_CPP_COMMIT
    assert raw_versions["glimmer_turbo"]["repository"] == UPSTREAM_REPOSITORY
    assert raw_versions["glimmer_turbo"]["commit"] == UPSTREAM_COMMIT

    for entry in series.patches:
        patch_path = REPO_ROOT / entry.path
        assert patch_path.is_file()
        assert entry.sha256 == sha256_file(patch_path)
        assert entry.purpose is not None
        assert entry.purpose.strip()
        assert entry.origin is not None
        assert entry.origin.repository is not None
        assert entry.origin.repository != ""
        patch_text = patch_path.read_text(encoding="utf-8")
        assert patch_text.startswith("diff --git ")
        if entry.path == NEW_PATCH:
            assert entry.origin.repository == LOCAL_REPOSITORY
            assert entry.origin.commit is None
        else:
            assert entry.origin.repository == raw_versions["glimmer_turbo"]["repository"]
            assert entry.origin.commit == raw_versions["glimmer_turbo"]["commit"]

    verified = verify_patch_series(REPO_ROOT, series)
    assert [patch.relative_path for patch in verified] == EXPECTED_PATCHES
    assert [patch.sha256 for patch in verified] == [entry.sha256 for entry in series.patches]


def test_no_extra_patch_files_are_left_unreferenced() -> None:
    series = load_patch_series(REPO_ROOT)
    referenced = {entry.path for entry in series.patches}
    discovered = {
        path.relative_to(REPO_ROOT).as_posix() for path in (REPO_ROOT / "patches").rglob("*.patch")
    }

    assert discovered == referenced


def _git_environment() -> dict[str, str]:
    environment = dict(os.environ)
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
    ):
        environment.pop(name, None)
    environment["GIT_CONFIG_NOSYSTEM"] = "1"
    environment["GIT_CONFIG_GLOBAL"] = os.devnull
    return environment


def _run_git(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [shutil.which("git") or "git", "-c", "core.autocrlf=false", *args],
        cwd=cwd,
        env=_git_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=300,
    )


def _patch_chain_source_or_skip() -> str:
    for variable in ("GLIMMER_LLAMA_CPP_DIR", "LLAMA_CPP_SOURCE_DIR"):
        value = os.environ.get(variable)
        if value is not None and value.strip():
            return value
    message = (
        "set GLIMMER_LLAMA_CPP_DIR or LLAMA_CPP_SOURCE_DIR to a local llama.cpp "
        "clone containing the pinned commit to run the patch-chain integration test"
    )
    if os.environ.get("GLIMMER_REQUIRE_PATCH_CHAIN") == "1":
        pytest.fail(f"GLIMMER_REQUIRE_PATCH_CHAIN=1 is set but {message}")
    pytest.skip(message)


def test_patch_chain_source_env_prefers_first_non_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GLIMMER_LLAMA_CPP_DIR", "   ")
    monkeypatch.setenv("LLAMA_CPP_SOURCE_DIR", "llama-source")
    monkeypatch.delenv("GLIMMER_REQUIRE_PATCH_CHAIN", raising=False)
    assert _patch_chain_source_or_skip() == "llama-source"

    monkeypatch.setenv("GLIMMER_LLAMA_CPP_DIR", "first-source")
    assert _patch_chain_source_or_skip() == "first-source"


def test_patch_chain_source_env_required_or_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GLIMMER_LLAMA_CPP_DIR", raising=False)
    monkeypatch.delenv("LLAMA_CPP_SOURCE_DIR", raising=False)
    monkeypatch.setenv("GLIMMER_REQUIRE_PATCH_CHAIN", "1")
    with pytest.raises(pytest.fail.Exception, match="GLIMMER_REQUIRE_PATCH_CHAIN=1"):
        _patch_chain_source_or_skip()

    monkeypatch.delenv("GLIMMER_REQUIRE_PATCH_CHAIN")
    with pytest.raises(pytest.skip.Exception, match="GLIMMER_LLAMA_CPP_DIR"):
        _patch_chain_source_or_skip()


@pytest.mark.integration
@pytest.mark.slow
def test_ordered_patch_series_applies_to_pinned_llama_cpp(tmp_path: Path) -> None:
    source_value = _patch_chain_source_or_skip()
    source = Path(source_value).expanduser().resolve()
    if not source.is_dir():
        pytest.fail(f"llama.cpp source directory does not exist: {source}")
    contains_commit = _run_git(
        ["cat-file", "-e", f"{PINNED_LLAMA_CPP_COMMIT}^{{commit}}"],
        cwd=source,
    )
    if contains_commit.returncode != 0:
        pytest.fail(
            f"llama.cpp source at {source} does not contain pinned commit "
            f"{PINNED_LLAMA_CPP_COMMIT}: {contains_commit.stderr.strip()}"
        )

    clone = tmp_path / "llama.cpp"
    cloned = _run_git(
        ["clone", "--quiet", "--no-checkout", str(source), str(clone)],
    )
    assert cloned.returncode == 0, cloned.stderr
    checked_out = _run_git(
        ["-c", "advice.detachedHead=false", "checkout", "--detach", PINNED_LLAMA_CPP_COMMIT],
        cwd=clone,
    )
    assert checked_out.returncode == 0, checked_out.stderr
    head = _run_git(["rev-parse", "HEAD"], cwd=clone)
    assert head.returncode == 0
    assert head.stdout.strip() == PINNED_LLAMA_CPP_COMMIT
    assert (clone / "CMakeLists.txt").is_file()

    series = load_patch_series(REPO_ROOT)
    verified = verify_patch_series(REPO_ROOT, series)
    assert [patch.relative_path for patch in verified] == EXPECTED_PATCHES

    for patch in verified:
        check = _run_git(
            ["apply", "--check", "--whitespace=nowarn", str(patch.path)],
            cwd=clone,
        )
        assert check.returncode == 0, (
            f"git apply --check failed for {patch.relative_path}: {check.stderr or check.stdout}"
        )
        applied = _run_git(
            ["apply", "--whitespace=nowarn", str(patch.path)],
            cwd=clone,
        )
        assert applied.returncode == 0, (
            f"git apply failed for {patch.relative_path}: {applied.stderr or applied.stdout}"
        )

    arg_cpp = (clone / "common" / "arg.cpp").read_text(encoding="utf-8")
    assert "--spec-tree-n" in arg_cpp
    assert "--spec-tree-grow" in arg_cpp
    marker_files = [
        clone / "src" / "llama-q4u.h",
        clone / "src" / "models" / "muse-glimmer.cpp",
        clone / "common" / "spec-tree.cpp",
    ]
    assert all(path.is_file() for path in marker_files)
    diff = _run_git(["diff", "--name-only"], cwd=clone)
    assert diff.returncode == 0
    assert diff.stdout.strip()

    for patch in reversed(verified):
        reverse_check = _run_git(
            ["apply", "--reverse", "--check", "--whitespace=nowarn", str(patch.path)],
            cwd=clone,
        )
        assert reverse_check.returncode == 0, (
            f"applied patch {patch.relative_path} is not cleanly reversible: "
            f"{reverse_check.stderr or reverse_check.stdout}"
        )
        reverse_applied = _run_git(
            ["apply", "--reverse", "--whitespace=nowarn", str(patch.path)],
            cwd=clone,
        )
        assert reverse_applied.returncode == 0, (
            f"reverse apply failed for {patch.relative_path}: "
            f"{reverse_applied.stderr or reverse_applied.stdout}"
        )
    status = _run_git(["status", "--porcelain"], cwd=clone)
    assert status.returncode == 0
    assert status.stdout.strip() == ""
