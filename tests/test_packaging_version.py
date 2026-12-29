"""Tests for tag-derived package versions and locked uv synchronization.

Each scenario copies the project into an isolated temporary Git repository with
fixed commit dates and signing disabled, then builds and installs it with the
real hatch-vcs configuration through ``uv lock --check`` and ``uv sync --locked``.
The repository's own tags and working tree are never modified.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Mapping
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_FILES = (
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "LICENSE.llama.cpp",
    ".gitignore",
    "uv.lock",
)
FIXED_COMMIT_ENV = {
    "GIT_AUTHOR_NAME": "Version Test",
    "GIT_AUTHOR_EMAIL": "version-test@example.com",
    "GIT_COMMITTER_NAME": "Version Test",
    "GIT_COMMITTER_EMAIL": "version-test@example.com",
    "GIT_AUTHOR_DATE": "2024-01-01T00:00:00Z",
    "GIT_COMMITTER_DATE": "2024-01-01T00:00:00Z",
}
GIT_ENV_VARS_TO_CLEAR = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
)


def _executable(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        message = f"{name} is required to run packaging version tests but was not found on PATH"
        if "CI" in os.environ:
            pytest.fail(f"{message} while CI is set; check the tool setup step")
        pytest.skip(message)
    return found


def _clean_environment(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    environment = dict(os.environ)
    for name in GIT_ENV_VARS_TO_CLEAR:
        environment.pop(name, None)
    environment["GIT_CONFIG_NOSYSTEM"] = "1"
    environment["GIT_CONFIG_GLOBAL"] = os.devnull
    if extra is not None:
        environment.update(extra)
    return environment


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    merged_env = _clean_environment() if env is None else dict(env)
    return subprocess.run(  # noqa: S603
        command,
        cwd=cwd,
        env=merged_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=300,
    )


def _run_checked(
    command: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
) -> str:
    result = _run(command, cwd=cwd, env=env)
    assert result.returncode == 0, (
        f"command failed ({result.returncode}): {command}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return result.stdout


def _copy_project(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in PROJECT_FILES:
        shutil.copy2(REPO_ROOT / name, destination / name)
    shutil.copytree(
        REPO_ROOT / "src",
        destination / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )


def _git(
    project: Path,
    *args: str,
    env: Mapping[str, str] | None = None,
) -> str:
    return _run_checked(
        [_executable("git"), "-C", str(project), *args],
        cwd=project,
        env=_clean_environment(env),
    )


def _init_git_project(tmp_path: Path, name: str = "project") -> Path:
    project = tmp_path / name
    _copy_project(project)
    _git(project, "init", "-q")
    _git(project, "config", "user.name", "Version Test")
    _git(project, "config", "user.email", "version-test@example.com")
    _git(project, "config", "commit.gpgsign", "false")
    _git(project, "config", "tag.gpgsign", "false")
    _git(project, "add", "-A")
    _git(project, "commit", "-qm", "initial", env=FIXED_COMMIT_ENV)
    return project


def _commit(project: Path, message: str, *, date: str) -> None:
    _git(
        project,
        "commit",
        "--allow-empty",
        "-qm",
        message,
        env={**FIXED_COMMIT_ENV, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date},
    )


def _head_sha(project: Path) -> str:
    return _git(project, "rev-parse", "HEAD").strip()


def _installed_version(project: Path) -> tuple[str, str, str]:
    scripts_dir = project / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    python = scripts_dir / ("python.exe" if os.name == "nt" else "python")
    console_script = scripts_dir / (
        "glimmer-turbo-xt.exe" if os.name == "nt" else "glimmer-turbo-xt"
    )
    assert python.is_file()
    assert console_script.is_file()

    metadata_output = _run_checked(
        [
            str(python),
            "-c",
            "import importlib.metadata; print(importlib.metadata.version('glimmer-turbo-xt'))",
        ],
        cwd=project,
    ).strip()
    module_output = _run_checked(
        [str(python), "-m", "glimmer_turbo_xt", "--version"],
        cwd=project,
    ).strip()
    script_output = _run_checked(
        [str(console_script), "--version"],
        cwd=project,
    ).strip()
    return metadata_output, module_output, script_output


def test_executable_skips_locally_and_fails_in_ci(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setenv("CI", "true")
    with pytest.raises(pytest.fail.Exception, match="uv is required"):
        _executable("uv")

    monkeypatch.delenv("CI")
    with pytest.raises(pytest.skip.Exception, match="uv is required"):
        _executable("uv")


def _assert_locked_uv_and_version(
    project: Path,
    *,
    expected_exact: str | None = None,
    expected_prefix: str | None = None,
    head_sha: str | None = None,
) -> str:
    uv = _executable("uv")
    lock_check = _run(
        [
            uv,
            "lock",
            "--check",
            "--offline",
            "--project",
            str(project),
            "--python",
            sys.executable,
        ],
        cwd=project,
    )
    assert lock_check.returncode == 0, (
        f"uv lock --check failed:\n{lock_check.stdout}\n{lock_check.stderr}"
    )
    sync = _run(
        [
            uv,
            "sync",
            "--locked",
            "--offline",
            "--project",
            str(project),
            "--python",
            sys.executable,
        ],
        cwd=project,
    )
    assert sync.returncode == 0, f"uv sync --locked failed:\n{sync.stdout}\n{sync.stderr}"

    metadata, module_version, script_version = _installed_version(project)
    if expected_exact is not None:
        expected = expected_exact
    else:
        assert expected_prefix is not None
        assert head_sha is not None
        assert metadata.startswith(expected_prefix), metadata
        suffix = metadata[len(expected_prefix) :]
        assert suffix, metadata
        assert all(char in "0123456789abcdef" for char in suffix), metadata
        assert head_sha.startswith(suffix), (head_sha, metadata)
        expected = metadata

    assert metadata == expected
    assert module_version == f"glimmer-turbo-xt {expected}"
    assert script_version == f"glimmer-turbo-xt {expected}"
    return expected


def test_version_from_stable_tag(tmp_path: Path) -> None:
    project = _init_git_project(tmp_path)
    _git(project, "tag", "v1.2.3")

    version = _assert_locked_uv_and_version(project, expected_exact="1.2.3")

    assert version == "1.2.3"


def test_version_after_stable_tag_is_post_release_dev(tmp_path: Path) -> None:
    project = _init_git_project(tmp_path)
    _git(project, "tag", "v1.2.3")
    _commit(project, "after tag", date="2024-01-02T00:00:00Z")
    head_sha = _head_sha(project)

    version = _assert_locked_uv_and_version(
        project,
        expected_prefix="1.2.4.dev1+g",
        head_sha=head_sha,
    )

    assert version.startswith("1.2.4.dev1+g")
    assert version.endswith(head_sha[: len(version.split("+g", 1)[1])])


def test_version_from_release_candidate_tag(tmp_path: Path) -> None:
    project = _init_git_project(tmp_path)
    _git(project, "tag", "v1.2.4-rc.1")

    version = _assert_locked_uv_and_version(project, expected_exact="1.2.4rc1")

    assert version == "1.2.4rc1"


def test_preview_tag_is_excluded_from_version_derivation(tmp_path: Path) -> None:
    project = _init_git_project(tmp_path)
    _git(project, "tag", "v1.2.3")
    _commit(project, "feature work", date="2024-01-02T00:00:00Z")
    _git(project, "tag", "v1.2.4-preview-feat-demo.1")
    head_sha = _head_sha(project)

    version = _assert_locked_uv_and_version(
        project,
        expected_prefix="1.2.4.dev1+g",
        head_sha=head_sha,
    )

    assert "preview" not in version
    assert "1.2.3" not in version


def test_preview_only_tag_falls_back_to_default_base(tmp_path: Path) -> None:
    project = _init_git_project(tmp_path)
    _git(project, "tag", "v1.2.4-preview-feat-demo.1")
    head_sha = _head_sha(project)

    version = _assert_locked_uv_and_version(
        project,
        expected_prefix="0.0.1.dev1+g",
        head_sha=head_sha,
    )

    assert "preview" not in version
    assert version.startswith("0.0.1.dev1+g")


def _wheel_version(wheel_path: Path) -> str:
    with zipfile.ZipFile(wheel_path) as archive:
        metadata_name = next(name for name in archive.namelist() if name.endswith("METADATA"))
        for line in archive.read(metadata_name).decode("utf-8").splitlines():
            if line.startswith("Version: "):
                return line.split(": ", 1)[1].strip()
    raise AssertionError(f"no Version metadata in {wheel_path}")


def test_fallback_version_without_git_metadata(tmp_path: Path) -> None:
    uv = _executable("uv")
    project = tmp_path / "nogit"
    _copy_project(project)
    dist_dir = tmp_path / "dist"

    _run_checked(
        [
            uv,
            "build",
            "--offline",
            "--wheel",
            "--out-dir",
            str(dist_dir),
            str(project),
        ],
        cwd=project,
    )

    wheels = list(dist_dir.glob("*.whl"))
    assert len(wheels) == 1
    assert wheels[0].name == "glimmer_turbo_xt-0.0.0-py3-none-any.whl"
    assert _wheel_version(wheels[0]) == "0.0.0"
