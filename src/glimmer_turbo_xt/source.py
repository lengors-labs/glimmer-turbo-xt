"""Resolve, fetch, and prepare the llama.cpp source tree."""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from glimmer_turbo_xt.commands import CommandOutput, run_capture
from glimmer_turbo_xt.exceptions import CommandError, SourceError
from glimmer_turbo_xt.hashing import sha256_json
from glimmer_turbo_xt.manifests import VersionsManifest
from glimmer_turbo_xt.state import utc_now_iso

__all__ = ["SourceInfo", "cleanup_managed_source", "managed_source_dir", "resolve_source"]

logger = logging.getLogger(__name__)

_HEAD_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


@dataclass(frozen=True, slots=True)
class SourceInfo:
    """Resolved llama.cpp source tree and commit."""

    path: Path
    commit: str
    ref: str
    requested_ref: str
    repository: str
    kind: str
    origin_path: str | None = None
    reused: bool = False

    def to_state(self) -> dict[str, Any]:
        """Return the state section for this source resolution.

        Returns:
            JSON-compatible state dictionary.
        """
        return {
            "kind": self.kind,
            "repository": self.repository,
            "requested_ref": self.requested_ref,
            "ref": self.ref,
            "resolved_commit": self.commit,
            "path": str(self.path),
            "origin_path": self.origin_path,
            "fingerprint": sha256_json(
                {
                    "kind": self.kind,
                    "repository": self.repository,
                    "requested_ref": self.requested_ref,
                    "ref": self.ref,
                    "resolved_commit": self.commit,
                }
            ),
            "resolved_at": utc_now_iso(),
        }


def managed_source_dir(work_dir: Path) -> Path:
    """Return the managed llama.cpp source directory path.

    Args:
        work_dir: Managed work directory.

    Returns:
        Path to ``<work_dir>/work/llama.cpp``.
    """
    return work_dir / "work" / "llama.cpp"


def _run_git(
    git: Path,
    args: list[str],
    *,
    cwd: Path | None = None,
    timeout: float | None = 300.0,
) -> CommandOutput:
    try:
        return run_capture([str(git), *args], cwd=cwd, timeout=timeout)
    except CommandError as exc:
        raise SourceError(f"could not run git: {exc}") from exc


def _git_error(output: CommandOutput) -> str:
    detail = output.stderr.strip() or output.stdout.strip()
    if detail:
        return detail
    return f"git exited with code {output.returncode}"


def _git_output(git: Path, args: list[str], *, cwd: Path | None = None) -> str | None:
    result = _run_git(git, args, cwd=cwd)
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value or None


def _git_checked(
    git: Path,
    args: list[str],
    *,
    cwd: Path | None = None,
    context: str,
    timeout: float | None = 300.0,
) -> CommandOutput:
    result = _run_git(git, args, cwd=cwd, timeout=timeout)
    if result.returncode != 0:
        raise SourceError(f"{context}: {_git_error(result)}")
    return result


def _git_common_dir(git: Path, path: Path) -> Path | None:
    common = _git_output(
        git,
        ["-C", str(path), "rev-parse", "--path-format=absolute", "--git-common-dir"],
    )
    if common is None:
        return None
    try:
        return Path(common).resolve()
    except OSError:
        return None


def cleanup_managed_source(path: Path, git: Path | None = None) -> None:
    """Remove a managed source directory, cleaning up worktree metadata.

    Args:
        path: Managed source directory to remove.
        git: Git executable to use for worktree cleanup; detected if omitted.
    """
    if not path.exists():
        return
    git_path = git
    if git_path is None:
        found = shutil.which("git")
        git_path = Path(found) if found is not None else None

    git_marker = path / ".git"
    if git_marker.is_file() and git_path is not None:
        common_dir = _git_common_dir(git_path, path)
        if common_dir is not None:
            origin_repo = common_dir.parent if common_dir.name == ".git" else common_dir
            removal = _run_git(
                git_path,
                ["-C", str(origin_repo), "worktree", "remove", "--force", str(path)],
            )
            if removal.returncode == 0 and not path.exists():
                return
            _run_git(git_path, ["-C", str(origin_repo), "worktree", "prune"])

    if path.exists():
        try:
            shutil.rmtree(path)
        except OSError as exc:
            logger.warning("could not remove managed source directory %s: %s", path, exc)


def _parse_ls_remote(stdout: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped or "\t" not in stripped:
            continue
        sha, refname = stripped.split("\t", 1)
        entries.append((sha.strip(), refname.strip()))
    return entries


def _peeled_sha(entries: list[tuple[str, str]], refname: str) -> str | None:
    by_ref = {name: sha for sha, name in entries}
    peeled = by_ref.get(f"{refname}^{{}}")
    if peeled is not None:
        return peeled
    return by_ref.get(refname)


def _peel_tag_commit(
    git: Path,
    repository: str,
    tag_ref: str,
    fallback_sha: str,
) -> str:
    result = _ls_remote(git, repository, tag_ref, f"{tag_ref}^{{}}")
    if result.returncode != 0:
        return fallback_sha
    entries = _parse_ls_remote(result.stdout)
    peeled = _peeled_sha(entries, tag_ref)
    return peeled if peeled is not None else fallback_sha


def _ls_remote(
    git: Path,
    repository: str,
    *patterns: str,
    extra_args: tuple[str, ...] = (),
) -> CommandOutput:
    args = ["ls-remote", *extra_args, repository, *patterns]
    try:
        return run_capture([str(git), *args], timeout=120.0)
    except CommandError as exc:
        raise SourceError(f"could not run git ls-remote for {repository}: {exc}") from exc


def _resolve_remote_ref(
    git: Path,
    repository: str,
    llama_ref: str,
) -> tuple[str, str, str | None]:
    """Resolve a requested ref to a fetch target.

    Returns:
        Tuple of resolved label, fetch target, and known commit SHA if available.
    """
    if llama_ref == "pinned":
        raise SourceError("internal error: pinned ref must be resolved from the manifest")

    if _HEAD_SHA_RE.fullmatch(llama_ref):
        commit = llama_ref.lower()
        return commit, commit, commit

    if llama_ref == "latest":
        tags_result = _ls_remote(
            git,
            repository,
            extra_args=("--tags", "--refs", "--sort=-v:refname"),
        )
        if tags_result.returncode == 0:
            entries = _parse_ls_remote(tags_result.stdout)
            if entries:
                sha, refname = entries[0]
                if refname.startswith("refs/tags/"):
                    tag = refname.removeprefix("refs/tags/")
                    commit_sha = _peel_tag_commit(git, repository, refname, sha)
                    return tag, refname, commit_sha
        head_result = _ls_remote(git, repository, "HEAD")
        if head_result.returncode != 0:
            detail = (
                _git_error(tags_result) if tags_result.returncode != 0 else _git_error(head_result)
            )
            raise SourceError(f"could not resolve latest llama.cpp ref from {repository}: {detail}")
        head_entries = _parse_ls_remote(head_result.stdout)
        if not head_entries:
            raise SourceError(f"could not resolve HEAD for {repository}")
        sha = head_entries[0][0]
        logger.warning(
            "no release tags found for %s; falling back to HEAD (%s)",
            repository,
            sha[:12],
        )
        return "HEAD", "HEAD", sha

    if llama_ref.startswith("refs/"):
        result = _ls_remote(git, repository, llama_ref, f"{llama_ref}^{{}}")
        if result.returncode == 0:
            entries = _parse_ls_remote(result.stdout)
            sha = _peeled_sha(entries, llama_ref)
            if sha is not None:
                return llama_ref, llama_ref, sha
        return llama_ref, llama_ref, None

    result = _ls_remote(
        git,
        repository,
        f"refs/tags/{llama_ref}",
        f"refs/tags/{llama_ref}^{{}}",
        f"refs/heads/{llama_ref}",
    )
    if result.returncode != 0:
        raise SourceError(
            f"could not resolve llama.cpp ref {llama_ref!r} from {repository}: {_git_error(result)}"
        )
    entries = _parse_ls_remote(result.stdout)
    for candidate in (f"refs/tags/{llama_ref}", f"refs/heads/{llama_ref}"):
        sha = _peeled_sha(entries, candidate)
        if sha is not None:
            return llama_ref, candidate, sha
    raise SourceError(
        f"llama.cpp ref {llama_ref!r} was not found in {repository}; "
        "check the tag/branch/commit or use --llama-ref pinned"
    )


def _is_standalone_git_repo(git: Path, path: Path) -> bool:
    if not (path / ".git").is_dir():
        return False
    return _git_output(git, ["rev-parse", "--is-inside-work-tree"], cwd=path) == "true"


def _remote_skip_matches(
    *,
    git: Path,
    managed: Path,
    previous_state: dict[str, Any] | None,
    repository: str,
    llama_ref: str,
    resolved_label: str,
    target_commit: str,
) -> bool:
    if previous_state is None or not _is_standalone_git_repo(git, managed):
        return False
    if not (managed / "CMakeLists.txt").is_file():
        return False
    matched = (
        previous_state.get("kind") == "remote"
        and previous_state.get("repository") == repository
        and previous_state.get("requested_ref") == llama_ref
        and previous_state.get("ref") == resolved_label
        and previous_state.get("resolved_commit") == target_commit
        and _git_output(git, ["rev-parse", "HEAD"], cwd=managed) == target_commit
    )
    return bool(matched)


def _resolve_remote_source(
    *,
    git: Path,
    work_dir: Path,
    versions: VersionsManifest,
    llama_ref: str,
    force: bool,
    previous_state: dict[str, Any] | None,
) -> SourceInfo:
    repository = versions.llama_cpp.repository
    managed = managed_source_dir(work_dir)

    if llama_ref == "pinned":
        target_commit = versions.llama_cpp.commit.lower()
        resolved_label = "pinned"
        fetch_target = target_commit
    else:
        resolved_label, fetch_target, known_commit = _resolve_remote_ref(
            git,
            repository,
            llama_ref,
        )
        target_commit = known_commit

    if (
        not force
        and target_commit is not None
        and _remote_skip_matches(
            git=git,
            managed=managed,
            previous_state=previous_state,
            repository=repository,
            llama_ref=llama_ref,
            resolved_label=resolved_label,
            target_commit=target_commit,
        )
    ):
        logger.info(
            "llama.cpp source is up to date at %s (%s)",
            target_commit[:12],
            resolved_label,
        )
        return SourceInfo(
            path=managed,
            commit=target_commit,
            ref=resolved_label,
            requested_ref=llama_ref,
            repository=repository,
            kind="remote",
            reused=True,
        )

    if not _is_standalone_git_repo(git, managed):
        if managed.exists():
            cleanup_managed_source(managed, git)
        if managed.exists():
            raise SourceError(f"could not remove stale managed source directory {managed}")
        managed.parent.mkdir(parents=True, exist_ok=True)
        init = _run_git(git, ["init", "-q", str(managed)])
        if init.returncode != 0:
            raise SourceError(
                f"could not initialize llama.cpp checkout {managed}: {_git_error(init)}"
            )

    logger.info("fetching llama.cpp %s from %s", fetch_target, repository)
    fetch = _run_git(
        git,
        ["fetch", "--depth", "1", "--force", repository, fetch_target],
        cwd=managed,
        timeout=600.0,
    )
    if fetch.returncode != 0 and target_commit is not None:
        retry = _run_git(
            git,
            ["fetch", "--force", repository, fetch_target],
            cwd=managed,
            timeout=900.0,
        )
        if retry.returncode == 0:
            fetch = retry
    if fetch.returncode != 0:
        raise SourceError(
            f"failed to fetch llama.cpp ref {fetch_target!r} from {repository}: {_git_error(fetch)}"
        )

    checkout = _run_git(
        git,
        ["-c", "advice.detachedHead=false", "checkout", "--force", "--detach", "FETCH_HEAD"],
        cwd=managed,
        timeout=300.0,
    )
    if checkout.returncode != 0:
        raise SourceError(f"could not check out llama.cpp FETCH_HEAD: {_git_error(checkout)}")
    _git_checked(
        git,
        ["reset", "--hard", "HEAD"],
        cwd=managed,
        context="could not reset managed llama.cpp source",
    )
    _git_checked(
        git,
        ["clean", "-fdq"],
        cwd=managed,
        context="could not clean managed llama.cpp source",
    )
    actual_commit = _git_output(git, ["rev-parse", "HEAD"], cwd=managed)
    if actual_commit is None or not re.fullmatch(r"[0-9a-fA-F]{40,64}", actual_commit):
        raise SourceError(f"could not determine checked-out llama.cpp commit in {managed}")
    actual_commit = actual_commit.lower()
    if llama_ref == "pinned" and actual_commit != target_commit:
        raise SourceError(
            "pinned llama.cpp commit mismatch: expected "
            f"{target_commit}, checked out {actual_commit}"
        )
    if target_commit is not None and llama_ref != "pinned" and actual_commit != target_commit:
        logger.debug(
            "resolved ref moved between ls-remote and fetch: %s -> %s",
            target_commit,
            actual_commit,
        )
    if not (managed / "CMakeLists.txt").is_file():
        raise SourceError(
            f"resolved llama.cpp ref {llama_ref!r} does not contain CMakeLists.txt ({managed})"
        )
    return SourceInfo(
        path=managed,
        commit=actual_commit,
        ref=resolved_label,
        requested_ref=llama_ref,
        repository=repository,
        kind="remote",
    )


def _validate_llama_path(git: Path, path: Path, *, force: bool) -> str:
    if not path.is_dir():
        raise SourceError(f"--llama-path is not an existing directory: {path}")
    if not (path / "CMakeLists.txt").is_file():
        raise SourceError(
            f"--llama-path does not look like a llama.cpp checkout (missing CMakeLists.txt): {path}"
        )
    inside = _run_git(git, ["rev-parse", "--is-inside-work-tree"], cwd=path)
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        raise SourceError(
            f"--llama-path is not a Git checkout: {path}; pass a git clone of llama.cpp "
            "or omit --llama-path to fetch a managed pinned copy"
        )
    toplevel = _git_output(git, ["rev-parse", "--show-toplevel"], cwd=path)
    if toplevel is None or Path(toplevel).resolve() != path:
        raise SourceError(
            f"--llama-path must point to the repository root (git top-level is {toplevel})"
        )
    status = _run_git(
        git,
        ["status", "--porcelain", "--untracked-files=no"],
        cwd=path,
    )
    if status.returncode != 0:
        raise SourceError(f"could not inspect --llama-path checkout {path}: {_git_error(status)}")
    if status.stdout.strip():
        if not force:
            raise SourceError(
                f"--llama-path has uncommitted tracked changes: {path}; commit/stash them "
                "or pass --force to build from committed HEAD"
            )
        logger.warning(
            "ignoring uncommitted changes in --llama-path checkout (using committed HEAD): %s",
            path,
        )
    commit = _git_output(git, ["rev-parse", "HEAD"], cwd=path)
    if commit is None or not re.fullmatch(r"[0-9a-fA-F]{40,64}", commit):
        raise SourceError(f"could not determine HEAD commit of --llama-path checkout {path}")
    return commit.lower()


def _worktree_matches(
    *,
    git: Path,
    managed: Path,
    origin_path: Path,
    previous_state: dict[str, Any] | None,
    commit: str,
) -> bool:
    if previous_state is None:
        return False
    if previous_state.get("kind") != "llama-path":
        return False
    if previous_state.get("origin_path") != str(origin_path):
        return False
    if previous_state.get("resolved_commit") != commit:
        return False
    if not (managed / ".git").is_file():
        return False
    if not (managed / "CMakeLists.txt").is_file():
        return False
    managed_common = _git_common_dir(git, managed)
    origin_common = _git_common_dir(git, origin_path)
    if managed_common is None or origin_common is None or managed_common != origin_common:
        return False
    return _git_output(git, ["rev-parse", "HEAD"], cwd=managed) == commit


def _resolve_llama_path_source(
    *,
    git: Path,
    work_dir: Path,
    llama_path: Path,
    force: bool,
    previous_state: dict[str, Any] | None,
) -> SourceInfo:
    origin_path = llama_path.expanduser().resolve()
    managed = managed_source_dir(work_dir)
    managed_resolved = managed.expanduser().resolve()
    if origin_path == managed_resolved or origin_path.is_relative_to(managed_resolved):
        raise SourceError(
            "--llama-path must not point to the managed work source directory or inside it: "
            f"{origin_path}"
        )
    commit = _validate_llama_path(git, origin_path, force=force)

    if not force and _worktree_matches(
        git=git,
        managed=managed,
        origin_path=origin_path,
        previous_state=previous_state,
        commit=commit,
    ):
        logger.info("using existing managed worktree for --llama-path at %s", commit[:12])
        return SourceInfo(
            path=managed,
            commit=commit,
            ref="HEAD",
            requested_ref="pinned",
            repository=str(origin_path),
            kind="llama-path",
            origin_path=str(origin_path),
            reused=True,
        )

    if managed.exists():
        cleanup_managed_source(managed, git)
    if managed.exists():
        raise SourceError(f"could not remove existing managed source directory {managed}")
    managed.parent.mkdir(parents=True, exist_ok=True)
    add = _run_git(
        git,
        ["-C", str(origin_path), "worktree", "add", "--detach", str(managed), commit],
        timeout=300.0,
    )
    if add.returncode != 0:
        raise SourceError(
            f"could not create a git worktree from --llama-path {origin_path}: {_git_error(add)}"
        )
    if not (managed / "CMakeLists.txt").is_file():
        cleanup_managed_source(managed, git)
        raise SourceError(
            f"worktree created from --llama-path is missing CMakeLists.txt: {managed}"
        )
    logger.info("created managed worktree from %s at %s", origin_path, commit[:12])
    return SourceInfo(
        path=managed,
        commit=commit,
        ref="HEAD",
        requested_ref="pinned",
        repository=str(origin_path),
        kind="llama-path",
        origin_path=str(origin_path),
    )


def resolve_source(
    *,
    work_dir: Path,
    versions: VersionsManifest,
    llama_ref: str,
    llama_path: Path | None,
    force: bool,
    previous_state: dict[str, Any] | None,
    git: Path,
) -> SourceInfo:
    """Ensure the managed llama.cpp source tree is ready.

    Args:
        work_dir: Managed work directory.
        versions: Parsed versions manifest.
        llama_ref: Requested ``--llama-ref`` value.
        llama_path: Optional existing user checkout.
        force: Recreate/fetch even if the previous state matches.
        previous_state: Previous ``state.source`` dictionary.
        git: Git executable path.

    Returns:
        Resolved source information.
    """
    if llama_path is not None:
        return _resolve_llama_path_source(
            git=git,
            work_dir=work_dir,
            llama_path=llama_path,
            force=force,
            previous_state=previous_state,
        )
    return _resolve_remote_source(
        git=git,
        work_dir=work_dir,
        versions=versions,
        llama_ref=llama_ref,
        force=force,
        previous_state=previous_state,
    )
