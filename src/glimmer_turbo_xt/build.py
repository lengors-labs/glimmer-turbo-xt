"""CMake configuration, compilation, and distribution staging."""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from glimmer_turbo_xt.commands import CommandError, run_streaming
from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.exceptions import BuildError
from glimmer_turbo_xt.hashing import sha256_json
from glimmer_turbo_xt.platforms import binary_name, current_platform
from glimmer_turbo_xt.source import SourceInfo
from glimmer_turbo_xt.state import utc_now_iso
from glimmer_turbo_xt.tools import Toolchain, tool_versions

__all__ = [
    "BuildOutcome",
    "build_cmake_flags",
    "build_fingerprint",
    "build_source",
    "default_jobs",
]

logger = logging.getLogger(__name__)

_BASE_CMAKE_FLAGS = (
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=ON",
    "-DGGML_CUDA=ON",
    "-DGGML_NATIVE=OFF",
)

_WINDOWS_PORTABLE_FLAGS = (
    "-DGGML_AVX=ON",
    "-DGGML_AVX2=ON",
    "-DGGML_AVX512=OFF",
    "-DGGML_AVX512_VBMI=OFF",
    "-DGGML_AVX512_VNNI=OFF",
    "-DGGML_AVX512_BF16=OFF",
    "-DGGML_AVX_VNNI=OFF",
    "-DLLAMA_OPENSSL=OFF",
)


@dataclass(frozen=True, slots=True)
class BuildOutcome:
    """Built binary, distribution directory, and state section."""

    binary: Path
    bin_dir: Path
    dist_dir: Path
    fingerprint: str
    state: dict[str, Any]


def default_jobs() -> int:
    """Return the default number of parallel build jobs.

    Returns:
        ``min(8, os.cpu_count() or 1)``, never less than one.
    """
    return max(1, min(8, os.cpu_count() or 1))


def build_cmake_flags(
    *,
    arch: str,
    cuda_home: Path | None,
    nvcc: Path | None,
    platform_key: str,
) -> list[str]:
    """Build the CMake configure flag list.

    Args:
        arch: Semicolon-separated CUDA architectures.
        cuda_home: CUDA toolkit root, if known.
        nvcc: nvcc executable, if known.
        platform_key: Normalized platform name.

    Returns:
        Ordered CMake ``-D`` arguments.
    """
    flags = [*_BASE_CMAKE_FLAGS, f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
    if platform_key == "windows":
        flags.extend(_WINDOWS_PORTABLE_FLAGS)
    if nvcc is not None:
        flags.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
    if cuda_home is not None:
        flags.append(f"-DCUDAToolkit_ROOT={cuda_home}")
    return flags


def build_fingerprint(
    *,
    platform_key: str,
    arch: str,
    flags: Sequence[str],
    generator: str,
    source: SourceInfo,
    patches_state: dict[str, Any],
    tools: Toolchain,
) -> str:
    """Compute the build fingerprint for a planned build.

    Args:
        platform_key: Normalized platform name.
        arch: CUDA architecture list.
        flags: CMake configure flags.
        generator: Selected CMake generator name.
        source: Resolved source information.
        patches_state: Patch stage state section.
        tools: Detected toolchain.

    Returns:
        SHA-256 fingerprint.
    """
    payload = {
        "platform": platform_key,
        "arch": arch,
        "cmake_flags": list(flags),
        "generator": generator,
        "llama": {"repository": source.repository, "commit": source.commit},
        "patches": patches_state.get("entries", []),
        "stock": bool(patches_state.get("stock", False)),
        "cuda": {
            "home": str(tools.cuda_home) if tools.cuda_home is not None else None,
            "version": tools.cuda_version,
        },
        "compiler": {
            "kind": tools.compiler_kind,
            "version": tools.compiler_version,
        },
        "tools": tool_versions(tools),
    }
    return sha256_json(payload)


def _generator_config(tools: Toolchain, platform_key: str) -> tuple[str, list[str], list[str]]:
    if platform_key == "windows":
        cl_available = tools.compiler is not None and tools.compiler_kind == "cl"
        if tools.ninja is not None and cl_available:
            return "Ninja", ["-G", "Ninja"], []
        return (
            "Visual Studio 17 2022",
            ["-G", "Visual Studio 17 2022", "-A", "x64"],
            ["--config", "Release"],
        )
    if tools.ninja is not None:
        return "Ninja", ["-G", "Ninja"], []
    return "default", [], []


def _build_environment(cuda_home: Path | None) -> dict[str, str]:
    environment = dict(os.environ)
    if cuda_home is not None:
        environment["CUDA_HOME"] = str(cuda_home)
        environment["CUDA_PATH"] = str(cuda_home)
    return environment


def _find_build_binary(build_dir: Path) -> Path:
    name = binary_name()
    candidates = [path for path in build_dir.rglob(name) if path.is_file()]
    if not candidates:
        raise BuildError(f"CMake build completed but {name} was not found under {build_dir}")
    candidates.sort(
        key=lambda path: (
            0 if path.parent.name.lower() == "bin" else 1,
            len(path.parts),
            str(path),
        )
    )
    return candidates[0]


def _is_shared_library_name(name: str, platform_key: str) -> bool:
    if platform_key == "windows":
        return name.lower().endswith(".dll")
    if platform_key == "darwin":
        return name.lower().endswith(".dylib")
    return name.startswith("lib") and ".so" in name


def _collect_shared_libraries(
    build_binary: Path,
    build_dir: Path,
    platform_key: str,
) -> dict[str, Path]:
    libraries: dict[str, Path] = {}
    seen_dirs: set[Path] = set()
    for directory in (build_binary.parent, build_dir / "bin"):
        try:
            resolved_dir = directory.resolve()
        except OSError:
            continue
        if resolved_dir in seen_dirs or not directory.is_dir():
            continue
        seen_dirs.add(resolved_dir)
        try:
            entries = sorted(directory.iterdir())
        except OSError as exc:
            raise BuildError(
                f"could not inspect build output directory {directory}: {exc}"
            ) from exc
        for entry in entries:
            if entry.name in libraries:
                continue
            if _is_shared_library_name(entry.name, platform_key) and entry.is_file():
                libraries[entry.name] = entry
    return libraries


def _cuda_runtime_dlls(cuda_home: Path | None, platform_key: str) -> dict[str, Path]:
    if platform_key != "windows" or cuda_home is None:
        return {}
    found: dict[str, Path] = {}
    for directory in (cuda_home / "bin" / "x64", cuda_home / "bin"):
        if not directory.is_dir():
            continue
        for pattern in ("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll"):
            for path in sorted(directory.glob(pattern)):
                if path.is_file():
                    found.setdefault(path.name, path)
    lower_names = {name.lower() for name in found}
    missing = [
        family
        for family in ("cudart64_", "cublas64_", "cublasLt64_")
        if not any(name.startswith(family.lower()) for name in lower_names)
    ]
    if missing:
        logger.warning(
            "missing CUDA runtime DLL family/families %s under %s (checked bin/x64 and bin)",
            ", ".join(f"{family}*.dll" for family in missing),
            cuda_home,
        )
    return found


def _is_staged_artifact_name(name: str) -> bool:
    lower = name.lower()
    return (
        name == "BUILD-INFO.json"
        or name in {"llama-server", "llama-server.exe"}
        or lower.endswith(".dll")
        or lower.endswith(".dylib")
        or ".so" in lower
    )


def _remove_stale_dist_files(dist_dir: Path) -> None:
    try:
        children = list(dist_dir.iterdir())
    except OSError as exc:
        raise BuildError(f"could not inspect dist directory {dist_dir}: {exc}") from exc
    for child in children:
        if child.is_file() and _is_staged_artifact_name(child.name):
            try:
                child.unlink()
            except OSError as exc:
                raise BuildError(f"could not remove old artifact {child}: {exc}") from exc


def _run_streamed(
    command: list[str],
    *,
    env: dict[str, str],
    console: Console,
    context: str,
) -> None:
    try:
        result = run_streaming(command, env=env, on_line=console.echo)
    except CommandError as exc:
        raise BuildError(f"{context} could not be started: {exc}") from exc
    if result.returncode != 0:
        tail = "\n".join(result.tail)
        raise BuildError(
            f"{context} failed with exit code {result.returncode}.\nLast output:\n{tail}"
        )


def build_source(
    *,
    work_dir: Path,
    dist_dir: Path,
    source: SourceInfo,
    patches_state: dict[str, Any],
    tools: Toolchain,
    arch: str,
    jobs: int | None,
    cuda_home: Path | None,
    force: bool,
    previous_state: dict[str, Any] | None,
    console: Console,
) -> BuildOutcome:
    """Configure and build llama-server, then stage distribution artifacts.

    Args:
        work_dir: Managed work directory.
        dist_dir: Destination distribution directory.
        source: Resolved llama.cpp source.
        patches_state: Applied patch state section.
        tools: Detected toolchain.
        arch: CUDA architecture list.
        jobs: Optional parallel build jobs.
        cuda_home: Optional CUDA home override.
        force: Always rebuild, bypassing valid state.
        previous_state: Previous ``state.build`` dictionary.
        console: Console used to stream build output.

    Returns:
        Build outcome with staged binary and state.
    """
    platform_key = current_platform()
    resolved_jobs = jobs if jobs is not None else default_jobs()
    if tools.cmake is None:
        raise BuildError("CMake is required for the build stage")
    if not tools.compiler_available():
        raise BuildError(
            "a C/C++ compiler or Visual Studio Build Tools is required for the build stage"
        )
    if tools.nvcc is None or tools.cuda_home is None:
        raise BuildError("CUDA Toolkit (nvcc) is required for the build stage")

    cuda_home_path = cuda_home if cuda_home is not None else tools.cuda_home
    flags = build_cmake_flags(
        arch=arch,
        cuda_home=cuda_home_path,
        nvcc=tools.nvcc,
        platform_key=platform_key,
    )
    generator_name, generator_args, build_config_args = _generator_config(tools, platform_key)
    fingerprint = build_fingerprint(
        platform_key=platform_key,
        arch=arch,
        flags=flags,
        generator=generator_name,
        source=source,
        patches_state=patches_state,
        tools=tools,
    )

    previous = previous_state or {}
    build_info_path = dist_dir / "BUILD-INFO.json"
    if (
        not force
        and previous.get("fingerprint") == fingerprint
        and previous.get("dist_dir") == str(dist_dir)
    ):
        binary_value = previous.get("binary")
        binary_path = Path(binary_value) if isinstance(binary_value, str) else None
        info_matches = False
        if build_info_path.is_file():
            try:
                info_data = json.loads(build_info_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                info_data = None
            if isinstance(info_data, dict) and info_data.get("fingerprint") == fingerprint:
                artifacts = info_data.get("artifacts")
                if isinstance(artifacts, list):
                    info_matches = all(
                        isinstance(name, str) and (dist_dir / name).is_file() for name in artifacts
                    )
                else:
                    info_matches = True
        if binary_path is not None and binary_path.is_file() and info_matches:
            logger.info("build is up to date: %s", binary_path)
            return BuildOutcome(
                binary=binary_path,
                bin_dir=binary_path.parent,
                dist_dir=dist_dir,
                fingerprint=fingerprint,
                state=dict(previous),
            )

    source_dir = source.path
    if not (source_dir / "CMakeLists.txt").is_file():
        raise BuildError(f"llama.cpp source directory is incomplete: {source_dir}")

    build_dir = work_dir / "work" / "build"
    if build_dir.exists():
        try:
            shutil.rmtree(build_dir)
        except OSError as exc:
            raise BuildError(
                f"could not clean previous build directory {build_dir}: {exc}"
            ) from exc
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BuildError(f"could not create build directory {build_dir}: {exc}") from exc

    build_env = _build_environment(cuda_home_path)
    configure_command = [
        str(tools.cmake),
        "-S",
        str(source_dir),
        "-B",
        str(build_dir),
        *generator_args,
        *flags,
    ]
    console.echo(f"== Configuring llama.cpp (arch {arch}, generator {generator_name})")
    _run_streamed(
        configure_command,
        env=build_env,
        console=console,
        context="CMake configure",
    )

    build_command = [
        str(tools.cmake),
        "--build",
        str(build_dir),
        "--target",
        "llama-server",
        "--parallel",
        str(resolved_jobs),
    ]
    build_command.extend(build_config_args)
    console.echo(f"== Building llama-server with {resolved_jobs} job(s)")
    _run_streamed(
        build_command,
        env=build_env,
        console=console,
        context="CMake build",
    )

    build_binary = _find_build_binary(build_dir)
    libraries = _collect_shared_libraries(build_binary, build_dir, platform_key)
    cuda_dlls = _cuda_runtime_dlls(cuda_home_path, platform_key)

    try:
        dist_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BuildError(f"could not create dist directory {dist_dir}: {exc}") from exc
    _remove_stale_dist_files(dist_dir)

    copied_binary = dist_dir / build_binary.name
    try:
        shutil.copy2(build_binary, copied_binary)
        if platform_key != "windows":
            copied_binary.chmod(copied_binary.stat().st_mode | 0o111)
        for name, source_library in libraries.items():
            shutil.copy2(source_library, dist_dir / name)
        for name, cuda_dll in cuda_dlls.items():
            shutil.copy2(cuda_dll, dist_dir / name)
    except OSError as exc:
        raise BuildError(f"could not stage build artifacts in {dist_dir}: {exc}") from exc

    built_at = utc_now_iso()
    patch_entries = patches_state.get("entries", [])
    artifact_names = sorted({copied_binary.name, *libraries.keys(), *cuda_dlls.keys()})
    build_info: dict[str, Any] = {
        "schema_version": 1,
        "built_at": built_at,
        "platform": platform_key,
        "arch": arch,
        "llama": {
            "repository": source.repository,
            "ref": source.ref,
            "requested_ref": source.requested_ref,
            "commit": source.commit,
        },
        "patches": patch_entries if isinstance(patch_entries, list) else [],
        "stock": bool(patches_state.get("stock", False)),
        "cmake_flags": flags,
        "generator": generator_name,
        "jobs": resolved_jobs,
        "cuda": {
            "home": str(cuda_home_path),
            "version": tools.cuda_version,
            "nvcc": str(tools.nvcc),
        },
        "compiler": {
            "kind": tools.compiler_kind,
            "version": tools.compiler_version,
            "visual_studio": (
                tools.visual_studio.version if tools.visual_studio is not None else None
            ),
        },
        "tools": tool_versions(tools),
        "binary": copied_binary.name,
        "artifacts": artifact_names,
        "fingerprint": fingerprint,
    }
    try:
        build_info_path.write_text(
            json.dumps(build_info, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise BuildError(f"could not write {build_info_path}: {exc}") from exc

    state: dict[str, Any] = {
        "fingerprint": fingerprint,
        "dist_dir": str(dist_dir),
        "binary": str(copied_binary),
        "bin_dir": str(dist_dir),
        "build_dir": str(build_dir),
        "source_commit": source.commit,
        "arch": arch,
        "generator": generator_name,
        "cmake_flags": flags,
        "jobs": resolved_jobs,
        "built_at": built_at,
        "tools": tool_versions(tools),
    }
    logger.info("build complete: %s", copied_binary)
    return BuildOutcome(
        binary=copied_binary,
        bin_dir=dist_dir,
        dist_dir=dist_dir,
        fingerprint=fingerprint,
        state=state,
    )
