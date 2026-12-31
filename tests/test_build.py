"""Tests for CMake build configuration and artifact staging."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from glimmer_turbo_xt import build
from glimmer_turbo_xt.build import (
    BuildOutcome,
    build_cmake_flags,
    build_fingerprint,
    build_source,
    default_jobs,
)
from glimmer_turbo_xt.commands import CommandError, CommandStreamResult
from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.exceptions import BuildError
from glimmer_turbo_xt.source import SourceInfo
from glimmer_turbo_xt.tools import Toolchain, VisualStudioInfo


def _toolchain(
    *,
    cmake: Path | None = Path("/usr/bin/cmake"),
    compiler: Path | None = Path("/usr/bin/c++"),
    compiler_kind: str | None = "gcc",
    compiler_version: str | None = "c++ 13",
    ninja: Path | None = None,
    visual_studio: VisualStudioInfo | None = None,
    cuda_home: Path | None = Path("/usr/local/cuda"),
    nvcc: Path | None = Path("/usr/local/cuda/bin/nvcc"),
    cuda_version: str | None = "12.8",
    make: Path | None = None,
    git: Path | None = Path("/usr/bin/git"),
) -> Toolchain:
    return Toolchain(
        git=git,
        git_version="git version 2.45" if git is not None else None,
        cmake=cmake,
        cmake_version="cmake version 3.30" if cmake is not None else None,
        ninja=ninja,
        ninja_version="1.12" if ninja is not None else None,
        make=make,
        make_version="GNU Make 4.4" if make is not None else None,
        compiler=compiler,
        compiler_version=compiler_version if compiler is not None else None,
        compiler_kind=compiler_kind if compiler is not None else None,
        visual_studio=visual_studio,
        cuda_home=cuda_home,
        nvcc=nvcc,
        cuda_version=cuda_version if nvcc is not None else None,
        nvidia_smi=None,
        gpu=None,
        python_version="3.13.5",
        uv=Path("/usr/bin/uv"),
        uv_version="uv 0.14.0",
        free_disk_bytes=50 * 1024**3,
    )


def _source(tmp_path: Path, *, with_cmake: bool = True) -> SourceInfo:
    source_dir = tmp_path / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    if with_cmake:
        (source_dir / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
    return SourceInfo(
        path=source_dir,
        commit="abc123",
        ref="pinned",
        requested_ref="pinned",
        repository="https://github.com/ggml-org/llama.cpp",
        kind="remote",
    )


def _console() -> Console:
    return Console(stdout=io.StringIO(), stderr=io.StringIO())


def test_default_jobs_bounds_cpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build.os, "cpu_count", lambda: None)
    assert default_jobs() == 1
    monkeypatch.setattr(build.os, "cpu_count", lambda: 0)
    assert default_jobs() == 1
    monkeypatch.setattr(build.os, "cpu_count", lambda: 4)
    assert default_jobs() == 4
    monkeypatch.setattr(build.os, "cpu_count", lambda: 64)
    assert default_jobs() == 8


def test_build_cmake_flags_linux_base() -> None:
    flags = build_cmake_flags(
        arch="86;89",
        cuda_home=None,
        nvcc=None,
        platform_key="linux",
    )

    assert flags == [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_CUDA=ON",
        "-DGGML_NATIVE=OFF",
        "-DCMAKE_CUDA_ARCHITECTURES=86;89",
    ]


def test_build_cmake_flags_windows_with_cuda_paths() -> None:
    cuda_home = Path("/cuda")
    nvcc = cuda_home / "bin" / "nvcc"
    flags = build_cmake_flags(
        arch="89",
        cuda_home=cuda_home,
        nvcc=nvcc,
        platform_key="windows",
    )

    assert flags == [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_CUDA=ON",
        "-DGGML_NATIVE=OFF",
        "-DCMAKE_CUDA_ARCHITECTURES=89",
        "-DGGML_AVX=ON",
        "-DGGML_AVX2=ON",
        "-DGGML_AVX512=OFF",
        "-DGGML_AVX512_VBMI=OFF",
        "-DGGML_AVX512_VNNI=OFF",
        "-DGGML_AVX512_BF16=OFF",
        "-DGGML_AVX_VNNI=OFF",
        "-DLLAMA_OPENSSL=OFF",
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        f"-DCUDAToolkit_ROOT={cuda_home}",
    ]


def test_build_fingerprint_changes_with_inputs(tmp_path: Path) -> None:
    source = _source(tmp_path)
    tools = _toolchain()
    patches_state: dict[str, Any] = {
        "stock": False,
        "entries": [{"path": "p", "sha256": "h"}],
    }

    def fingerprint(
        *,
        platform_key: str = "linux",
        arch: str = "89",
        flags: list[str] | None = None,
        generator: str = "Ninja",
        patches: dict[str, Any] | None = None,
        selected_tools: Toolchain | None = None,
    ) -> str:
        return build_fingerprint(
            platform_key=platform_key,
            arch=arch,
            flags=flags if flags is not None else ["-DFLAG=1"],
            generator=generator,
            source=source,
            patches_state=patches if patches is not None else patches_state,
            tools=selected_tools if selected_tools is not None else tools,
        )

    first = fingerprint()

    assert first == fingerprint()
    assert first != fingerprint(arch="86")
    assert first != fingerprint(platform_key="windows")
    assert first != fingerprint(generator="default")
    assert first != fingerprint(patches={"stock": True, "entries": []})
    assert first != fingerprint(flags=["-DFLAG=2"])
    assert first != fingerprint(selected_tools=_toolchain(cuda_version="12.9"))


@pytest.mark.parametrize(
    ("tools", "platform_key", "expected"),
    [
        (
            _toolchain(ninja=Path("/usr/bin/ninja"), compiler_kind="cl"),
            "windows",
            ("Ninja", ["-G", "Ninja"], []),
        ),
        (
            _toolchain(ninja=Path("/usr/bin/ninja"), compiler_kind="gcc"),
            "windows",
            (
                "Visual Studio 17 2022",
                ["-G", "Visual Studio 17 2022", "-A", "x64"],
                ["--config", "Release"],
            ),
        ),
        (
            _toolchain(),
            "windows",
            (
                "Visual Studio 17 2022",
                ["-G", "Visual Studio 17 2022", "-A", "x64"],
                ["--config", "Release"],
            ),
        ),
        (
            _toolchain(ninja=Path("/usr/bin/ninja")),
            "linux",
            ("Ninja", ["-G", "Ninja"], []),
        ),
        (_toolchain(), "linux", ("default", [], [])),
    ],
)
def test_generator_config(
    tools: Toolchain,
    platform_key: str,
    expected: tuple[str, list[str], list[str]],
) -> None:
    assert build._generator_config(tools, platform_key) == expected


def test_build_environment_sets_cuda_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNRELATED", "kept")
    assert build._build_environment(None)["UNRELATED"] == "kept"

    cuda_home = Path("/opt/cuda")
    environment = build._build_environment(cuda_home)

    assert environment["CUDA_HOME"] == str(cuda_home)
    assert environment["CUDA_PATH"] == str(cuda_home)
    assert environment["UNRELATED"] == "kept"


def test_find_build_binary_prefers_bin_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(build, "binary_name", lambda: "llama-server")
    build_dir = tmp_path / "build"
    (build_dir / "bin").mkdir(parents=True)
    (build_dir / "other").mkdir(parents=True)
    bin_binary = build_dir / "bin" / "llama-server"
    bin_binary.write_text("", encoding="utf-8")
    (build_dir / "other" / "llama-server").write_text("", encoding="utf-8")
    (build_dir / "llama-server").write_text("", encoding="utf-8")

    assert build._find_build_binary(build_dir) == bin_binary


def test_find_build_binary_prefers_shallower_and_sorted_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(build, "binary_name", lambda: "llama-server")
    build_dir = tmp_path / "build"
    (build_dir / "z").mkdir(parents=True)
    (build_dir / "a").mkdir(parents=True)
    shallow = build_dir / "llama-server"
    shallow.write_text("", encoding="utf-8")
    (build_dir / "z" / "llama-server").write_text("", encoding="utf-8")
    (build_dir / "a" / "llama-server").write_text("", encoding="utf-8")

    assert build._find_build_binary(build_dir) == shallow


def test_find_build_binary_missing_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(build, "binary_name", lambda: "llama-server")
    with pytest.raises(BuildError, match="was not found under"):
        build._find_build_binary(tmp_path)


@pytest.mark.parametrize(
    ("name", "platform_key", "expected"),
    [
        ("foo.dll", "windows", True),
        ("FOO.DLL", "windows", True),
        ("foo.so", "windows", False),
        ("libfoo.dylib", "darwin", True),
        ("foo.dylib", "darwin", True),
        ("libfoo.so", "linux", True),
        ("libfoo.so.1", "linux", True),
        ("foo.so", "linux", False),
        ("libfoo.a", "linux", False),
    ],
)
def test_is_shared_library_name(name: str, platform_key: str, expected: bool) -> None:
    assert build._is_shared_library_name(name, platform_key) is expected


def test_collect_shared_libraries_prefers_binary_directory(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    binary_dir = build_dir / "bin"
    binary_dir.mkdir(parents=True)
    binary = binary_dir / "llama-server"
    binary.write_text("", encoding="utf-8")
    first = binary_dir / "libfoo.so"
    first.write_text("first", encoding="utf-8")
    (binary_dir / "libbar.so").write_text("bar", encoding="utf-8")
    second_dir = build_dir / "other"
    second_dir.mkdir()
    second_binary = second_dir / "llama-server"
    second_binary.write_text("", encoding="utf-8")
    (second_dir / "libfoo.so").write_text("second", encoding="utf-8")
    (second_dir / "notes.txt").write_text("note", encoding="utf-8")
    (second_dir / "libdirectory.so").mkdir()

    libraries = build._collect_shared_libraries(second_binary, build_dir, "linux")

    assert libraries == {
        "libbar.so": build_dir / "bin" / "libbar.so",
        "libfoo.so": second_dir / "libfoo.so",
    }


def test_collect_shared_libraries_skips_missing_and_duplicate_directories(
    tmp_path: Path,
) -> None:
    build_dir = tmp_path / "build"
    binary_dir = build_dir / "bin"
    binary_dir.mkdir(parents=True)
    binary = binary_dir / "llama-server"
    binary.write_text("", encoding="utf-8")
    library = binary_dir / "libonly.so"
    library.write_text("", encoding="utf-8")

    libraries = build._collect_shared_libraries(binary, build_dir, "linux")

    assert libraries == {"libonly.so": library}


def test_collect_shared_libraries_reports_iterdir_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_dir = tmp_path / "build"
    binary_dir = build_dir / "bin"
    binary_dir.mkdir(parents=True)
    binary = binary_dir / "llama-server"
    binary.write_text("", encoding="utf-8")
    original_iterdir = Path.iterdir

    def fail_iterdir(self: Path) -> Any:
        if self.resolve() == binary_dir.resolve():
            raise OSError("denied")
        return original_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", fail_iterdir)

    with pytest.raises(BuildError, match="could not inspect build output directory"):
        build._collect_shared_libraries(binary, build_dir, "linux")


def test_cuda_runtime_dlls(tmp_path: Path) -> None:
    cuda_home = tmp_path / "cuda"
    bin_dir = cuda_home / "bin"
    bin_dir.mkdir(parents=True)
    for name in (
        "cudart64_12.dll",
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "nvcc.exe",
        "notes.txt",
    ):
        (bin_dir / name).write_text("", encoding="utf-8")
    (bin_dir / "cudart64_99.dll").mkdir()

    assert build._cuda_runtime_dlls(None, "windows") == {}
    assert build._cuda_runtime_dlls(cuda_home, "linux") == {}
    assert build._cuda_runtime_dlls(tmp_path / "missing", "windows") == {}
    result = build._cuda_runtime_dlls(cuda_home, "windows")
    assert set(result) == {"cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"}
    assert result["cudart64_12.dll"] == bin_dir / "cudart64_12.dll"


def test_cuda_runtime_dlls_warns_when_family_missing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cuda_home = tmp_path / "cuda"
    bin_dir = cuda_home / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "cudart64_13.dll").write_text("", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="glimmer_turbo_xt.build"):
        result = build._cuda_runtime_dlls(cuda_home, "windows")

    assert set(result) == {"cudart64_13.dll"}
    warnings = [
        record.getMessage() for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert any(
        "cublas64_*.dll" in message and "cublasLt64_*.dll" in message for message in warnings
    )
    assert all("cudart64_" not in message for message in warnings)


def test_cuda_runtime_dlls_prefers_bin_x64_and_falls_back_to_bin(tmp_path: Path) -> None:
    cuda_home = tmp_path / "cuda"
    x64_dir = cuda_home / "bin" / "x64"
    bin_dir = cuda_home / "bin"
    x64_dir.mkdir(parents=True)
    bin_dir.mkdir(parents=True, exist_ok=True)

    for name in ("cudart64_13.dll", "cublasLt64_13.dll", "nvcc.exe"):
        (x64_dir / name).write_text("", encoding="utf-8")
    for name in ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"):
        (bin_dir / name).write_text("", encoding="utf-8")

    result = build._cuda_runtime_dlls(cuda_home, "windows")

    assert set(result) == {"cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"}
    assert result["cudart64_13.dll"] == x64_dir / "cudart64_13.dll"
    assert result["cublasLt64_13.dll"] == x64_dir / "cublasLt64_13.dll"
    assert result["cublas64_13.dll"] == bin_dir / "cublas64_13.dll"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("BUILD-INFO.json", True),
        ("llama-server", True),
        ("llama-server.exe", True),
        ("foo.dll", True),
        ("FOO.DLL", True),
        ("libfoo.dylib", True),
        ("libfoo.so", True),
        ("libfoo.so.1", True),
        ("notes.txt", False),
        ("server", False),
    ],
)
def test_is_staged_artifact_name(name: str, expected: bool) -> None:
    assert build._is_staged_artifact_name(name) is expected


def test_remove_stale_dist_files(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "llama-server").write_text("old", encoding="utf-8")
    (dist / "libold.so").write_text("old", encoding="utf-8")
    (dist / "BUILD-INFO.json").write_text("old", encoding="utf-8")
    (dist / "keep.txt").write_text("keep", encoding="utf-8")
    (dist / "old.dll").mkdir()

    build._remove_stale_dist_files(dist)

    assert sorted(path.name for path in dist.iterdir()) == ["keep.txt", "old.dll"]


def test_remove_stale_dist_files_reports_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    with pytest.raises(BuildError, match="could not inspect dist directory"):
        build._remove_stale_dist_files(blocker)

    dist = tmp_path / "dist"
    dist.mkdir()
    artifact = dist / "llama-server"
    artifact.write_text("", encoding="utf-8")
    original_unlink = Path.unlink

    def fail_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == artifact:
            raise OSError("busy")
        original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_unlink)

    with pytest.raises(BuildError, match="could not remove old artifact"):
        build._remove_stale_dist_files(dist)


def test_run_streamed_handles_success_and_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_streaming(
        command: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        on_line: Any = None,
        tail_size: int = 40,
    ) -> CommandStreamResult:
        calls.append({"command": command, "env": env, "on_line": on_line})
        return CommandStreamResult(returncode=0, tail=())

    monkeypatch.setattr(build, "run_streaming", fake_streaming)
    console = _console()

    build._run_streamed(["cmake"], env={"A": "B"}, console=console, context="Configure")

    assert calls[0]["command"] == ["cmake"]
    assert calls[0]["env"] == {"A": "B"}
    assert callable(calls[0]["on_line"])

    def fail_start(*args: object, **kwargs: object) -> CommandStreamResult:
        raise CommandError("not found")

    monkeypatch.setattr(build, "run_streaming", fail_start)
    with pytest.raises(BuildError, match="Configure could not be started"):
        build._run_streamed(["cmake"], env={}, console=console, context="Configure")

    monkeypatch.setattr(
        build,
        "run_streaming",
        lambda *a, **k: CommandStreamResult(returncode=2, tail=("line one", "line two")),
    )
    with pytest.raises(BuildError, match="Build failed with exit code 2") as exc_info:
        build._run_streamed(["cmake"], env={}, console=console, context="Build")
    assert "line one" in str(exc_info.value)
    assert "line two" in str(exc_info.value)


def test_build_source_validates_toolchain(tmp_path: Path) -> None:
    source = _source(tmp_path)
    base_kwargs: dict[str, Any] = {
        "work_dir": tmp_path / "work",
        "dist_dir": tmp_path / "dist",
        "source": source,
        "patches_state": {"stock": False, "entries": []},
        "arch": "89",
        "jobs": 2,
        "cuda_home": None,
        "force": False,
        "previous_state": None,
        "console": _console(),
    }

    with pytest.raises(BuildError, match="CMake is required"):
        build_source(tools=_toolchain(cmake=None), **base_kwargs)

    with pytest.raises(BuildError, match="compiler or Visual Studio"):
        build_source(tools=_toolchain(compiler=None, compiler_kind=None), **base_kwargs)

    with pytest.raises(BuildError, match="CUDA Toolkit"):
        build_source(tools=_toolchain(nvcc=None), **base_kwargs)

    with pytest.raises(BuildError, match="CUDA Toolkit"):
        build_source(tools=_toolchain(cuda_home=None), **base_kwargs)


def test_build_source_requires_source_cmake(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(build, "current_platform", lambda: "linux")
    source = _source(tmp_path, with_cmake=False)

    with pytest.raises(BuildError, match="source directory is incomplete"):
        build_source(
            work_dir=tmp_path / "work",
            dist_dir=tmp_path / "dist",
            source=source,
            patches_state={"stock": False, "entries": []},
            tools=_toolchain(),
            arch="89",
            jobs=2,
            cuda_home=None,
            force=False,
            previous_state=None,
            console=_console(),
        )


def _reuse_fixture(
    tmp_path: Path,
    *,
    binary_name: str = "llama-server",
) -> tuple[SourceInfo, Toolchain, Path, Path, dict[str, Any], str]:
    source = _source(tmp_path)
    tools = _toolchain()
    work_dir = tmp_path / "work"
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(parents=True)
    binary = dist_dir / binary_name
    binary.write_text("", encoding="utf-8")
    flags = build_cmake_flags(
        arch="89",
        cuda_home=tools.cuda_home,
        nvcc=tools.nvcc,
        platform_key="linux",
    )
    patches_state = {"stock": False, "entries": []}
    fingerprint = build_fingerprint(
        platform_key="linux",
        arch="89",
        flags=flags,
        generator="default",
        source=source,
        patches_state=patches_state,
        tools=tools,
    )
    previous: dict[str, Any] = {
        "fingerprint": fingerprint,
        "dist_dir": str(dist_dir),
        "binary": str(binary),
        "custom": "preserved",
    }
    return source, tools, work_dir, dist_dir, previous, fingerprint


@pytest.mark.parametrize(
    ("build_info", "should_reuse"),
    [
        ({"fingerprint": "MATCH", "artifacts": ["llama-server"]}, True),
        ({"fingerprint": "MATCH"}, True),
        ({"fingerprint": "MATCH", "artifacts": "not-a-list"}, True),
        ({"fingerprint": "MATCH", "artifacts": ["llama-server", "missing.so"]}, False),
        ({"fingerprint": "other", "artifacts": ["llama-server"]}, False),
        ({"fingerprint": "MATCH", "artifacts": 123}, True),
        (None, False),
    ],
)
def test_build_source_reuses_valid_build_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    build_info: dict[str, Any] | None,
    should_reuse: bool,
) -> None:
    monkeypatch.setattr(build, "current_platform", lambda: "linux")
    monkeypatch.setattr(build, "binary_name", lambda: "llama-server")
    source, tools, work_dir, dist_dir, previous, fingerprint = _reuse_fixture(tmp_path)
    if build_info is not None:
        info = dict(build_info)
        if info.get("fingerprint") == "MATCH":
            info["fingerprint"] = fingerprint
        (dist_dir / "BUILD-INFO.json").write_text(json.dumps(info), encoding="utf-8")
    calls: list[list[str]] = []

    def fake_streaming(command: list[str], **kwargs: Any) -> CommandStreamResult:
        calls.append(command)
        if "--build" in command:
            build_dir = Path(command[command.index("--build") + 1])
            (build_dir / "bin").mkdir(parents=True, exist_ok=True)
            (build_dir / "bin" / "llama-server").write_text("", encoding="utf-8")
        return CommandStreamResult(0, ())

    monkeypatch.setattr(build, "run_streaming", fake_streaming)
    if not should_reuse and build_info is None:
        (dist_dir / "BUILD-INFO.json").unlink(missing_ok=True)

    outcome = build_source(
        work_dir=work_dir,
        dist_dir=dist_dir,
        source=source,
        patches_state={"stock": False, "entries": []},
        tools=tools,
        arch="89",
        jobs=2,
        cuda_home=None,
        force=False,
        previous_state=previous,
        console=_console(),
    )

    assert isinstance(outcome, BuildOutcome)
    if should_reuse and build_info is not None:
        assert calls == []
        assert outcome.state == previous
        assert outcome.fingerprint == fingerprint
    else:
        assert len(calls) == 2


def test_build_source_rebuilds_when_force_or_missing_binary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(build, "current_platform", lambda: "linux")
    monkeypatch.setattr(build, "binary_name", lambda: "llama-server")
    source, tools, work_dir, dist_dir, previous, _fingerprint = _reuse_fixture(tmp_path)
    (dist_dir / "BUILD-INFO.json").write_text(
        json.dumps({"fingerprint": previous["fingerprint"], "artifacts": ["llama-server"]}),
        encoding="utf-8",
    )
    previous["binary"] = str(dist_dir / "missing")
    calls: list[list[str]] = []

    def fake_streaming(command: list[str], **kwargs: Any) -> CommandStreamResult:
        calls.append(command)
        if "--build" in command:
            build_dir = Path(command[command.index("--build") + 1])
            (build_dir / "bin").mkdir(parents=True, exist_ok=True)
            (build_dir / "bin" / "llama-server").write_text("", encoding="utf-8")
        return CommandStreamResult(0, ())

    monkeypatch.setattr(build, "run_streaming", fake_streaming)

    build_source(
        work_dir=work_dir,
        dist_dir=dist_dir,
        source=source,
        patches_state={"stock": False, "entries": []},
        tools=tools,
        arch="89",
        jobs=2,
        cuda_home=None,
        force=False,
        previous_state=previous,
        console=_console(),
    )
    assert len(calls) == 2

    calls.clear()
    build_source(
        work_dir=work_dir,
        dist_dir=dist_dir,
        source=source,
        patches_state={"stock": False, "entries": []},
        tools=tools,
        arch="89",
        jobs=2,
        cuda_home=None,
        force=True,
        previous_state=previous,
        console=_console(),
    )
    assert len(calls) == 2


def test_build_source_rebuilds_with_corrupt_build_info(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(build, "current_platform", lambda: "linux")
    monkeypatch.setattr(build, "binary_name", lambda: "llama-server")
    source, tools, work_dir, dist_dir, previous, _fingerprint = _reuse_fixture(tmp_path)
    calls: list[list[str]] = []

    def fake_streaming(command: list[str], **kwargs: Any) -> CommandStreamResult:
        calls.append(command)
        if "--build" in command:
            build_dir = Path(command[command.index("--build") + 1])
            (build_dir / "bin").mkdir(parents=True, exist_ok=True)
            (build_dir / "bin" / "llama-server").write_text("", encoding="utf-8")
        return CommandStreamResult(0, ())

    monkeypatch.setattr(build, "run_streaming", fake_streaming)

    for content in ("{not json", "[]", None):
        (dist_dir / "BUILD-INFO.json").unlink(missing_ok=True)
        if content is not None:
            (dist_dir / "BUILD-INFO.json").write_text(content, encoding="utf-8")
        calls.clear()
        build_source(
            work_dir=work_dir,
            dist_dir=dist_dir,
            source=source,
            patches_state={"stock": False, "entries": []},
            tools=tools,
            arch="89",
            jobs=2,
            cuda_home=None,
            force=False,
            previous_state=previous,
            console=_console(),
        )
        assert len(calls) == 2


def test_build_source_full_build_stages_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(build, "current_platform", lambda: "linux")
    monkeypatch.setattr(build, "binary_name", lambda: "llama-server")
    source = _source(tmp_path)
    tools = _toolchain()
    work_dir = tmp_path / "work"
    dist_dir = tmp_path / "dist"
    cuda_home = tmp_path / "cuda-override"
    build_dir = work_dir / "work" / "build"
    build_dir.mkdir(parents=True)
    (build_dir / "stale.txt").write_text("stale", encoding="utf-8")
    dist_dir.mkdir()
    (dist_dir / "old.dll").write_text("old", encoding="utf-8")
    (dist_dir / "keep.txt").write_text("keep", encoding="utf-8")
    calls: list[dict[str, Any]] = []

    def fake_streaming(
        command: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        on_line: Any = None,
        tail_size: int = 40,
    ) -> CommandStreamResult:
        calls.append({"command": command, "env": env, "on_line": on_line})
        if "--build" in command:
            target_build_dir = Path(command[command.index("--build") + 1])
            (target_build_dir / "bin").mkdir(parents=True, exist_ok=True)
            (target_build_dir / "bin" / "llama-server").write_text("bin", encoding="utf-8")
            (target_build_dir / "bin" / "libfoo.so").write_text("lib", encoding="utf-8")
        return CommandStreamResult(0, ())

    monkeypatch.setattr(build, "run_streaming", fake_streaming)
    output = io.StringIO()
    console = Console(stdout=output, stderr=io.StringIO())

    outcome = build_source(
        work_dir=work_dir,
        dist_dir=dist_dir,
        source=source,
        patches_state={"stock": False, "entries": [{"path": "p", "sha256": "h"}]},
        tools=tools,
        arch="86;89",
        jobs=4,
        cuda_home=cuda_home,
        force=False,
        previous_state=None,
        console=console,
    )

    assert len(calls) == 2
    configure = calls[0]["command"]
    build_command = calls[1]["command"]
    assert configure[:5] == [str(tools.cmake), "-S", str(source.path), "-B", str(build_dir)]
    assert "-DCMAKE_CUDA_ARCHITECTURES=86;89" in configure
    assert f"-DCUDAToolkit_ROOT={cuda_home}" in configure
    assert build_command[:6] == [
        str(tools.cmake),
        "--build",
        str(build_dir),
        "--target",
        "llama-server",
        "--parallel",
    ]
    assert build_command[6] == "4"
    assert calls[0]["env"] is not None
    assert calls[0]["env"]["CUDA_HOME"] == str(cuda_home)
    assert not (build_dir / "stale.txt").exists()

    binary = dist_dir / "llama-server"
    assert outcome.binary == binary
    assert outcome.bin_dir == dist_dir
    assert outcome.dist_dir == dist_dir
    assert binary.read_text(encoding="utf-8") == "bin"
    assert (dist_dir / "libfoo.so").read_text(encoding="utf-8") == "lib"
    assert not (dist_dir / "old.dll").exists()
    assert (dist_dir / "keep.txt").exists()
    assert outcome.state["arch"] == "86;89"
    assert outcome.state["jobs"] == 4
    assert outcome.state["generator"] == "default"
    assert outcome.state["source_commit"] == source.commit
    assert outcome.state["fingerprint"] == outcome.fingerprint
    assert outcome.state["tools"]["cmake"] == "cmake version 3.30"
    assert "== Configuring llama.cpp (arch 86;89, generator default)" in output.getvalue()

    build_info = json.loads((dist_dir / "BUILD-INFO.json").read_text(encoding="utf-8"))
    assert build_info["schema_version"] == 1
    assert build_info["platform"] == "linux"
    assert build_info["arch"] == "86;89"
    assert build_info["llama"]["commit"] == source.commit
    assert build_info["patches"] == [{"path": "p", "sha256": "h"}]
    assert build_info["stock"] is False
    assert build_info["binary"] == "llama-server"
    assert build_info["artifacts"] == ["libfoo.so", "llama-server"]
    assert build_info["fingerprint"] == outcome.fingerprint
    assert build_info["cuda"]["home"] == str(cuda_home)


def test_build_source_windows_stages_dlls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(build, "current_platform", lambda: "windows")
    monkeypatch.setattr(build, "binary_name", lambda: "llama-server.exe")
    source = _source(tmp_path)
    cuda_home = tmp_path / "cuda"
    (cuda_home / "bin").mkdir(parents=True)
    (cuda_home / "bin" / "cudart64_12.dll").write_text("runtime", encoding="utf-8")
    tools = _toolchain(
        ninja=Path("/usr/bin/ninja"),
        compiler_kind="cl",
        cuda_home=cuda_home,
        nvcc=cuda_home / "bin" / "nvcc.exe",
    )

    def fake_streaming(command: list[str], **kwargs: Any) -> CommandStreamResult:
        if "--build" in command:
            target_build_dir = Path(command[command.index("--build") + 1])
            (target_build_dir / "bin").mkdir(parents=True, exist_ok=True)
            (target_build_dir / "bin" / "llama-server.exe").write_text("exe", encoding="utf-8")
            (target_build_dir / "bin" / "ggml.dll").write_text("dll", encoding="utf-8")
        return CommandStreamResult(0, ())

    monkeypatch.setattr(build, "run_streaming", fake_streaming)

    outcome = build_source(
        work_dir=tmp_path / "work",
        dist_dir=tmp_path / "dist",
        source=source,
        patches_state={"stock": True, "entries": []},
        tools=tools,
        arch="89",
        jobs=1,
        cuda_home=None,
        force=False,
        previous_state=None,
        console=_console(),
    )

    assert outcome.state["generator"] == "Ninja"
    assert (outcome.dist_dir / "llama-server.exe").is_file()
    assert (outcome.dist_dir / "ggml.dll").is_file()
    assert (outcome.dist_dir / "cudart64_12.dll").is_file()


def test_build_source_reports_build_directory_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(build, "current_platform", lambda: "linux")
    monkeypatch.setattr(build, "binary_name", lambda: "llama-server")
    source = _source(tmp_path)
    tools = _toolchain()
    work_dir = tmp_path / "work"
    (work_dir / "work" / "build").mkdir(parents=True)

    def fail_rmtree(path: Path, *args: object, **kwargs: object) -> None:
        raise OSError("busy")

    monkeypatch.setattr(build.shutil, "rmtree", fail_rmtree)
    with pytest.raises(BuildError, match="could not clean previous build directory"):
        build_source(
            work_dir=work_dir,
            dist_dir=tmp_path / "dist",
            source=source,
            patches_state={"stock": False, "entries": []},
            tools=tools,
            arch="89",
            jobs=2,
            cuda_home=None,
            force=False,
            previous_state=None,
            console=_console(),
        )

    work_dir_2 = tmp_path / "work2"
    (work_dir_2 / "work").mkdir(parents=True)
    (work_dir_2 / "work" / "build").write_text("file", encoding="utf-8")
    monkeypatch.setattr(build.shutil, "rmtree", lambda *a, **k: None)
    with pytest.raises(BuildError, match="could not create build directory"):
        build_source(
            work_dir=work_dir_2,
            dist_dir=tmp_path / "dist2",
            source=source,
            patches_state={"stock": False, "entries": []},
            tools=tools,
            arch="89",
            jobs=2,
            cuda_home=None,
            force=False,
            previous_state=None,
            console=_console(),
        )


def test_build_source_reports_staging_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(build, "current_platform", lambda: "linux")
    monkeypatch.setattr(build, "binary_name", lambda: "llama-server")
    source = _source(tmp_path)
    tools = _toolchain()

    def fake_streaming(command: list[str], **kwargs: Any) -> CommandStreamResult:
        if "--build" in command:
            target_build_dir = Path(command[command.index("--build") + 1])
            (target_build_dir / "bin").mkdir(parents=True, exist_ok=True)
            (target_build_dir / "bin" / "llama-server").write_text("bin", encoding="utf-8")
        return CommandStreamResult(0, ())

    monkeypatch.setattr(build, "run_streaming", fake_streaming)

    dist_blocker = tmp_path / "dist-file"
    dist_blocker.write_text("file", encoding="utf-8")
    with pytest.raises(BuildError, match="could not create dist directory"):
        build_source(
            work_dir=tmp_path / "work1",
            dist_dir=dist_blocker,
            source=source,
            patches_state={"stock": False, "entries": []},
            tools=tools,
            arch="89",
            jobs=1,
            cuda_home=None,
            force=False,
            previous_state=None,
            console=_console(),
        )

    original_copy2 = build.shutil.copy2

    def fail_copy2(src: object, dst: object, *args: object, **kwargs: object) -> None:
        raise OSError("copy failed")

    monkeypatch.setattr(build.shutil, "copy2", fail_copy2)
    with pytest.raises(BuildError, match="could not stage build artifacts"):
        build_source(
            work_dir=tmp_path / "work2",
            dist_dir=tmp_path / "dist2",
            source=source,
            patches_state={"stock": False, "entries": []},
            tools=tools,
            arch="89",
            jobs=1,
            cuda_home=None,
            force=False,
            previous_state=None,
            console=_console(),
        )

    monkeypatch.setattr(build.shutil, "copy2", original_copy2)
    original_write_text = Path.write_text

    def fail_write_text(self: Path, *args: Any, **kwargs: Any) -> int:
        if self.name == "BUILD-INFO.json":
            raise OSError("disk full")
        return original_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_write_text)
    with pytest.raises(BuildError, match=r"could not write .*BUILD-INFO.json"):
        build_source(
            work_dir=tmp_path / "work3",
            dist_dir=tmp_path / "dist3",
            source=source,
            patches_state={"stock": False, "entries": []},
            tools=tools,
            arch="89",
            jobs=1,
            cuda_home=None,
            force=False,
            previous_state=None,
            console=_console(),
        )
