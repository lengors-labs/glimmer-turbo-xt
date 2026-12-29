"""Tests for build toolchain, GPU detection, and installation helpers."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any, override

import pytest

from glimmer_turbo_xt import tools
from glimmer_turbo_xt.commands import CommandOutput, CommandStreamResult
from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.exceptions import CommandError, ToolError
from glimmer_turbo_xt.tools import (
    GpuInfo,
    Toolchain,
    VisualStudioInfo,
    attempt_tool_install,
    detect_tools,
    ensure_source_tools,
    format_missing_instructions,
    resolve_arch,
    tool_versions,
)

_DEFAULT_GPU = GpuInfo("RTX 4090", "8.9", 24576)


def _toolchain(
    *,
    git: Path | None = Path("/usr/bin/git"),
    git_version: str | None = "git version 2.45",
    cmake: Path | None = Path("/usr/bin/cmake"),
    cmake_version: str | None = "cmake version 3.30",
    ninja: Path | None = None,
    ninja_version: str | None = None,
    make: Path | None = None,
    make_version: str | None = None,
    compiler: Path | None = Path("/usr/bin/c++"),
    compiler_version: str | None = "c++ 13",
    compiler_kind: str | None = "gcc",
    visual_studio: VisualStudioInfo | None = None,
    cuda_home: Path | None = Path("/usr/local/cuda"),
    nvcc: Path | None = Path("/usr/local/cuda/bin/nvcc"),
    cuda_version: str | None = "12.8",
    nvidia_smi: Path | None = Path("/usr/bin/nvidia-smi"),
    gpu: GpuInfo | None = _DEFAULT_GPU,
    python_version: str = "3.13.5",
    uv: Path | None = Path("/usr/bin/uv"),
    uv_version: str | None = "uv 0.14.0",
    free_disk_bytes: int | None = 100 * 1024**3,
) -> Toolchain:
    return Toolchain(
        git=git,
        git_version=git_version,
        cmake=cmake,
        cmake_version=cmake_version,
        ninja=ninja,
        ninja_version=ninja_version,
        make=make,
        make_version=make_version,
        compiler=compiler,
        compiler_version=compiler_version,
        compiler_kind=compiler_kind,
        visual_studio=visual_studio,
        cuda_home=cuda_home,
        nvcc=nvcc,
        cuda_version=cuda_version,
        nvidia_smi=nvidia_smi,
        gpu=gpu,
        python_version=python_version,
        uv=uv,
        uv_version=uv_version,
        free_disk_bytes=free_disk_bytes,
    )


class _InteractiveConsole(Console):
    def __init__(self, *, interactive: bool = True, answer: bool = True) -> None:
        super().__init__(stdout=io.StringIO(), stderr=io.StringIO())
        self.interactive = interactive
        self.answer = answer
        self.questions: list[str] = []

    @override
    def is_interactive(self) -> bool:
        return self.interactive

    @override
    def confirm(
        self,
        question: str,
        *,
        default: bool = False,
        yes_accepts: bool | None = None,
    ) -> bool:
        self.questions.append(question)
        return self.answer


def _out(returncode: int = 0, stdout: str = "", stderr: str = "") -> CommandOutput:
    return CommandOutput(args=("tool",), returncode=returncode, stdout=stdout, stderr=stderr)


def _console() -> Console:
    return Console(stdout=io.StringIO(), stderr=io.StringIO())


def test_gpu_info_arch() -> None:
    assert GpuInfo("RTX 4090", "8.9", 24576).arch == "89"
    assert GpuInfo("RTX 3090", "8.6", 24576).arch == "86"


def test_toolchain_compiler_available_and_missing_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools, "current_platform", lambda: "linux")
    assert _toolchain(compiler=Path("/c++")).compiler_available() is True
    assert (
        _toolchain(
            compiler=None,
            visual_studio=VisualStudioInfo("/vs", "17.0"),
        ).compiler_available()
        is False
    )
    monkeypatch.setattr(tools, "current_platform", lambda: "windows")
    assert (
        _toolchain(
            compiler=None,
            visual_studio=VisualStudioInfo("/vs", "17.0"),
        ).compiler_available()
        is True
    )
    assert _toolchain(compiler=None).compiler_available() is False

    complete = _toolchain()
    assert complete.missing_keys(arch_known=False) == set()
    assert complete.missing_keys(arch_known=True) == set()

    empty = _toolchain(
        git=None,
        cmake=None,
        compiler=None,
        compiler_kind=None,
        cuda_home=None,
        nvcc=None,
        nvidia_smi=None,
        gpu=None,
    )
    assert empty.missing_keys(arch_known=True) == {"git", "cmake", "compiler", "cuda"}
    assert empty.missing_keys(arch_known=False) == {
        "git",
        "cmake",
        "compiler",
        "cuda",
        "gpu",
    }

    no_gpu_probe = _toolchain(nvidia_smi=None, gpu=None)
    assert no_gpu_probe.missing_keys(arch_known=True) == set()
    assert no_gpu_probe.missing_keys(arch_known=False) == {"gpu"}


def test_which_and_first_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools.shutil, "which", lambda name: f"/bin/{name}")
    assert tools._which("git") == Path("/bin/git")
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    assert tools._which("git") is None

    assert tools._first_line("\n  \n version 1 \nversion 2\n") == "version 1"
    assert tools._first_line("  \n") is None


def test_run_version_success_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools, "run_capture", lambda *a, **k: _out(stdout="v1\nline2", stderr=""))
    assert tools._run_version(Path("tool"), ("--version",)) == "v1"

    monkeypatch.setattr(tools, "run_capture", lambda *a, **k: _out(stdout="", stderr="err version"))
    assert tools._run_version(Path("tool"), ("--version",)) == "err version"

    monkeypatch.setattr(tools, "run_capture", lambda *a, **k: _out(stdout="", stderr=""))

    def fail_capture(*args: object, **kwargs: object) -> CommandOutput:
        raise CommandError("missing")

    monkeypatch.setattr(tools, "run_capture", fail_capture)
    assert tools._run_version(Path("tool"), ()) is None


def test_detect_gpu_variants(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(tools, "_which", lambda name: None)
    assert tools._detect_gpu() == (None, None)

    smi = Path("/usr/bin/nvidia-smi")
    monkeypatch.setattr(tools, "_which", lambda name: smi)

    def fail_capture(*args: object, **kwargs: object) -> CommandOutput:
        raise CommandError("probe failed")

    monkeypatch.setattr(tools, "run_capture", fail_capture)
    with caplog.at_level("DEBUG", logger="glimmer_turbo_xt.tools"):
        assert tools._detect_gpu() == (smi, None)
    assert "nvidia-smi probe failed" in caplog.text

    monkeypatch.setattr(tools, "run_capture", lambda *a, **k: _out(returncode=1))
    with caplog.at_level("DEBUG", logger="glimmer_turbo_xt.tools"):
        assert tools._detect_gpu() == (smi, None)
    assert "exited with code 1" in caplog.text

    stdout = (
        "\n"
        "not, enough\n"
        "invalid, 100, GPU\n"
        "8.9, 24564 MiB, NVIDIA GeForce RTX 4090\n"
        "8.6, 24576, RTX 3090\n"
    )
    monkeypatch.setattr(tools, "run_capture", lambda *a, **k: _out(stdout=stdout))
    assert tools._detect_gpu() == (
        smi,
        GpuInfo("NVIDIA GeForce RTX 4090", "8.9", 24564),
    )

    monkeypatch.setattr(
        tools,
        "run_capture",
        lambda *a, **k: _out(stdout="8.6, unknown, \n"),
    )
    assert tools._detect_gpu() == (smi, GpuInfo("NVIDIA GPU", "8.6", 0))

    monkeypatch.setattr(tools, "run_capture", lambda *a, **k: _out(stdout="bad\n"))
    assert tools._detect_gpu() == (smi, None)


def test_nvcc_name_and_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools, "current_platform", lambda: "windows")
    assert tools._nvcc_name() == "nvcc.exe"
    monkeypatch.setattr(tools, "current_platform", lambda: "linux")
    assert tools._nvcc_name() == "nvcc"

    monkeypatch.setattr(tools, "_run_version", lambda path, args: None)
    assert tools._nvcc_version(Path("nvcc")) is None

    monkeypatch.setattr(
        tools,
        "_run_version",
        lambda path, args: "Cuda compilation tools, release 12.8, V12.8.61",
    )
    assert tools._nvcc_version(Path("nvcc")) == "12.8"

    monkeypatch.setattr(tools, "_run_version", lambda path, args: "unknown nvcc output")
    assert tools._nvcc_version(Path("nvcc")) == "unknown nvcc output"


def test_cuda_candidates_from_environment_and_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_HOME", "/opt/cuda-home")
    monkeypatch.setenv("CUDA_PATH", "/opt/cuda-path")
    monkeypatch.setattr(
        tools,
        "_which",
        lambda name: Path("/usr/local/bin/nvcc") if name == "nvcc" else None,
    )
    monkeypatch.setattr(tools, "current_platform", lambda: "linux")

    candidates = tools._cuda_candidates()

    assert Path("/opt/cuda-home") in candidates
    assert Path("/opt/cuda-path") in candidates
    assert Path("/usr/local") in candidates
    assert Path("/opt/cuda") in candidates
    assert Path("/usr/local/cuda") in candidates
    nvcc_index = candidates.index(Path("/usr/local"))
    assert nvcc_index >= 2


def test_cuda_candidates_windows_program_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    toolkit_root = tmp_path / "NVIDIA GPU Computing Toolkit" / "CUDA"
    (toolkit_root / "v12.8").mkdir(parents=True)
    (toolkit_root / "v12.4").mkdir()
    monkeypatch.setenv("PROGRAMFILES", str(tmp_path))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(tools, "_which", lambda name: None)
    monkeypatch.setattr(tools, "current_platform", lambda: "windows")

    candidates = tools._cuda_candidates()

    assert candidates == [toolkit_root / "v12.8", toolkit_root / "v12.4"]


def test_cuda_candidates_linux_globs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(tools, "_which", lambda name: None)
    monkeypatch.setattr(tools, "current_platform", lambda: "linux")
    original_is_dir = Path.is_dir
    original_glob = Path.glob

    def fake_is_dir(self: Path) -> bool:
        if self == Path("/usr/local"):
            return True
        return original_is_dir(self)

    def fake_glob(self: Path, pattern: str) -> Any:
        if self == Path("/usr/local") and pattern == "cuda-*":
            return iter([Path("/usr/local/cuda-12.4"), Path("/usr/local/cuda-12.8")])
        return original_glob(self, pattern)

    monkeypatch.setattr(Path, "is_dir", fake_is_dir)
    monkeypatch.setattr(Path, "glob", fake_glob)

    candidates = tools._cuda_candidates()

    assert Path("/usr/local/cuda-12.4") in candidates
    assert Path("/usr/local/cuda-12.8") in candidates
    assert candidates.index(Path("/usr/local/cuda-12.8")) < candidates.index(
        Path("/usr/local/cuda-12.4")
    )


def test_detect_cuda_explicit_path(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="CUDA home directory does not exist"):
        tools._detect_cuda(tmp_path / "missing")

    empty_home = tmp_path / "cuda-empty"
    empty_home.mkdir()
    assert tools._detect_cuda(empty_home) == (empty_home.resolve(), None, None)

    cuda_home = tmp_path / "cuda"
    resolved_home = cuda_home.resolve()
    nvcc = resolved_home / "bin" / tools._nvcc_name()
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("", encoding="utf-8")
    assert tools._detect_cuda(cuda_home) == (resolved_home, nvcc, None)


def test_detect_cuda_auto_search(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing"
    fallback = tmp_path / "cuda-fallback"
    fallback.mkdir()
    selected = tmp_path / "cuda-selected"
    resolved_selected = selected.resolve()
    nvcc = resolved_selected / "bin" / tools._nvcc_name()
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        tools,
        "_cuda_candidates",
        lambda: [missing, fallback, fallback, tmp_path / "fallback2", selected, tmp_path / "later"],
    )
    monkeypatch.setattr(tools, "_nvcc_version", lambda path: "12.8")

    assert tools._detect_cuda(None) == (resolved_selected, nvcc, "12.8")

    monkeypatch.setattr(tools, "_cuda_candidates", lambda: [missing, fallback])
    assert tools._detect_cuda(None) == (fallback.resolve(), None, None)

    monkeypatch.setattr(tools, "_cuda_candidates", lambda: [missing])
    assert tools._detect_cuda(None) == (None, None, None)


def test_detect_cuda_skips_unresolvable_candidate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    good = tmp_path / "good"
    good.mkdir()
    bad = tmp_path / "bad"
    monkeypatch.setattr(tools, "_cuda_candidates", lambda: [bad, good])
    original_resolve = Path.resolve

    def fake_resolve(self: Path, *args: Any, **kwargs: Any) -> Path:
        if self == bad:
            raise OSError("bad path")
        return original_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    home, nvcc, version = tools._detect_cuda(None)

    assert home == good.resolve()
    assert nvcc is None
    assert version is None


def _setup_vswhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    program_files = tmp_path / "Program Files (x86)"
    vswhere = program_files / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    vswhere.parent.mkdir(parents=True)
    vswhere.write_text("", encoding="utf-8")
    monkeypatch.setenv("PROGRAMFILES(X86)", str(program_files))
    return vswhere


def test_detect_visual_studio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(tools, "current_platform", lambda: "linux")
    assert tools._detect_visual_studio() is None

    monkeypatch.setattr(tools, "current_platform", lambda: "windows")
    monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path / "missing"))
    assert tools._detect_visual_studio() is None

    _setup_vswhere(tmp_path, monkeypatch)
    installation = tmp_path / "VS"
    installation.mkdir()

    def fake_capture(args: list[str], **kwargs: Any) -> CommandOutput:
        if "installationPath" in args:
            return _out(stdout=f"{installation}\n")
        if "installationVersion" in args:
            return _out(stdout="17.10.0\n")
        raise AssertionError(args)

    monkeypatch.setattr(tools, "run_capture", fake_capture)
    assert tools._detect_visual_studio() == VisualStudioInfo(str(installation), "17.10.0")

    def version_fails(args: list[str], **kwargs: Any) -> CommandOutput:
        if "installationPath" in args:
            return _out(stdout=f"{installation}\n")
        raise CommandError("version failed")

    monkeypatch.setattr(tools, "run_capture", version_fails)
    assert tools._detect_visual_studio() == VisualStudioInfo(str(installation), None)

    def version_nonzero(args: list[str], **kwargs: Any) -> CommandOutput:
        if "installationPath" in args:
            return _out(stdout=f"{installation}\n")
        return _out(returncode=1, stderr="no version")

    monkeypatch.setattr(tools, "run_capture", version_nonzero)
    assert tools._detect_visual_studio() == VisualStudioInfo(str(installation), None)

    def path_fails(args: list[str], **kwargs: Any) -> CommandOutput:
        raise CommandError("vswhere failed")

    monkeypatch.setattr(tools, "run_capture", path_fails)
    assert tools._detect_visual_studio() is None

    def path_nonzero(args: list[str], **kwargs: Any) -> CommandOutput:
        return _out(returncode=1)

    monkeypatch.setattr(tools, "run_capture", path_nonzero)
    assert tools._detect_visual_studio() is None

    def path_missing_dir(args: list[str], **kwargs: Any) -> CommandOutput:
        return _out(stdout=str(tmp_path / "missing-install") + "\n")

    monkeypatch.setattr(tools, "run_capture", path_missing_dir)
    assert tools._detect_visual_studio() is None


def test_detect_compiler_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools, "current_platform", lambda: "windows")
    visual_studio = VisualStudioInfo("/vs", "17.0")
    cl_path = Path("/cl.exe")
    monkeypatch.setattr(tools, "_which", lambda name: cl_path)
    monkeypatch.setattr(tools, "_detect_visual_studio", lambda: visual_studio)
    monkeypatch.setattr(tools, "_run_version", lambda path, args: "cl 19")
    assert tools._detect_compiler() == (cl_path, "cl 19", "cl", visual_studio)

    monkeypatch.setattr(tools, "_run_version", lambda path, args: None)
    assert tools._detect_compiler() == (cl_path, "17.0", "cl", visual_studio)

    monkeypatch.setattr(tools, "_which", lambda name: None)
    assert tools._detect_compiler() == (None, "17.0", "msvc", visual_studio)

    monkeypatch.setattr(tools, "_detect_visual_studio", lambda: None)
    assert tools._detect_compiler() == (None, None, None, None)


def test_detect_compiler_posix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools, "current_platform", lambda: "linux")
    compiler = Path("/usr/bin/g++")
    monkeypatch.setattr(
        tools,
        "_which",
        lambda name: compiler if name == "g++" else None,
    )
    monkeypatch.setattr(tools, "_run_version", lambda path, args: "g++ 13")
    assert tools._detect_compiler() == (compiler, "g++ 13", "gcc", None)

    monkeypatch.setattr(
        tools,
        "_which",
        lambda name: Path("/usr/bin/clang++") if name == "clang++" else None,
    )
    monkeypatch.setattr(tools, "_run_version", lambda path, args: "clang version 18")
    assert tools._detect_compiler() == (
        Path("/usr/bin/clang++"),
        "clang version 18",
        "clang",
        None,
    )

    monkeypatch.setattr(tools, "_which", lambda name: Path("/usr/bin/c++"))
    monkeypatch.setattr(tools, "_run_version", lambda path, args: None)
    assert tools._detect_compiler() == (Path("/usr/bin/c++"), None, "gcc", None)

    monkeypatch.setattr(tools, "_which", lambda name: None)
    assert tools._detect_compiler() == (None, None, None, None)


def test_free_disk_bytes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    free = tools._free_disk_bytes(tmp_path)
    assert free is not None
    assert free > 0

    nested = tmp_path / "missing" / "nested"
    assert tools._free_disk_bytes(nested) is not None

    def fail_usage(path: Path) -> Any:
        raise OSError("statvfs failed")

    monkeypatch.setattr(tools.shutil, "disk_usage", fail_usage)
    assert tools._free_disk_bytes(tmp_path) is None


def test_detect_tools_populates_toolchain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = {
        "git": Path("/bin/git"),
        "cmake": Path("/bin/cmake"),
        "ninja": Path("/bin/ninja"),
        "make": Path("/bin/make"),
        "uv": Path("/bin/uv"),
    }
    monkeypatch.setattr(tools, "_which", lambda name: paths.get(name))
    monkeypatch.setattr(tools.platform, "python_version", lambda: "3.13.9")
    monkeypatch.setattr(
        tools,
        "_detect_compiler",
        lambda: (Path("/bin/c++"), "c++ 13", "gcc", None),
    )
    monkeypatch.setattr(
        tools,
        "_detect_cuda",
        lambda explicit: (Path("/cuda"), Path("/cuda/bin/nvcc"), "12.8"),
    )
    monkeypatch.setattr(
        tools,
        "_detect_gpu",
        lambda: (Path("/bin/nvidia-smi"), GpuInfo("RTX 4090", "8.9", 24576)),
    )
    monkeypatch.setattr(
        tools,
        "_run_version",
        lambda path, args: f"{path.name} version",
    )
    monkeypatch.setattr(tools, "_free_disk_bytes", lambda path: 12345)

    toolchain = detect_tools(work_dir=tmp_path)

    assert toolchain.git == Path("/bin/git")
    assert toolchain.git_version == "git version"
    assert toolchain.cmake_version == "cmake version"
    assert toolchain.ninja_version == "ninja version"
    assert toolchain.make_version == "make version"
    assert toolchain.uv_version == "uv version"
    assert toolchain.compiler == Path("/bin/c++")
    assert toolchain.cuda_home == Path("/cuda")
    assert toolchain.nvcc == Path("/cuda/bin/nvcc")
    assert toolchain.cuda_version == "12.8"
    assert toolchain.gpu == GpuInfo("RTX 4090", "8.9", 24576)
    assert toolchain.python_version == "3.13.9"
    assert toolchain.free_disk_bytes == 12345

    monkeypatch.setattr(tools, "_which", lambda name: None)
    monkeypatch.setattr(tools, "_detect_compiler", lambda: (None, None, None, None))
    monkeypatch.setattr(tools, "_detect_cuda", lambda explicit: (None, None, None))
    monkeypatch.setattr(tools, "_detect_gpu", lambda: (None, None))
    monkeypatch.setattr(tools, "_free_disk_bytes", lambda path: None)
    empty = detect_tools(work_dir=tmp_path)
    assert empty.git is None
    assert empty.git_version is None
    assert empty.uv_version is None
    assert empty.compiler_kind is None


def test_tool_versions_and_labels() -> None:
    with_vs = _toolchain(
        ninja=Path("/bin/ninja"),
        ninja_version="1.12",
        make=Path("/bin/make"),
        make_version="4.4",
        visual_studio=VisualStudioInfo("/vs", "17.0"),
    )
    versions = tool_versions(with_vs)
    assert versions["git"] == "git version 2.45"
    assert versions["ninja"] == "1.12"
    assert versions["make"] == "4.4"
    assert versions["visual_studio"] == "17.0"
    assert versions["python"] == "3.13.5"
    assert versions["uv"] == "uv 0.14.0"

    without_vs = tool_versions(_toolchain(visual_studio=None))
    assert without_vs["visual_studio"] is None

    assert tools._labels({"gpu", "cuda"}) == "CUDA Toolkit (nvcc), NVIDIA driver / nvidia-smi"


@pytest.mark.parametrize(
    ("platform_key", "keys", "expected_fragments"),
    [
        (
            "windows",
            {"git", "cmake", "compiler", "cuda", "gpu"},
            [
                "winget install --id Git.Git -e",
                "winget install --id Kitware.CMake -e",
                "Visual Studio 2022 Build Tools",
                "developer.nvidia.com/cuda-downloads",
                "--arch 89 / --universal",
            ],
        ),
        (
            "windows",
            {"git", "gpu"},
            ["winget install --id Git.Git -e", "--arch 89 / --universal"],
        ),
        (
            "linux",
            {"git", "cmake", "compiler", "cuda", "gpu"},
            [
                "Debian/Ubuntu: sudo apt-get install -y git",
                "Debian/Ubuntu: sudo apt-get install -y cmake",
                "Debian/Ubuntu: sudo apt-get install -y build-essential",
                "developer.nvidia.com/cuda-downloads",
                "--arch 89 / --universal",
            ],
        ),
        (
            "linux",
            {"cmake"},
            ["sudo apt-get install -y cmake"],
        ),
    ],
)
def test_format_missing_instructions(
    platform_key: str,
    keys: set[str],
    expected_fragments: list[str],
) -> None:
    text = format_missing_instructions(keys, platform_key=platform_key)
    assert text.startswith("Missing required tools:")
    for fragment in expected_fragments:
        assert fragment in text


def test_needs_sudo_and_sudo_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools.os, "name", "nt")
    assert tools._needs_sudo() is False
    assert tools._sudo_prefix() == []

    monkeypatch.setattr(tools.os, "name", "posix")
    monkeypatch.setattr(tools.os, "geteuid", lambda: 0, raising=False)
    assert tools._needs_sudo() is False
    assert tools._sudo_prefix() == []

    monkeypatch.setattr(tools.os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(tools, "_which", lambda name: None)
    assert tools._needs_sudo() is True
    assert tools._sudo_prefix() is None

    sudo = Path("/usr/bin/sudo")
    monkeypatch.setattr(tools, "_which", lambda name: sudo)
    assert tools._sudo_prefix() == [str(sudo)]

    monkeypatch.setattr(tools, "os", SimpleNamespace(name="posix"))
    assert tools._needs_sudo() is False


def test_installable_keys() -> None:
    assert tools._installable_keys("windows") == {"git", "cmake"}
    assert tools._installable_keys("linux") == {"git", "cmake", "compiler"}


def test_run_install_command(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    console = _console()
    calls: list[list[str]] = []

    def fake_streaming(
        command: list[str],
        *,
        on_line: Any = None,
        **kwargs: Any,
    ) -> CommandStreamResult:
        calls.append(command)
        if on_line is not None:
            on_line("line")
        return CommandStreamResult(0, ())

    monkeypatch.setattr(tools, "run_streaming", fake_streaming)
    assert tools._run_install_command(["tool", "install"], console) is True
    assert calls == [["tool", "install"]]

    monkeypatch.setattr(
        tools,
        "run_streaming",
        lambda *a, **k: CommandStreamResult(1, ("failed",)),
    )
    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.tools"):
        assert tools._run_install_command(["tool"], console) is False
    assert "installation command exited with code 1" in caplog.text

    def fail_start(*args: object, **kwargs: object) -> CommandStreamResult:
        raise CommandError("missing")

    monkeypatch.setattr(tools, "run_streaming", fail_start)
    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.tools"):
        assert tools._run_install_command(["tool"], console) is False
    assert "installation command failed to start" in caplog.text


@pytest.mark.parametrize(
    ("manager", "keys", "expected"),
    [
        ("apt-get", {"git", "cmake", "compiler"}, ["git", "cmake", "build-essential"]),
        ("dnf", {"git", "cmake", "compiler"}, ["git", "cmake", "gcc-c++", "make"]),
        ("zypper", {"compiler"}, ["gcc-c++", "make"]),
        ("pacman", {"compiler"}, ["base-devel"]),
        ("unknown", {"git", "cmake", "compiler"}, ["git", "cmake"]),
    ],
)
def test_linux_packages(manager: str, keys: set[str], expected: list[str]) -> None:
    assert tools._linux_packages(manager, keys) == expected


def test_install_linux_managers_and_failures(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    console = _console()
    commands: list[list[str]] = []

    def fake_run(command: list[str], active_console: Console) -> bool:
        commands.append(command)
        return True

    monkeypatch.setattr(tools, "_run_install_command", fake_run)
    monkeypatch.setattr(tools, "_needs_sudo", lambda: False)
    monkeypatch.setattr(tools, "_sudo_prefix", lambda: [])

    monkeypatch.setattr(tools, "_which", lambda name: None)
    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.tools"):
        tools._install_linux({"git"}, console)
    assert "no supported Linux package manager found" in caplog.text

    apt = Path("/usr/bin/apt-get")
    monkeypatch.setattr(tools, "_which", lambda name: apt if name == "apt-get" else None)
    tools._install_linux({"gpu"}, console)
    assert commands == []

    monkeypatch.setattr(tools, "_sudo_prefix", lambda: None)
    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.tools"):
        tools._install_linux({"git"}, console)
    assert "sudo is required" in caplog.text

    monkeypatch.setattr(tools, "_sudo_prefix", lambda: ["sudo"])
    tools._install_linux({"git", "compiler"}, console)
    assert commands == [
        ["sudo", str(apt), "update"],
        ["sudo", str(apt), "install", "-y", "git", "build-essential"],
    ]

    commands.clear()

    def apt_update_fails(command: list[str], active_console: Console) -> bool:
        commands.append(command)
        return len(commands) > 1

    monkeypatch.setattr(tools, "_run_install_command", apt_update_fails)
    tools._install_linux({"git"}, console)
    assert len(commands) == 1

    monkeypatch.setattr(tools, "_run_install_command", fake_run)
    for manager_name, expected in (
        ("dnf", ["sudo", str(Path("/usr/bin/dnf")), "install", "-y", "git"]),
        (
            "pacman",
            ["sudo", str(Path("/usr/bin/pacman")), "-S", "--noconfirm", "git"],
        ),
        (
            "zypper",
            [
                "sudo",
                str(Path("/usr/bin/zypper")),
                "--non-interactive",
                "install",
                "git",
            ],
        ),
    ):
        commands.clear()
        manager_path = Path(f"/usr/bin/{manager_name}")
        monkeypatch.setattr(
            tools,
            "_which",
            lambda name, _manager=manager_name, _path=manager_path: (
                _path if name == _manager else None
            ),
        )
        tools._install_linux({"git"}, console)
        assert commands == [expected]


def test_windows_winget_ids() -> None:
    assert tools._windows_winget_ids({"git", "cmake", "cuda"}) == [
        "Kitware.CMake",
        "Git.Git",
    ]
    assert tools._windows_winget_ids({"cuda"}) == []


def test_install_windows_package_managers(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    console = _console()
    commands: list[list[str]] = []
    monkeypatch.setattr(
        tools,
        "_run_install_command",
        lambda command, active_console: commands.append(command) or True,
    )

    winget = Path("/winget")
    monkeypatch.setattr(tools, "_which", lambda name: winget if name == "winget" else None)
    tools._install_windows({"git", "cmake", "cuda"}, console)
    assert len(commands) == 2
    assert commands[0][0] == str(winget)
    assert "Kitware.CMake" in commands[0]
    assert "Git.Git" in commands[1]

    commands.clear()
    choco = Path("/choco")
    monkeypatch.setattr(tools, "_which", lambda name: choco if name == "choco" else None)
    tools._install_windows({"git", "cmake"}, console)
    assert commands == [[str(choco), "install", "-y", "git", "cmake"]]

    commands.clear()
    tools._install_windows({"cuda"}, console)
    assert commands == []

    scoop = Path("/scoop")
    monkeypatch.setattr(tools, "_which", lambda name: scoop if name == "scoop" else None)
    tools._install_windows({"git", "cmake", "cuda"}, console)
    assert commands == [
        [str(scoop), "install", "git"],
        [str(scoop), "install", "cmake"],
    ]

    monkeypatch.setattr(tools, "_which", lambda name: None)
    with caplog.at_level("WARNING", logger="glimmer_turbo_xt.tools"):
        tools._install_windows({"git"}, console)
    assert "no supported Windows package manager found" in caplog.text


def test_attempt_tool_install_dispatches_and_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wins: list[tuple[set[str], str, Console]] = []
    nix: list[tuple[set[str], Console]] = []
    monkeypatch.setattr(
        tools,
        "_install_windows",
        lambda keys, console: wins.append((keys, "windows", console)),
    )
    monkeypatch.setattr(
        tools,
        "_install_linux",
        lambda keys, console: nix.append((keys, console)),
    )
    output = io.StringIO()
    console = Console(stdout=output, stderr=io.StringIO())

    attempt_tool_install({"cuda", "gpu"}, platform_key="linux", console=console)
    assert wins == []
    assert nix == []
    assert output.getvalue() == ""

    attempt_tool_install({"git", "cuda"}, platform_key="windows", console=console)
    assert wins == [({"git"}, "windows", console)]

    attempt_tool_install({"cmake", "compiler"}, platform_key="linux", console=console)
    assert nix == [({"cmake", "compiler"}, console)]


@pytest.mark.parametrize(
    ("arch_option", "universal", "gpu", "expected"),
    [
        ("89", True, None, "86;89"),
        ("86;89", False, None, "86;89"),
        (None, False, GpuInfo("GPU", "8.9", 1), "89"),
        (None, False, GpuInfo("GPU", "8.6", 1), "86"),
        (None, False, GpuInfo("GPU", "9.0", 1), "90"),
    ],
)
def test_resolve_arch_valid(
    arch_option: str | None,
    universal: bool,
    gpu: GpuInfo | None,
    expected: str,
) -> None:
    assert resolve_arch(arch_option=arch_option, universal=universal, gpu=gpu) == expected


@pytest.mark.parametrize(
    ("gpu", "match"),
    [
        (None, "could not be detected"),
        (GpuInfo("GPU", "invalid", 1), "invalid GPU compute capability"),
        (GpuInfo("GPU", "7.5", 1), "below the minimum 8.0"),
    ],
)
def test_resolve_arch_errors(gpu: GpuInfo | None, match: str) -> None:
    with pytest.raises(ToolError, match=match):
        resolve_arch(arch_option=None, universal=False, gpu=gpu)


def test_log_gpu_advice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO", logger="glimmer_turbo_xt.tools"):
        tools._log_gpu_advice(_toolchain(gpu=None), "89")
    assert caplog.records == []

    caplog.clear()
    with caplog.at_level("INFO", logger="glimmer_turbo_xt.tools"):
        tools._log_gpu_advice(
            _toolchain(gpu=GpuInfo("RTX 4090", "8.9", 24576)),
            "89",
        )
    assert any("Detected GPU RTX 4090" in record.message for record in caplog.records)
    assert not any(record.levelname == "WARNING" for record in caplog.records)

    caplog.clear()
    with caplog.at_level("INFO", logger="glimmer_turbo_xt.tools"):
        tools._log_gpu_advice(
            _toolchain(gpu=GpuInfo("RTX A6000", "8.0", 1000)),
            "80",
        )
    messages = [record.getMessage() for record in caplog.records]
    assert any("not one of the tested targets" in message for message in messages)
    assert any("probably not fit" in message for message in messages)

    caplog.clear()
    with caplog.at_level("INFO", logger="glimmer_turbo_xt.tools"):
        tools._log_gpu_advice(
            _toolchain(gpu=GpuInfo("RTX 4090", "8.9", 0)),
            "89",
        )
    messages = [record.getMessage() for record in caplog.records]
    assert not any("not one of the tested targets" in message for message in messages)
    assert not any("probably not fit" in message for message in messages)


def test_ensure_source_tools_success_and_disk_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    toolchain = _toolchain()
    monkeypatch.setattr(tools, "detect_tools", lambda **kwargs: toolchain)
    monkeypatch.setattr(tools, "current_platform", lambda: "linux")
    console = _console()

    with caplog.at_level("INFO", logger="glimmer_turbo_xt.tools"):
        tools_result, arch = ensure_source_tools(
            work_dir=tmp_path,
            cuda_home=None,
            arch_option=None,
            universal=False,
            install_missing=None,
            console=console,
        )

    assert tools_result is toolchain
    assert arch == "89"
    assert "detected tools:" in caplog.text
    assert not any(record.levelname == "WARNING" for record in caplog.records)

    low_disk = _toolchain(free_disk_bytes=1024)
    monkeypatch.setattr(tools, "detect_tools", lambda **kwargs: low_disk)
    caplog.clear()
    with caplog.at_level("INFO", logger="glimmer_turbo_xt.tools"):
        ensure_source_tools(
            work_dir=tmp_path,
            cuda_home=None,
            arch_option="89",
            universal=False,
            install_missing=None,
            console=console,
        )
    assert "Low disk space" in caplog.text

    silent_tools = _toolchain(
        git_version=None,
        cmake_version=None,
        ninja_version=None,
        compiler_version=None,
        cuda_version=None,
    )
    monkeypatch.setattr(tools, "detect_tools", lambda **kwargs: silent_tools)
    caplog.clear()
    with caplog.at_level("INFO", logger="glimmer_turbo_xt.tools"):
        ensure_source_tools(
            work_dir=tmp_path,
            cuda_home=None,
            arch_option="89",
            universal=False,
            install_missing=None,
            console=console,
        )
    assert "detected tools: (none)" in caplog.text


def test_ensure_source_tools_missing_errors_and_install(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def call(
        *,
        install_missing: bool | None,
        console: Console,
    ) -> tuple[Toolchain, str]:
        return ensure_source_tools(
            work_dir=tmp_path,
            cuda_home=None,
            arch_option="89",
            universal=False,
            install_missing=install_missing,
            console=console,
        )

    missing_cuda = _toolchain(cuda_home=None, nvcc=None)
    monkeypatch.setattr(tools, "detect_tools", lambda **kwargs: missing_cuda)
    monkeypatch.setattr(tools, "current_platform", lambda: "linux")

    with pytest.raises(ToolError, match="Missing required tools: CUDA Toolkit"):
        call(install_missing=True, console=_console())

    missing_git = _toolchain(git=None, git_version=None)
    monkeypatch.setattr(tools, "detect_tools", lambda **kwargs: missing_git)
    with pytest.raises(ToolError, match="Missing required tools: Git"):
        call(install_missing=False, console=_console())

    with pytest.raises(ToolError, match="session is non-interactive"):
        call(install_missing=None, console=_InteractiveConsole(interactive=False))

    with pytest.raises(ToolError, match="Missing required tools: Git"):
        call(install_missing=None, console=_InteractiveConsole(answer=False))

    attempts: list[tuple[set[str], str, Console]] = []
    monkeypatch.setattr(
        tools,
        "attempt_tool_install",
        lambda missing, *, platform_key, console: attempts.append(
            (set(missing), platform_key, console)
        ),
    )
    with pytest.raises(ToolError, match="still missing after the automatic installation"):
        call(install_missing=True, console=_console())
    assert attempts[-1][0] == {"git"}

    toolchains = iter([missing_git, _toolchain()])
    monkeypatch.setattr(tools, "detect_tools", lambda **kwargs: next(toolchains))
    tools_result, arch = call(install_missing=True, console=_console())
    assert tools_result.git is not None
    assert arch == "89"

    toolchains = iter([missing_git, _toolchain()])
    interactive = _InteractiveConsole(answer=True)
    monkeypatch.setattr(tools, "detect_tools", lambda **kwargs: next(toolchains))
    call(install_missing=None, console=interactive)
    assert len(interactive.questions) == 1
    assert "Attempt automatic installation?" in interactive.questions[0]
