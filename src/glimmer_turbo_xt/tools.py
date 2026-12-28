"""Build toolchain and GPU detection for source builds."""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from glimmer_turbo_xt.commands import CommandError, run_capture, run_streaming
from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.exceptions import ToolError
from glimmer_turbo_xt.platforms import current_platform

__all__ = [
    "GpuInfo",
    "Toolchain",
    "VisualStudioInfo",
    "detect_tools",
    "ensure_source_tools",
    "format_missing_instructions",
    "resolve_arch",
    "tool_versions",
]

logger = logging.getLogger(__name__)

_MIN_FREE_DISK_BYTES = 25 * 1024 * 1024 * 1024
_MIN_MODEL_MEMORY_MB = 23000
_MIN_COMPUTE_CAPABILITY = 8.0
_TESTED_COMPUTE_CAPABILITIES = {"8.6", "8.9"}

_TOOL_LABELS = {
    "git": "Git",
    "cmake": "CMake",
    "compiler": "C/C++ compiler",
    "cuda": "CUDA Toolkit (nvcc)",
    "gpu": "NVIDIA driver / nvidia-smi",
}


@dataclass(slots=True)
class GpuInfo:
    """Detected NVIDIA GPU details."""

    name: str
    compute_cap: str
    memory_mb: int

    @property
    def arch(self) -> str:
        """Return the CMake CUDA architecture number.

        Returns:
            Compute capability with the decimal point removed, e.g. ``89``.
        """
        return self.compute_cap.replace(".", "")


@dataclass(slots=True)
class VisualStudioInfo:
    """Detected Visual Studio installation."""

    installation_path: str
    version: str | None


@dataclass(slots=True)
class Toolchain:
    """Detected tools and machine capabilities for a source build."""

    git: Path | None
    git_version: str | None
    cmake: Path | None
    cmake_version: str | None
    ninja: Path | None
    ninja_version: str | None
    make: Path | None
    make_version: str | None
    compiler: Path | None
    compiler_version: str | None
    compiler_kind: str | None
    visual_studio: VisualStudioInfo | None
    cuda_home: Path | None
    nvcc: Path | None
    cuda_version: str | None
    nvidia_smi: Path | None
    gpu: GpuInfo | None
    python_version: str
    uv: Path | None
    uv_version: str | None
    free_disk_bytes: int | None

    def compiler_available(self) -> bool:
        """Return whether a usable C/C++ compiler or Visual Studio exists.

        Returns:
            True when the compiler requirement is satisfied.
        """
        if self.compiler is not None:
            return True
        return current_platform() == "windows" and self.visual_studio is not None

    def missing_keys(self, *, arch_known: bool) -> set[str]:
        """Return missing requirement keys.

        Args:
            arch_known: True when the user supplied an architecture option.

        Returns:
            Set containing any of ``git``, ``cmake``, ``compiler``, ``cuda``,
            and ``gpu``.
        """
        missing: set[str] = set()
        if self.git is None:
            missing.add("git")
        if self.cmake is None:
            missing.add("cmake")
        if not self.compiler_available():
            missing.add("compiler")
        if self.cuda_home is None or self.nvcc is None:
            missing.add("cuda")
        if not arch_known and (self.nvidia_smi is None or self.gpu is None):
            missing.add("gpu")
        return missing


def _which(name: str) -> Path | None:
    found = shutil.which(name)
    return Path(found) if found is not None else None


def _first_line(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _run_version(path: Path, args: tuple[str, ...]) -> str | None:
    try:
        result = run_capture([str(path), *args], timeout=15.0)
    except CommandError:
        return None
    combined = "\n".join(part for part in (result.stdout, result.stderr) if part)
    return _first_line(combined)


def _detect_gpu() -> tuple[Path | None, GpuInfo | None]:
    nvidia_smi = _which("nvidia-smi")
    if nvidia_smi is None:
        return None, None
    try:
        result = run_capture(
            [
                str(nvidia_smi),
                "--query-gpu=compute_cap,memory.total,name",
                "--format=csv,noheader,nounits",
            ],
            timeout=15.0,
        )
    except CommandError as exc:
        logger.debug("nvidia-smi probe failed: %s", exc)
        return nvidia_smi, None
    if result.returncode != 0:
        logger.debug("nvidia-smi exited with code %s", result.returncode)
        return nvidia_smi, None
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",", 2)]
        if len(parts) != 3:
            continue
        compute_cap, memory_text, name = parts
        if not re.fullmatch(r"\d+(?:\.\d+)?", compute_cap):
            continue
        match = re.search(r"\d+", memory_text)
        memory_mb = int(match.group()) if match is not None else 0
        return nvidia_smi, GpuInfo(
            name=name or "NVIDIA GPU",
            compute_cap=compute_cap,
            memory_mb=memory_mb,
        )
    return nvidia_smi, None


def _nvcc_name() -> str:
    return "nvcc.exe" if current_platform() == "windows" else "nvcc"


def _nvcc_version(nvcc: Path) -> str | None:
    output = _run_version(nvcc, ("--version",))
    if output is None:
        return None
    match = re.search(r"release\s+(\d+(?:\.\d+)*)", output)
    return str(match.group(1)) if match is not None else output


def _cuda_candidates() -> list[Path]:
    candidates: list[Path] = []
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        value = os.environ.get(variable)
        if value is not None and value != "":
            candidates.append(Path(value).expanduser())
    nvcc_in_path = _which(_nvcc_name())
    if nvcc_in_path is not None:
        candidates.append(nvcc_in_path.parent.parent)
    if current_platform() == "windows":
        program_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
        toolkit_root = Path(program_files) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if toolkit_root.is_dir():
            candidates.extend(sorted(toolkit_root.glob("v*"), reverse=True))
    else:
        candidates.append(Path("/usr/local/cuda"))
        usr_local = Path("/usr/local")
        if usr_local.is_dir():
            candidates.extend(sorted(usr_local.glob("cuda-*"), reverse=True))
        candidates.append(Path("/opt/cuda"))
    return candidates


def _detect_cuda(explicit: Path | None) -> tuple[Path | None, Path | None, str | None]:
    nvcc_name = _nvcc_name()
    if explicit is not None:
        resolved = explicit.expanduser().resolve()
        if not resolved.is_dir():
            raise ToolError(f"CUDA home directory does not exist: {resolved}")
        nvcc_path = resolved / "bin" / nvcc_name
        if not nvcc_path.is_file():
            return resolved, None, None
        return resolved, nvcc_path, _nvcc_version(nvcc_path)

    seen: set[Path] = set()
    fallback_home: Path | None = None
    selected_home: Path | None = None
    selected_nvcc: Path | None = None
    for candidate in _cuda_candidates():
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_dir():
            continue
        nvcc_path = resolved / "bin" / nvcc_name
        if nvcc_path.is_file():
            selected_home = resolved
            selected_nvcc = nvcc_path
            break
        if fallback_home is None:
            fallback_home = resolved
    home = selected_home if selected_home is not None else fallback_home
    nvcc = selected_nvcc
    version = _nvcc_version(nvcc) if nvcc is not None else None
    return home, nvcc, version


def _detect_visual_studio() -> VisualStudioInfo | None:
    if current_platform() != "windows":
        return None
    program_files_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    vswhere = Path(program_files_x86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    common_args = [
        str(vswhere),
        "-latest",
        "-products",
        "*",
        "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
    ]
    try:
        path_result = run_capture([*common_args, "-property", "installationPath"], timeout=15.0)
    except CommandError:
        return None
    installation_path = _first_line(path_result.stdout)
    if path_result.returncode != 0 or installation_path is None:
        return None
    if not Path(installation_path).is_dir():
        return None
    version: str | None = None
    try:
        version_result = run_capture(
            [*common_args, "-property", "installationVersion"],
            timeout=15.0,
        )
    except CommandError:
        version_result = None
    if version_result is not None and version_result.returncode == 0:
        version = _first_line(version_result.stdout)
    return VisualStudioInfo(installation_path=installation_path, version=version)


def _detect_compiler() -> tuple[Path | None, str | None, str | None, VisualStudioInfo | None]:
    if current_platform() == "windows":
        visual_studio = _detect_visual_studio()
        cl_path = _which("cl")
        if cl_path is not None:
            version = _run_version(cl_path, ())
            if version is None and visual_studio is not None:
                version = visual_studio.version
            return cl_path, version, "cl", visual_studio
        if visual_studio is not None:
            return None, visual_studio.version, "msvc", visual_studio
        return None, None, None, None

    for name in ("c++", "g++", "clang++"):
        compiler = _which(name)
        if compiler is None:
            continue
        version = _run_version(compiler, ("--version",))
        kind = (
            "clang"
            if "clang" in name or (version is not None and "clang" in version.lower())
            else "gcc"
        )
        return compiler, version, kind, None
    return None, None, None, None


def _free_disk_bytes(path: Path) -> int | None:
    probe = path.expanduser().resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def detect_tools(*, work_dir: Path, cuda_home: Path | None = None) -> Toolchain:
    """Detect build tools, CUDA, and GPU capabilities.

    Args:
        work_dir: Managed work directory used for the disk-space probe.
        cuda_home: Optional CUDA toolkit root override.

    Returns:
        Detected toolchain details.
    """
    git = _which("git")
    cmake = _which("cmake")
    ninja = _which("ninja")
    make = _which("make")
    compiler, compiler_version, compiler_kind, visual_studio = _detect_compiler()
    detected_cuda_home, nvcc, cuda_version = _detect_cuda(cuda_home)
    nvidia_smi, gpu = _detect_gpu()
    uv = _which("uv")
    return Toolchain(
        git=git,
        git_version=_run_version(git, ("--version",)) if git is not None else None,
        cmake=cmake,
        cmake_version=_run_version(cmake, ("--version",)) if cmake is not None else None,
        ninja=ninja,
        ninja_version=_run_version(ninja, ("--version",)) if ninja is not None else None,
        make=make,
        make_version=_run_version(make, ("--version",)) if make is not None else None,
        compiler=compiler,
        compiler_version=compiler_version,
        compiler_kind=compiler_kind,
        visual_studio=visual_studio,
        cuda_home=detected_cuda_home,
        nvcc=nvcc,
        cuda_version=cuda_version,
        nvidia_smi=nvidia_smi,
        gpu=gpu,
        python_version=platform.python_version(),
        uv=uv,
        uv_version=_run_version(uv, ("--version",)) if uv is not None else None,
        free_disk_bytes=_free_disk_bytes(work_dir),
    )


def tool_versions(tools: Toolchain) -> dict[str, str | None]:
    """Return a JSON-compatible summary of tool versions.

    Args:
        tools: Detected toolchain.

    Returns:
        Mapping of tool names to version strings or ``None``.
    """
    return {
        "git": tools.git_version,
        "cmake": tools.cmake_version,
        "ninja": tools.ninja_version,
        "make": tools.make_version,
        "compiler": tools.compiler_version,
        "compiler_kind": tools.compiler_kind,
        "visual_studio": (tools.visual_studio.version if tools.visual_studio is not None else None),
        "cuda": tools.cuda_version,
        "python": tools.python_version,
        "uv": tools.uv_version,
    }


def _labels(keys: set[str]) -> str:
    return ", ".join(_TOOL_LABELS[key] for key in sorted(keys))


def format_missing_instructions(missing: set[str], *, platform_key: str) -> str:
    """Build platform-specific manual installation instructions.

    Args:
        missing: Missing requirement keys.
        platform_key: Normalized platform name.

    Returns:
        Human-readable manual instructions.
    """
    lines = [f"Missing required tools: {_labels(missing)}."]
    if platform_key == "windows":
        lines.append("Install the missing tools manually and re-run:")
        if "git" in missing:
            lines.append("  Git:      winget install --id Git.Git -e")
        if "cmake" in missing:
            lines.append("  CMake:    winget install --id Kitware.CMake -e")
        if "compiler" in missing:
            lines.append(
                "  Compiler: install Visual Studio 2022 Build Tools with the "
                "'Desktop development with C++' workload: "
                "https://aka.ms/vs/17/release/vs_BuildTools.exe"
            )
        if "cuda" in missing:
            lines.append(
                "  CUDA:     install the NVIDIA CUDA Toolkit from "
                "https://developer.nvidia.com/cuda-downloads or pass --cuda-home PATH"
            )
        if "gpu" in missing:
            lines.append(
                "  GPU:      install/update the NVIDIA driver so nvidia-smi is available, "
                "or pass --arch 89 / --universal"
            )
        return "\n".join(lines)

    lines.append("Install the missing tools manually and re-run:")
    if "git" in missing:
        lines.append(
            "  Git:      Debian/Ubuntu: sudo apt-get install -y git | "
            "Fedora: sudo dnf install -y git | Arch: sudo pacman -S git"
        )
    if "cmake" in missing:
        lines.append(
            "  CMake:    Debian/Ubuntu: sudo apt-get install -y cmake | "
            "Fedora: sudo dnf install -y cmake | Arch: sudo pacman -S cmake"
        )
    if "compiler" in missing:
        lines.append(
            "  Compiler: Debian/Ubuntu: sudo apt-get install -y build-essential | "
            "Fedora: sudo dnf install -y gcc-c++ make | Arch: sudo pacman -S base-devel"
        )
    if "cuda" in missing:
        lines.append(
            "  CUDA:     install the NVIDIA CUDA Toolkit from "
            "https://developer.nvidia.com/cuda-downloads or pass --cuda-home PATH"
        )
    if "gpu" in missing:
        lines.append(
            "  GPU:      install the NVIDIA driver so nvidia-smi is available, "
            "or pass --arch 89 / --universal"
        )
    return "\n".join(lines)


def _needs_sudo() -> bool:
    if os.name != "posix":
        return False
    geteuid = getattr(os, "geteuid", None)
    return bool(callable(geteuid) and geteuid() != 0)


def _sudo_prefix() -> list[str] | None:
    if not _needs_sudo():
        return []
    sudo = _which("sudo")
    if sudo is None:
        return None
    return [str(sudo)]


def _installable_keys(platform_key: str) -> set[str]:
    if platform_key == "windows":
        return {"git", "cmake"}
    return {"git", "cmake", "compiler"}


def _run_install_command(command: list[str], console: Console) -> bool:
    logger.info("running: %s", " ".join(command))
    try:
        result = run_streaming(command, on_line=lambda line: console.echo(line))
    except CommandError as exc:
        logger.warning("installation command failed to start: %s", exc)
        return False
    if result.returncode != 0:
        logger.warning(
            "installation command exited with code %s: %s",
            result.returncode,
            " ".join(command),
        )
        return False
    return True


def _linux_packages(manager: str, keys: set[str]) -> list[str]:
    packages: list[str] = []
    if "git" in keys:
        packages.append("git")
    if "cmake" in keys:
        packages.append("cmake")
    if "compiler" in keys:
        if manager == "apt-get":
            packages.append("build-essential")
        elif manager in {"dnf", "zypper"}:
            packages.extend(["gcc-c++", "make"])
        elif manager == "pacman":
            packages.append("base-devel")
    return packages


def _install_linux(keys: set[str], console: Console) -> None:
    managers = ("apt-get", "dnf", "pacman", "zypper")
    selected: tuple[str, Path] | None = None
    for name in managers:
        path = _which(name)
        if path is not None:
            selected = (name, path)
            break
    if selected is None:
        logger.warning("no supported Linux package manager found for automatic installation")
        return
    manager, manager_path = selected
    packages = _linux_packages(manager, keys)
    if not packages:
        return
    sudo_prefix = _sudo_prefix()
    if sudo_prefix is None:
        logger.warning("sudo is required for automatic installation but was not found")
        return
    if manager == "apt-get":
        update_command = [*sudo_prefix, str(manager_path), "update"]
        if not _run_install_command(update_command, console):
            return
        install_command = [*sudo_prefix, str(manager_path), "install", "-y", *packages]
    elif manager == "dnf":
        install_command = [*sudo_prefix, str(manager_path), "install", "-y", *packages]
    elif manager == "pacman":
        install_command = [
            *sudo_prefix,
            str(manager_path),
            "-S",
            "--noconfirm",
            *packages,
        ]
    else:
        install_command = [
            *sudo_prefix,
            str(manager_path),
            "--non-interactive",
            "install",
            *packages,
        ]
    _run_install_command(install_command, console)


def _windows_winget_ids(keys: set[str]) -> list[str]:
    mapping = {"git": "Git.Git", "cmake": "Kitware.CMake"}
    return [mapping[key] for key in sorted(keys) if key in mapping]


def _install_windows(keys: set[str], console: Console) -> None:
    winget = _which("winget")
    if winget is not None:
        for package_id in _windows_winget_ids(keys):
            command = [
                str(winget),
                "install",
                "--id",
                package_id,
                "-e",
                "--accept-package-agreements",
                "--accept-source-agreements",
            ]
            _run_install_command(command, console)
        return
    choco = _which("choco")
    if choco is not None:
        packages = [key for key in ("git", "cmake") if key in keys]
        if packages:
            _run_install_command([str(choco), "install", "-y", *packages], console)
        return
    scoop = _which("scoop")
    if scoop is not None:
        for package in [key for key in ("git", "cmake") if key in keys]:
            _run_install_command([str(scoop), "install", package], console)
        return
    logger.warning("no supported Windows package manager found for automatic installation")


def attempt_tool_install(
    missing: set[str],
    *,
    platform_key: str,
    console: Console,
) -> None:
    """Best-effort automatic installation of missing tools.

    Args:
        missing: Missing requirement keys.
        platform_key: Normalized platform name.
        console: Console used to stream installer output.
    """
    installable = missing & _installable_keys(platform_key)
    if not installable:
        return
    console.echo(f"Installing missing tools: {_labels(installable)}")
    if platform_key == "windows":
        _install_windows(installable, console)
    else:
        _install_linux(installable, console)


def resolve_arch(*, arch_option: str | None, universal: bool, gpu: GpuInfo | None) -> str:
    """Resolve the CUDA architecture list for the build.

    Args:
        arch_option: Normalized ``--arch`` value, if supplied.
        universal: Whether ``--universal`` was requested.
        gpu: Detected GPU information, if available.

    Returns:
        Semicolon-separated CUDA architectures.

    Raises:
        ToolError: If no architecture was supplied and the GPU cannot be probed.
    """
    if universal:
        return "86;89"
    if arch_option is not None:
        return arch_option
    if gpu is None:
        raise ToolError(
            "NVIDIA GPU compute capability could not be detected (nvidia-smi unavailable); "
            "pass --arch 89, --arch 86;89, or --universal"
        )
    try:
        capability = float(gpu.compute_cap)
    except ValueError as exc:
        raise ToolError(f"invalid GPU compute capability reported: {gpu.compute_cap!r}") from exc
    if capability < _MIN_COMPUTE_CAPABILITY:
        raise ToolError(
            f"GPU compute capability {gpu.compute_cap} is below the minimum 8.0 required "
            "by the glimmer-turbo CUDA kernels"
        )
    return gpu.arch


def _log_gpu_advice(tools: Toolchain, arch: str) -> None:
    gpu = tools.gpu
    if gpu is None:
        return
    logger.info(
        "Detected GPU %s (compute capability %s, %d MiB); building CUDA architectures %s",
        gpu.name,
        gpu.compute_cap,
        gpu.memory_mb,
        arch,
    )
    if gpu.compute_cap not in _TESTED_COMPUTE_CAPABILITIES:
        logger.warning(
            "GPU compute capability %s is not one of the tested targets (sm_86, sm_89); "
            "building with %s",
            gpu.compute_cap,
            arch,
        )
    if gpu.memory_mb and gpu.memory_mb < _MIN_MODEL_MEMORY_MB:
        logger.warning(
            "GPU reports %d MiB of memory; the model needs about 19-20 GB and will "
            "probably not fit",
            gpu.memory_mb,
        )


def ensure_source_tools(
    *,
    work_dir: Path,
    cuda_home: Path | None,
    arch_option: str | None,
    universal: bool,
    install_missing: bool | None,
    console: Console,
) -> tuple[Toolchain, str]:
    """Detect, optionally install, and validate source-build tools.

    Args:
        work_dir: Managed work directory for the disk-space probe.
        cuda_home: Optional CUDA toolkit root override.
        arch_option: Normalized ``--arch`` value, if supplied.
        universal: Whether ``--universal`` was requested.
        install_missing: Tri-state install permission; ``None`` asks interactively.
        console: Console used for prompts and installer output.

    Returns:
        Detected toolchain and resolved CUDA architecture list.

    Raises:
        ToolError: If required tools remain missing or the GPU is unusable.
    """
    platform_key = current_platform()
    arch_known = arch_option is not None or universal
    tools = detect_tools(work_dir=work_dir, cuda_home=cuda_home)
    missing = tools.missing_keys(arch_known=arch_known)

    if missing:
        instructions = format_missing_instructions(missing, platform_key=platform_key)
        installable = missing & _installable_keys(platform_key)
        if not installable:
            raise ToolError(instructions)
        if install_missing is False:
            raise ToolError(instructions)
        if install_missing is None:
            if console.is_interactive():
                question = (
                    f"Missing required build tools ({_labels(installable)}). "
                    "Attempt automatic installation?"
                )
                if not console.confirm(question, default=False):
                    raise ToolError(instructions)
            else:
                raise ToolError(
                    "Missing required build tools and the session is non-interactive; "
                    "re-run with --install-missing or install them manually.\n" + instructions
                )

        attempt_tool_install(installable, platform_key=platform_key, console=console)
        tools = detect_tools(work_dir=work_dir, cuda_home=cuda_home)
        missing = tools.missing_keys(arch_known=arch_known)
        if missing:
            instructions = format_missing_instructions(missing, platform_key=platform_key)
            raise ToolError(
                "Required build tools are still missing after the automatic "
                f"installation attempt: {_labels(missing)}.\n{instructions}"
            )

    maybe_tools = ", ".join(
        f"{name}={value}"
        for name, value in (
            ("git", tools.git_version),
            ("cmake", tools.cmake_version),
            ("ninja", tools.ninja_version),
            ("compiler", tools.compiler_version),
            ("cuda", tools.cuda_version),
        )
        if value is not None and value != ""
    )
    logger.info("detected tools: %s", maybe_tools or "(none)")

    arch = resolve_arch(arch_option=arch_option, universal=universal, gpu=tools.gpu)
    _log_gpu_advice(tools, arch)
    if tools.free_disk_bytes is not None and tools.free_disk_bytes < _MIN_FREE_DISK_BYTES:
        free_gib = tools.free_disk_bytes / (1024 * 1024 * 1024)
        logger.warning(
            "Low disk space: %.1f GiB free near %s; a source build plus model downloads "
            "need about 25 GiB",
            free_gib,
            work_dir,
        )
    return tools, arch
