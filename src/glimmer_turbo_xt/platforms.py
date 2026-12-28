"""Platform and architecture detection helpers."""

from __future__ import annotations

import platform
import sys

__all__ = [
    "binary_name",
    "current_arch",
    "current_platform",
    "executable_suffix",
    "normalize_arch",
    "normalize_platform",
    "parse_cuda_architectures",
]

_PLATFORM_ALIASES = {
    "win": "windows",
    "win32": "windows",
    "windows": "windows",
    "linux": "linux",
    "linux2": "linux",
    "darwin": "darwin",
    "mac": "darwin",
    "macos": "darwin",
    "osx": "darwin",
}

_ARCH_ALIASES = {
    "amd64": "x86_64",
    "x64": "x86_64",
    "x86_64": "x86_64",
    "aarch64": "arm64",
    "arm64": "arm64",
}


def current_platform() -> str:
    """Return the normalized current operating system key.

    Returns:
        ``windows``, ``linux``, ``darwin``, or another platform name.
    """
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    if sys.platform.startswith("linux"):
        return "linux"
    return sys.platform


def normalize_platform(value: str) -> str | None:
    """Normalize a platform name.

    Args:
        value: Platform string from a manifest or caller.

    Returns:
        Canonical platform key, or ``None`` when unrecognized.
    """
    return _PLATFORM_ALIASES.get(value.strip().lower())


def normalize_arch(value: str) -> str | None:
    """Normalize a machine architecture name.

    Args:
        value: Architecture string from a manifest or caller.

    Returns:
        Canonical architecture key, or ``None`` when empty.
    """
    key = value.strip().lower()
    if not key:
        return None
    return _ARCH_ALIASES.get(key, key)


def current_arch() -> str:
    """Return the normalized current machine architecture.

    Returns:
        Normalized machine architecture such as ``x86_64`` or ``arm64``.
    """
    machine = platform.machine()
    normalized = normalize_arch(machine)
    return normalized if normalized is not None else machine.lower()


def executable_suffix() -> str:
    """Return the platform executable suffix.

    Returns:
        ``.exe`` on Windows, otherwise an empty string.
    """
    return ".exe" if current_platform() == "windows" else ""


def binary_name() -> str:
    """Return the llama-server binary filename for this platform.

    Returns:
        ``llama-server`` with the platform executable suffix.
    """
    return f"llama-server{executable_suffix()}"


def parse_cuda_architectures(value: str) -> str:
    """Normalize a CUDA architecture list for CMake.

    Accepts comma- or semicolon-separated digits such as ``89``, ``86,89``, or
    ``86;89`` and returns a semicolon-separated CMake value.

    Args:
        value: Raw architecture option.

    Returns:
        Semicolon-separated CUDA architecture list.

    Raises:
        ValueError: If the value is empty or contains a non-numeric entry.
    """
    tokens = [token.strip() for token in value.replace(",", ";").split(";") if token.strip()]
    if not tokens:
        raise ValueError("CUDA architecture list must not be empty")
    for token in tokens:
        if not token.isdigit():
            raise ValueError(
                f"invalid CUDA architecture {token!r}; expected numeric values like 86 or 89"
            )
    # Preserve input order while removing duplicates.
    return ";".join(dict.fromkeys(tokens))
