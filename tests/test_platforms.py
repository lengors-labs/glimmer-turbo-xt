"""Tests for platform and architecture helpers."""

from __future__ import annotations

import pytest

from glimmer_turbo_xt import platforms


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("win", "windows"),
        ("WIN32", "windows"),
        (" Windows ", "windows"),
        ("linux", "linux"),
        ("linux2", "linux"),
        ("darwin", "darwin"),
        ("mac", "darwin"),
        ("MacOS", "darwin"),
        ("osx", "darwin"),
        ("solaris", None),
        ("", None),
    ],
)
def test_normalize_platform(raw: str, expected: str | None) -> None:
    assert platforms.normalize_platform(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("amd64", "x86_64"),
        ("X64", "x86_64"),
        ("x86_64", "x86_64"),
        ("aarch64", "arm64"),
        ("ARM64", "arm64"),
        ("riscv64", "riscv64"),
        ("", None),
        ("   ", None),
    ],
)
def test_normalize_arch(raw: str, expected: str | None) -> None:
    assert platforms.normalize_arch(raw) == expected


@pytest.mark.parametrize(
    ("raw_platform", "expected"),
    [
        ("win32", "windows"),
        ("cygwin", "cygwin"),
        ("darwin", "darwin"),
        ("linux", "linux"),
        ("linux2", "linux"),
        ("freebsd14", "freebsd14"),
    ],
)
def test_current_platform(
    monkeypatch: pytest.MonkeyPatch,
    raw_platform: str,
    expected: str,
) -> None:
    monkeypatch.setattr(platforms.sys, "platform", raw_platform)
    assert platforms.current_platform() == expected


def test_current_arch_normalizes_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platforms.platform, "machine", lambda: "AMD64")
    assert platforms.current_arch() == "x86_64"

    monkeypatch.setattr(platforms.platform, "machine", lambda: "LoongArch64")
    assert platforms.current_arch() == "loongarch64"

    monkeypatch.setattr(platforms.platform, "machine", lambda: "  ")
    assert platforms.current_arch() == "  "


def test_executable_suffix_and_binary_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platforms.sys, "platform", "win32")
    assert platforms.executable_suffix() == ".exe"
    assert platforms.binary_name() == "llama-server.exe"

    monkeypatch.setattr(platforms.sys, "platform", "linux")
    assert platforms.executable_suffix() == ""
    assert platforms.binary_name() == "llama-server"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("89", "89"),
        ("86,89", "86;89"),
        ("86;89", "86;89"),
        (" 86 , 89 ; 86 ", "86;89"),
        ("80,86,89", "80;86;89"),
    ],
)
def test_parse_cuda_architectures_valid(raw: str, expected: str) -> None:
    assert platforms.parse_cuda_architectures(raw) == expected


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("", "must not be empty"),
        (" , ; ", "must not be empty"),
        ("86,abc", "invalid CUDA architecture"),
        ("86;-8", "invalid CUDA architecture"),
    ],
)
def test_parse_cuda_architectures_invalid(raw: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        platforms.parse_cuda_architectures(raw)
