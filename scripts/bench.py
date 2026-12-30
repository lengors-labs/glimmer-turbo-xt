#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
"""Benchmark generation and prompt-reading speed on a running llama-server.

The helper talks to an already running ``llama-server`` over its
OpenAI-compatible HTTP API. It does not start, stop or configure the server.
Timings come from the server's own ``timings`` counters.

Record a result label::

    uv run scripts/bench.py stock --variant stock --cuda-version 13.5
    uv run scripts/bench.py patched --variant patched --cuda-version 13.5
    uv run scripts/bench.py --compare stock patched

Timings include the server's raw counters (including ``cache_n``) and derived decode
speed, prefill speed and draft acceptance. The default ``contexts`` suite runs a short
prompt and three long-context prompts sized for 32k, 128k and 262k context windows.
``--suite fixed`` runs eight static fixed prompts plus a long-context prompt when a
local llama.cpp checkout is available. GPU and VRAM metadata is read from the first GPU
reported by ``nvidia-smi`` (use ``--no-nvidia-smi`` or ``--gpu-label`` on multi-GPU
hosts). Results are written to ``bench/results/<label>.json`` by default (untracked and
gitignored).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import http.client
import ipaddress
import json
import logging
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

logger = logging.getLogger("bench")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "bench" / "results"
DEFAULT_PORT = 8080
DEFAULT_SEEDS = 3
DEFAULT_MAX_TOKENS = 700
DEFAULT_CONTEXTS = (32768, 131072, 262144)
CONTEXT_LABELS = {32768: "32k", 131072: "128k", 262144: "262k"}
DEFAULT_CHARS_PER_TOKEN = 3.5
MIN_CHARS_PER_TOKEN = 0.5
MAX_CHARS_PER_TOKEN = 32.0
MAX_CONTEXT_TOKENS = 1_048_576
MAX_FILLER_CHARS = 8_000_000
CHAT_TEMPLATE_RESERVE_TOKENS = 512
MIN_CONTEXT_PROMPT_TOKENS = 64
CALIBRATION_SAMPLE_CHARS = 8000
MAX_ERROR_BODY_BYTES = 64 * 1024
MAX_ERROR_DETAIL_CHARS = 500
REQUEST_TIMEOUT = 600.0
SCHEMA_VERSION = 1
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
WARMUP_PROMPT = "Say hello."
WARMUP_SEED = 0
WARMUP_MAX_TOKENS = 30
LABEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Prompt text for the code-focused fixed prompts, kept identical to the
# upstream glimmer-turbo benchmark helper.
CODE = """def parse_duration(s):
    total = 0
    num = ""
    for ch in s:
        if ch.isdigit():
            num += ch
        elif ch == "h":
            total += int(num) * 3600; num = ""
        elif ch == "m":
            total += int(num) * 60; num = ""
        elif ch == "s":
            total += int(num); num = ""
    return total

def format_duration(sec):
    h = sec // 3600
    m = sec % 3600 // 60
    s = sec % 60
    return f"{h}h{m}m{s}s"

class Timer:
    def __init__(self, spec):
        self.left = parse_duration(spec)
    def tick(self):
        self.left -= 1
        return self.left > 0
    def __str__(self):
        return format_duration(self.left)
"""

SHORT_CONTEXT_PROMPT = (
    "Write a Python class for an LRU cache with a time-to-live per entry, thread safe, "
    "with type hints and a few unit tests."
)

FIXED_STATIC_PROMPTS: dict[str, str] = {
    "write code": SHORT_CONTEXT_PROMPT,
    "edit code": (
        "Rewrite this file so that invalid input raises ValueError and days ('d') are "
        "supported. Return the complete file.\n\n```python\n" + CODE + "```"
    ),
    "explain code": (
        "Explain step by step what can go wrong in this code and how you would test it."
        "\n\n```python\n" + CODE + "```"
    ),
    "math": (
        "A tank has two inlets that fill it in 6 and 9 hours and a drain that empties it in "
        "12 hours. All open at once, but the drain is closed after 2 hours. When is the tank "
        "full? Show the reasoning."
    ),
    "json": (
        "Return only JSON: a list of 12 fictional employees with id, name, role, hire_date, "
        "skills (3 each) and address (street, city, zip)."
    ),
    "shell": (
        "Write a bash script that backs up a folder with rsync, keeps 7 daily and 4 weekly "
        "snapshots using hard links, logs errors, and refuses to run twice at the same time."
    ),
    "prose": (
        "Write a short story about a lighthouse keeper who finds a message that was written "
        "in their own handwriting."
    ),
    "advice": (
        "What should I consider when choosing between PostgreSQL and SQLite for a small web "
        "app that may grow? Give a recommendation."
    ),
}

_FILLER_PARAGRAPHS = (
    (
        "A cache is useful when repeated work costs more than remembering its result. "
        "The simplest cache maps a key to a value and forgets entries when memory runs "
        "out. Real systems usually add a bound, an eviction policy and a way to expire "
        "stale entries. Each addition changes the cost of reads, writes and cleanup."
    ),
    (
        "A ring buffer stores a fixed number of items in contiguous memory. Producers "
        "write at the head while consumers read from the tail, and a count or a pair of "
        "monotonic indexes distinguishes full from empty. When one thread publishes "
        "data and another consumes it, acquire and release ordering prevents the reader "
        "from observing partially written records."
    ),
    (
        "Scheduling work in small batches often hides latency. A scheduler can group "
        "requests that arrive within a short window, run common preparation once and "
        "then fan the prepared state out to every request in the batch. The trade-off is "
        "that the first request waits for the window to close, while later requests get "
        "cheaper service."
    ),
    (
        "Measurements deserve careful interpretation. A single average hides variance, "
        "and variance grows when background programs compete for memory bandwidth. "
        "Recording the raw counters, the sample count and the hardware state makes it "
        "possible to compare runs later and to notice when an apparent improvement is "
        "only noise."
    ),
    (
        "A protocol should make invalid states difficult to express. Small message types "
        "with explicit versions, bounded lengths and checksums let a receiver reject bad "
        "input early. When a message changes, the version field lets both peers agree on "
        "the layout before either side allocates large buffers or trusts a length."
    ),
    (
        "Documentation is part of an interface. A short example that runs as written "
        "teaches more than a long description of internal details. When behavior changes, "
        "update the example in the same change that updates the code so readers never "
        "copy an obsolete command or flag."
    ),
)

_FILLER_SNIPPETS = (
    """def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged
""",
    """class Budget:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.spent = 0

    def charge(self, amount: int) -> bool:
        if amount < 0 or self.spent + amount > self.limit:
            return False
        self.spent += amount
        return True

    @property
    def remaining(self) -> int:
        return self.limit - self.spent
""",
)

_CONTEXT_PREFIX = "The following reference document is provided as background material.\n\n"
CONTEXT_INSTRUCTION = (
    "\n\n---\n\n"
    "The reference document above is provided as context. Write a detailed technical "
    "overview of its themes and structure, with clear headings and concrete examples. "
    "Aim for at least 600 words.\n"
)


class BenchError(RuntimeError):
    """Raised when a benchmark run cannot continue."""


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Captured result of a subprocess invocation."""

    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True, slots=True)
class GpuSnapshot:
    """GPU fields parsed from one ``nvidia-smi`` query."""

    name: str | None
    vram_total_mib: int | None
    vram_used_mib: int | None
    driver_version: str | None
    compute_capability: str | None


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    """Hardware and toolchain metadata recorded with a benchmark run."""

    gpu_name: str | None
    vram_total_mib: int | None
    vram_used_mib: int | None
    driver_version: str | None
    compute_capability: str | None
    cuda_version: str | None
    toolchain: str | None
    platform: str
    machine: str
    nvidia_smi: bool

    def to_dict(self) -> dict[str, Any]:
        """Return the metadata as a JSON-serializable mapping.

        Returns:
            Mapping with hardware, VRAM and toolchain fields.
        """
        return {
            "gpu_name": self.gpu_name,
            "vram_total_mib": self.vram_total_mib,
            "vram_used_mib": self.vram_used_mib,
            "driver_version": self.driver_version,
            "compute_capability": self.compute_capability,
            "cuda_version": self.cuda_version,
            "toolchain": self.toolchain,
            "platform": self.platform,
            "machine": self.machine,
            "nvidia_smi": self.nvidia_smi,
        }


@dataclass(frozen=True, slots=True)
class PromptSpec:
    """One prompt scheduled for benchmarking."""

    label: str
    text: str
    context_tokens: int | None = None
    target_prompt_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class PromptSummary:
    """Aggregated metrics for one prompt or result label."""

    decode_tps: float | None
    prefill_tps: float | None
    draft_acceptance_pct: float | None


@dataclass(frozen=True, slots=True)
class RunOptions:
    """Options for one benchmark run."""

    label: str
    variant: str | None
    base_url: str
    suite: str
    contexts: tuple[int, ...]
    seeds: int
    max_tokens: int
    timeout: float = REQUEST_TIMEOUT
    cache_prompt: bool = False
    notes: str | None = None
    cuda_version: str | None = None
    toolchain: str | None = None
    attribution: str = "unverified"
    verified: bool = False
    no_nvidia_smi: bool = False
    gpu_label: str | None = None
    llama_source_dir: Path | None = None
    repo_root: Path = REPO_ROOT


def emit(text: str = "", *, error: bool = False) -> None:
    """Write primary CLI output or a diagnostic line.

    Args:
        text: Text to write.
        error: Write to stderr instead of stdout when true.
    """
    stream = sys.stderr if error else sys.stdout
    print(text, file=stream, flush=True)


def _clean_optional(value: str | None) -> str | None:
    """Return a stripped string, or None when it is empty or missing.

    Args:
        value: Candidate text value.

    Returns:
        Stripped non-empty text or None.
    """
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _as_float(value: Any) -> float | None:
    """Convert a JSON number or numeric string to a finite float.

    Args:
        value: Raw value from JSON or a subprocess field.

    Returns:
        Finite float value, or None when it cannot be parsed.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _as_int(value: Any) -> int | None:
    """Convert a JSON number or numeric string to an integer.

    Args:
        value: Raw value from JSON or a subprocess field.

    Returns:
        Integer value, or None when it cannot be parsed.
    """
    number = _as_float(value)
    return None if number is None else int(number)


def run_command(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout: float = 15.0,
) -> CommandResult | None:
    """Run a read-only subprocess and capture its output.

    Args:
        args: Executable and arguments to run.
        cwd: Optional working directory.
        timeout: Maximum time to wait in seconds.

    Returns:
        Captured command result, or None when the program cannot run.
    """
    try:
        completed = subprocess.run(  # noqa: S603
            list(args),
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("command %s could not run: %s", args[0], exc)
        return None
    return CommandResult(
        args=tuple(args),
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def normalize_base_url(raw: str) -> str:
    """Validate and normalize a llama-server base URL.

    A trailing ``/v1`` is removed so the result always points at the server
    root and endpoint paths can be appended consistently.

    Args:
        raw: URL supplied by the user.

    Returns:
        Normalized ``http`` or ``https`` base URL without a trailing slash.

    Raises:
        BenchError: If the URL is empty, malformed or uses a disallowed form.
    """
    value = raw.strip()
    if not value:
        raise BenchError("base URL must not be empty")
    if any(character.isspace() for character in value):
        raise BenchError(f"base URL must not contain whitespace: {raw!r}")
    try:
        parsed = urllib.parse.urlsplit(value)
        _ = parsed.port
    except ValueError as exc:
        raise BenchError(f"invalid base URL {raw!r}: {exc}") from exc
    if parsed.scheme not in {"http", "https"}:
        raise BenchError(f"unsupported URL scheme {parsed.scheme!r}; use http or https")
    if parsed.hostname is None:
        raise BenchError(f"base URL must include a host: {raw!r}")
    if parsed.username is not None or parsed.password is not None:
        raise BenchError("base URL must not include user information")
    if parsed.query or parsed.fragment:
        raise BenchError("base URL must not include a query string or fragment")
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[: -len("/v1")].rstrip("/")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def resolve_base_url(port: int, base_url: str | None) -> str:
    """Resolve the server base URL from an explicit URL or loopback port.

    Args:
        port: Loopback port used when ``base_url`` is None.
        base_url: Optional explicit base URL.

    Returns:
        Normalized base URL.

    Raises:
        BenchError: If the URL or port is invalid.
    """
    if port < 1 or port > 65535:
        raise BenchError(f"port must be between 1 and 65535, got {port}")
    if base_url is not None:
        return normalize_base_url(base_url)
    return normalize_base_url(f"http://127.0.0.1:{port}")


def validate_label(label: str) -> str:
    """Validate a result label so it is safe to use as a file name.

    Args:
        label: Candidate result label.

    Returns:
        The validated label.

    Raises:
        BenchError: If the label contains path separators or unsafe characters.
    """
    if not LABEL_PATTERN.fullmatch(label):
        raise BenchError(
            f"label {label!r} must contain only letters, digits, '.', '_' or '-' "
            "and start with a letter or digit"
        )
    return label


def resolve_output_dir(value: str | Path | None, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve the directory used to read and write result JSON files.

    Args:
        value: Explicit output directory, or None for ``bench/results`` at the
            repository root.
        repo_root: Repository root used for the default directory.

    Returns:
        Output directory path; not created until a result is written.
    """
    if value is None:
        return repo_root / "bench" / "results"
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def result_path(output_dir: Path, label: str) -> Path:
    """Return the JSON path for one validated result label.

    Args:
        output_dir: Directory holding result JSON files.
        label: Result label.

    Returns:
        Path to ``<output_dir>/<label>.json``.
    """
    return output_dir / f"{validate_label(label)}.json"


def parse_contexts(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of positive context sizes.

    Args:
        raw: Text such as ``"32768,131072,262144"``.

    Returns:
        Unique context sizes in the supplied order.

    Raises:
        ValueError: If the list is empty, has duplicates or contains a
            non-positive or non-integer entry.
    """
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("contexts must be a comma-separated list of positive integers")
    contexts: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(f"context size must be an integer, got {part!r}") from exc
        if value < 1:
            raise ValueError(f"context size must be positive, got {value}")
        if value > MAX_CONTEXT_TOKENS:
            raise ValueError(f"context size {value} exceeds maximum {MAX_CONTEXT_TOKENS}")
        if value in contexts:
            raise ValueError(f"duplicate context size {value}")
        contexts.append(value)
    return tuple(contexts)


def context_label(tokens: int) -> str:
    """Format a context size as a benchmark label.

    Args:
        tokens: Positive context size in tokens.

    Returns:
        Label such as ``"32k"`` for multiples of 1024, otherwise the integer.

    Raises:
        BenchError: If ``tokens`` is not positive.
    """
    if tokens < 1:
        raise BenchError(f"context size must be positive, got {tokens}")
    if tokens in CONTEXT_LABELS:
        return CONTEXT_LABELS[tokens]
    if tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return str(tokens)


def _filler_block(index: int) -> str:
    """Build one deterministic section of filler text.

    Args:
        index: Zero-based section index.

    Returns:
        Markdown-like section text.
    """
    paragraph = _FILLER_PARAGRAPHS[index % len(_FILLER_PARAGRAPHS)]
    if index % 3 == 2:
        second = _FILLER_PARAGRAPHS[(index + 1) % len(_FILLER_PARAGRAPHS)]
        body = f"{paragraph}\n\n{second}"
    else:
        snippet = _FILLER_SNIPPETS[index % len(_FILLER_SNIPPETS)]
        body = f"{paragraph}\n\n```python\n{snippet}```"
    return f"## Section {index + 1}\n\n{body}\n\n"


def build_filler(target_chars: int) -> str:
    """Build deterministic filler text of approximately ``target_chars`` length.

    Args:
        target_chars: Desired number of characters; values below one yield an
            empty string.

    Returns:
        Deterministic filler text generated from built-in constants.

    Raises:
        BenchError: If the requested filler length exceeds ``MAX_FILLER_CHARS``.
    """
    if target_chars <= 0:
        return ""
    if target_chars > MAX_FILLER_CHARS:
        raise BenchError(
            f"requested filler text of {target_chars} characters exceeds "
            f"the maximum of {MAX_FILLER_CHARS}"
        )
    chunks: list[str] = []
    length = 0
    index = 0
    while length < target_chars:
        block = _filler_block(index)
        remaining = target_chars - length
        if len(block) <= remaining:
            chunks.append(block)
            length += len(block)
        else:
            chunks.append(block[:remaining])
            break
        index += 1
    return "".join(chunks)


def build_context_prompt(
    target_tokens: int,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> str:
    """Build a long-context prompt sized for approximately ``target_tokens``.

    The prompt combines a deterministic reference document with a short
    instruction that asks for a long answer. Sizing is approximate; the server
    reports the actual ``prompt_n`` token count for each request.

    Args:
        target_tokens: Desired prompt length in tokens.
        chars_per_token: Character-to-token ratio used for sizing.

    Returns:
        Deterministic prompt text.

    Raises:
        BenchError: If the target length or ratio is out of range.
    """
    if target_tokens < 1:
        raise BenchError(f"target token count must be positive, got {target_tokens}")
    if target_tokens > MAX_CONTEXT_TOKENS:
        raise BenchError(f"target token count {target_tokens} exceeds maximum {MAX_CONTEXT_TOKENS}")
    if not math.isfinite(chars_per_token) or not (
        MIN_CHARS_PER_TOKEN <= chars_per_token <= MAX_CHARS_PER_TOKEN
    ):
        raise BenchError(
            f"chars_per_token must be between {MIN_CHARS_PER_TOKEN} and "
            f"{MAX_CHARS_PER_TOKEN}, got {chars_per_token}"
        )
    overhead_chars = len(_CONTEXT_PREFIX) + len(CONTEXT_INSTRUCTION)
    overhead_tokens = math.ceil(overhead_chars / chars_per_token)
    filler_tokens = max(0, target_tokens - overhead_tokens)
    filler_chars = int(filler_tokens * chars_per_token)
    return _CONTEXT_PREFIX + build_filler(filler_chars) + CONTEXT_INSTRUCTION


def calibrate_chars_per_token(
    tokenize: Callable[[str], int | None] | None,
    fallback: float = DEFAULT_CHARS_PER_TOKEN,
) -> float:
    """Measure the filler text's character-to-token ratio when possible.

    Args:
        tokenize: Optional callable returning the token count for text.
        fallback: Ratio used when tokenization is unavailable.

    Returns:
        Positive characters-per-token ratio within the configured bounds.
    """
    if tokenize is None:
        return fallback
    sample = build_filler(CALIBRATION_SAMPLE_CHARS)
    count = tokenize(sample)
    if count is None or count <= 0:
        return fallback
    ratio = len(sample) / count
    if not math.isfinite(ratio) or not (MIN_CHARS_PER_TOKEN <= ratio <= MAX_CHARS_PER_TOKEN):
        logger.warning(
            "server /tokenize returned an implausible chars-per-token ratio %r; "
            "using fallback %.2f",
            ratio,
            fallback,
        )
        return fallback
    return ratio


def _truncate_context_prompt(text: str, target_tokens: int, measured_tokens: int) -> str:
    """Shorten a context prompt proportionally while preserving its instruction.

    Args:
        text: Prompt text measured over budget.
        target_tokens: Desired maximum token count.
        measured_tokens: Measured token count of ``text``.

    Returns:
        Truncated prompt text.
    """
    if measured_tokens <= 0 or target_tokens <= 0:
        return ""
    scale = min(1.0, (target_tokens / measured_tokens) * 0.99)
    target_chars = int(len(text) * scale)
    if text.startswith(_CONTEXT_PREFIX) and text.endswith(CONTEXT_INSTRUCTION):
        filler = text[len(_CONTEXT_PREFIX) : len(text) - len(CONTEXT_INSTRUCTION)]
        overhead = len(_CONTEXT_PREFIX) + len(CONTEXT_INSTRUCTION)
        filler_chars = max(0, target_chars - overhead)
        return _CONTEXT_PREFIX + filler[:filler_chars] + CONTEXT_INSTRUCTION
    return text[:target_chars]


def fit_context_prompt(
    target_tokens: int,
    chars_per_token: float,
    *,
    tokenize: Callable[[str], int | None] | None = None,
    max_rounds: int = 3,
) -> tuple[str, int | None]:
    """Build a context prompt and shrink it when tokenization reports an overshoot.

    After the ratio-adjustment rounds, any remaining measured overshoot is
    truncated from the filler. Callers must still skip the prompt when the
    returned measured count exceeds ``target_tokens``.

    Args:
        target_tokens: Maximum desired prompt length in tokens.
        chars_per_token: Initial character-to-token ratio for sizing.
        tokenize: Optional callable returning the token count for text.
        max_rounds: Maximum number of prompt sizing attempts.

    Returns:
        Tuple of prompt text and its measured token count when available.
    """
    ratio = max(MIN_CHARS_PER_TOKEN, min(MAX_CHARS_PER_TOKEN, chars_per_token))
    text = build_context_prompt(target_tokens, ratio)
    count = tokenize(text) if tokenize is not None else None
    for _ in range(max(1, max_rounds) - 1):
        if count is None or count <= target_tokens:
            break
        ratio *= (target_tokens / count) * 0.995
        ratio = max(MIN_CHARS_PER_TOKEN, min(MAX_CHARS_PER_TOKEN, ratio))
        candidate = build_context_prompt(target_tokens, ratio)
        candidate_count = tokenize(candidate) if tokenize is not None else None
        if candidate_count is None:
            break
        text = candidate
        count = candidate_count
    for _ in range(3):
        if count is None or count <= target_tokens:
            break
        truncated = _truncate_context_prompt(text, target_tokens, count)
        truncated_count = tokenize(truncated) if tokenize is not None else None
        if truncated_count is None:
            break
        text = truncated
        count = truncated_count
    return text, count


def _find_kv_cache_source(repo_root: Path, source_root: Path | None) -> Path | None:
    """Find ``src/llama-kv-cache.cpp`` in local llama.cpp checkouts.

    Args:
        repo_root: Repository root.
        source_root: Optional explicit llama.cpp checkout root.

    Returns:
        Existing source file path, or None when no checkout provides it.
    """
    relative = Path("src") / "llama-kv-cache.cpp"
    if source_root is not None:
        candidate = source_root / relative
        return candidate if candidate.is_file() else None
    for checkout in (
        repo_root / "llama.cpp",
        repo_root / ".glimmer" / "work" / "llama.cpp",
    ):
        candidate = checkout / relative
        if candidate.is_file():
            return candidate
    return None


def build_fixed_prompts(
    repo_root: Path = REPO_ROOT,
    source_root: Path | None = None,
) -> list[PromptSpec]:
    """Build the fixed prompt suite.

    The suite always contains eight static prompts. When a local llama.cpp
    checkout is available under ``repo_root/llama.cpp``,
    ``repo_root/.glimmer/work/llama.cpp`` or ``source_root``, the suite also
    includes the ``long context`` prompt built from ``src/llama-kv-cache.cpp``.
    Without a checkout that prompt is skipped with a warning.

    Args:
        repo_root: Repository root containing optional managed checkouts.
        source_root: Optional explicit llama.cpp checkout root override.

    Returns:
        Ordered prompt specifications.
    """
    specs = [PromptSpec(label=name, text=text) for name, text in FIXED_STATIC_PROMPTS.items()]
    source_path = _find_kv_cache_source(repo_root, source_root)
    if source_path is None:
        if source_root is not None:
            detail = f"{source_root / 'src' / 'llama-kv-cache.cpp'} not found"
        else:
            detail = (
                f"{repo_root / 'llama.cpp' / 'src' / 'llama-kv-cache.cpp'} and "
                f"{repo_root / '.glimmer' / 'work' / 'llama.cpp' / 'src' / 'llama-kv-cache.cpp'}"
                " not found"
            )
        logger.warning(
            "skipping fixed 'long context' prompt: %s (using 8 static prompts)",
            detail,
        )
        return specs
    try:
        source = source_path.read_text(encoding="utf-8", errors="replace")[:90000]
    except OSError as exc:
        logger.warning(
            "skipping fixed 'long context' prompt: cannot read %s (%s)",
            source_path,
            exc,
        )
        return specs
    long_prompt = (
        "Here is a source file.\n\n```cpp\n"
        + source
        + "\n```\n\nDescribe how find_slot chooses cells, then write a short C++ sketch of the "
        "same idea."
    )
    specs.append(PromptSpec(label="long context", text=long_prompt))
    return specs


def _record_skipped(
    skipped: list[dict[str, Any]] | None,
    label: str,
    context_tokens: int,
    reason: str,
) -> None:
    """Log and optionally record one skipped context target.

    Args:
        skipped: Optional list receiving skipped-context metadata.
        label: Context label such as ``"262k"``.
        context_tokens: Requested context size in tokens.
        reason: Human-readable reason the target was skipped.
    """
    logger.warning("skipping %s context: %s", label, reason)
    if skipped is not None:
        skipped.append(
            {
                "label": label,
                "context_tokens": context_tokens,
                "reason": reason,
            }
        )


def prepare_context_prompts(
    contexts: Sequence[int],
    *,
    max_tokens: int,
    n_ctx: int | None,
    tokenize: Callable[[str], int | None] | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    skipped: list[dict[str, Any]] | None = None,
) -> list[PromptSpec]:
    """Build the short prompt and context-length prompts that fit the server.

    Context sizes are treated as nominal context windows. Each prompt is sized
    to leave room for ``max_tokens`` and chat-template overhead. Targets larger
    than a known server context, targets with no room for a prompt, and prompts
    that remain over budget after measured fitting are skipped with a warning
    and recorded in ``skipped`` when supplied.

    Args:
        contexts: Requested context sizes in tokens.
        max_tokens: Maximum generated tokens per request.
        n_ctx: Server context limit reported by ``/props``, or None if unknown.
        tokenize: Optional callable returning token counts for prompt text.
        chars_per_token: Initial character-to-token ratio for sizing.
        skipped: Optional list that receives skipped-context metadata entries.

    Returns:
        Ordered prompt specifications starting with ``short``.

    Raises:
        BenchError: If ``max_tokens`` is not positive, contexts are duplicated
            or a context exceeds ``MAX_CONTEXT_TOKENS``.
    """
    if max_tokens < 1:
        raise BenchError(f"max_tokens must be positive, got {max_tokens}")
    if not math.isfinite(chars_per_token) or not (
        MIN_CHARS_PER_TOKEN <= chars_per_token <= MAX_CHARS_PER_TOKEN
    ):
        raise BenchError(
            f"chars_per_token must be between {MIN_CHARS_PER_TOKEN} and "
            f"{MAX_CHARS_PER_TOKEN}, got {chars_per_token}"
        )
    seen: set[int] = set()
    specs = [PromptSpec(label="short", text=SHORT_CONTEXT_PROMPT)]
    reserve = max_tokens + CHAT_TEMPLATE_RESERVE_TOKENS
    warned_unknown = False
    for context_tokens in contexts:
        if context_tokens in seen:
            raise BenchError(f"duplicate context size {context_tokens}")
        seen.add(context_tokens)
        if context_tokens > MAX_CONTEXT_TOKENS:
            raise BenchError(f"context size {context_tokens} exceeds maximum {MAX_CONTEXT_TOKENS}")
        label = context_label(context_tokens)

        if n_ctx is not None and context_tokens > n_ctx:
            _record_skipped(
                skipped,
                label,
                context_tokens,
                f"requested {context_tokens} tokens exceeds server context {n_ctx}",
            )
            continue
        target = context_tokens - reserve
        if target < MIN_CONTEXT_PROMPT_TOKENS:
            _record_skipped(
                skipped,
                label,
                context_tokens,
                f"max_tokens={max_tokens} leaves no room for a prompt",
            )
            continue
        if n_ctx is None and not warned_unknown:
            logger.warning(
                "server context limit unknown; context prompts are approximate and "
                "may exceed the server limit"
            )
            warned_unknown = True
        try:
            text, count = fit_context_prompt(target, chars_per_token, tokenize=tokenize)
        except BenchError as exc:
            _record_skipped(skipped, label, context_tokens, str(exc))
            continue
        if count is not None and count > target:
            _record_skipped(
                skipped,
                label,
                context_tokens,
                f"measured {count} tokens exceeds target {target}",
            )
            continue
        specs.append(
            PromptSpec(
                label=label,
                text=text,
                context_tokens=context_tokens,
                target_prompt_tokens=target,
            )
        )
    return specs


def is_loopback_url(url: str) -> bool:
    """Return True when a URL points at a local loopback host.

    Args:
        url: Absolute URL to inspect.

    Returns:
        True for ``localhost`` or any IPv4/IPv6 loopback address.
    """
    try:
        host = urllib.parse.urlsplit(url).hostname
    except ValueError:
        return False
    if host is None:
        return False
    normalized = host.rstrip(".").lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _open_url(request: urllib.request.Request, *, timeout: float) -> Any:
    """Open an HTTP request without environment proxies for loopback hosts.

    Args:
        request: Prepared request with an HTTP(S) URL.
        timeout: Request timeout in seconds.

    Returns:
        Response context manager returned by urllib.
    """
    if is_loopback_url(request.full_url):
        # Environment HTTP(S)_PROXY values must not intercept a local server.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request, timeout=timeout)
    # The request URL was validated as HTTP(S) by normalize_base_url.
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310


def _extract_json_error_message(text: str) -> str | None:
    """Extract an error message from a JSON error response body.

    Args:
        text: Decoded response body.

    Returns:
        Extracted ``error.message`` (or equivalent) string, or None.
    """
    try:
        payload: Any = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping):
        return None
    payload_map = cast("Mapping[str, Any]", payload)
    error = payload_map.get("error")
    if isinstance(error, Mapping):
        message = cast("Mapping[str, Any]", error).get("message")
        if isinstance(message, str):
            message_text = str(message).strip()
            if message_text:
                return message_text
    if isinstance(error, str):
        error_text = str(error).strip()
        if error_text:
            return error_text
    message = payload_map.get("message")
    if isinstance(message, str):
        message_text = str(message).strip()
        if message_text:
            return message_text
    return None


def _format_http_error(url: str, exc: urllib.error.HTTPError) -> str:
    """Format an HTTP error with a bounded response-body diagnostic.

    Args:
        url: Request URL.
        exc: Raised HTTP error.

    Returns:
        Error message including any parsed JSON ``error.message`` or body text.
    """
    try:
        body = exc.read(MAX_ERROR_BODY_BYTES)
    except (OSError, http.client.HTTPException, ValueError):
        body = b""
    raw_text = body.decode("utf-8", errors="replace").strip()
    detail: str | None = None
    if raw_text:
        detail = _extract_json_error_message(raw_text)
        if detail is None:
            detail = raw_text[:MAX_ERROR_DETAIL_CHARS]
    if detail is not None:
        return f"HTTP {exc.code} from {url}: {detail}"
    return f"HTTP {exc.code} from {url}: {exc.reason}"


def _http_json(
    url: str,
    *,
    body: Mapping[str, Any] | None = None,
    timeout: float,
) -> dict[str, Any]:
    """Send one HTTP request and decode a JSON object response.

    Args:
        url: Absolute HTTP or HTTPS URL.
        body: Optional JSON body sent with POST; GET is used when omitted.
        timeout: Request timeout in seconds.

    Returns:
        Decoded JSON object.

    Raises:
        BenchError: If the request fails or the response is not a JSON object.
    """
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers: dict[str, str] = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    # The URL is validated by normalize_base_url and restricted to HTTP(S).
    request = urllib.request.Request(url, data=data, headers=headers)  # noqa: S310
    try:
        with _open_url(request, timeout=timeout) as response:
            raw_bytes = response.read()
    except urllib.error.HTTPError as exc:
        raise BenchError(_format_http_error(url, exc)) from exc
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        http.client.HTTPException,
    ) as exc:
        raise BenchError(f"failed to reach {url}: {exc}") from exc
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BenchError(f"response from {url} is not valid UTF-8: {exc}") from exc
    try:
        payload: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BenchError(f"invalid JSON response from {url}: {exc}") from exc
    if not isinstance(payload, dict):
        raise BenchError(f"expected a JSON object from {url}")
    return cast("dict[str, Any]", payload)


def endpoint_url(base_url: str, path: str) -> str:
    """Join a normalized base URL and an API path.

    Args:
        base_url: Normalized server base URL.
        path: Path beginning with ``/``.

    Returns:
        Full endpoint URL.
    """
    return f"{base_url}{path}"


def parse_timings(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Parse llama-server timing counters into a benchmark row.

    Args:
        raw: Server ``timings`` object from a completion response.

    Returns:
        Row containing raw counters, derived speeds, draft acceptance and step
        counts.

    Raises:
        BenchError: If a required timing counter is missing or invalid.
    """
    predicted_n = _as_int(raw.get("predicted_n"))
    predicted_ms = _as_float(raw.get("predicted_ms"))
    prompt_n = _as_int(raw.get("prompt_n"))
    prompt_ms = _as_float(raw.get("prompt_ms"))
    if predicted_n is None or predicted_ms is None or prompt_n is None or prompt_ms is None:
        raise BenchError(
            "timing counters must include predicted_n, predicted_ms, prompt_n and prompt_ms"
        )
    draft_parsed = _as_int(raw.get("draft_n"))
    draft_n = 0 if draft_parsed is None else max(0, draft_parsed)
    accepted_parsed = _as_int(raw.get("draft_n_accepted"))
    draft_n_accepted = 0 if accepted_parsed is None else max(0, accepted_parsed)
    cache_parsed = _as_int(raw.get("cache_n"))
    cache_n = 0 if cache_parsed is None else max(0, cache_parsed)
    steps = max(0, predicted_n - draft_n_accepted)
    decode_tps = 1000.0 * predicted_n / predicted_ms if predicted_ms > 0 else None
    prefill_tps = 1000.0 * prompt_n / prompt_ms if prompt_ms > 0 else None
    acceptance: float | None = None
    if draft_n > 0:
        acceptance = draft_n_accepted / draft_n
    return {
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "draft_n": draft_n,
        "draft_n_accepted": draft_n_accepted,
        "cache_n": cache_n,
        "tokens": predicted_n,
        "ms": predicted_ms,
        "prompt_tokens": prompt_n,
        "steps": steps,
        "decode_tokens_per_second": decode_tps,
        "prefill_tokens_per_second": prefill_tps,
        "draft_acceptance": acceptance,
        "draft_acceptance_pct": None if acceptance is None else acceptance * 100.0,
    }


def ask(
    base_url: str,
    text: str,
    seed: int,
    max_tokens: int,
    *,
    timeout: float = REQUEST_TIMEOUT,
    cache_prompt: bool = False,
) -> dict[str, Any]:
    """Request one chat completion and return its parsed timing row.

    Args:
        base_url: Normalized llama-server base URL.
        text: Prompt text sent as the user message.
        seed: Sampling seed.
        max_tokens: Maximum number of tokens to generate.
        timeout: Request timeout in seconds.
        cache_prompt: Whether llama-server may reuse a cached prompt prefix.

    Returns:
        Parsed timing row for the completion.

    Raises:
        BenchError: If the request fails or returns invalid timings.
    """
    body = {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "seed": seed,
        "temperature": SAMPLING["temperature"],
        "top_p": SAMPLING["top_p"],
        "top_k": SAMPLING["top_k"],
        "cache_prompt": cache_prompt,
    }
    payload = _http_json(
        endpoint_url(base_url, "/v1/chat/completions"),
        body=body,
        timeout=timeout,
    )
    timings = payload.get("timings")
    if not isinstance(timings, Mapping):
        raise BenchError("llama-server response did not include timing counters")
    row = parse_timings(cast("Mapping[str, Any]", timings))
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            finish_reason = cast("Mapping[str, Any]", first).get("finish_reason")
            if isinstance(finish_reason, str):
                row["finish_reason"] = finish_reason
    return row


def fetch_context_limit(base_url: str, *, timeout: float = REQUEST_TIMEOUT) -> int | None:
    """Read the server context limit from llama-server ``/props``.

    Args:
        base_url: Normalized llama-server base URL.
        timeout: Request timeout in seconds.

    Returns:
        Context token limit, or None when it is unavailable.
    """
    try:
        payload = _http_json(endpoint_url(base_url, "/props"), timeout=timeout)
    except BenchError as exc:
        logger.warning("could not read server /props: %s", exc)
        return None
    default_settings = payload.get("default_generation_settings")
    candidate: Any = None
    if isinstance(default_settings, Mapping):
        candidate = cast("Mapping[str, Any]", default_settings).get("n_ctx")
    if candidate is None:
        candidate = payload.get("n_ctx")
    n_ctx = _as_int(candidate)
    if n_ctx is None or n_ctx < 1:
        logger.warning("/props response did not include a usable n_ctx")
        return None
    return n_ctx


def tokenize_count(
    base_url: str,
    text: str,
    *,
    timeout: float = REQUEST_TIMEOUT,
) -> int | None:
    """Return the token count for text using llama-server ``/tokenize``.

    Args:
        base_url: Normalized llama-server base URL.
        text: Text to tokenize.
        timeout: Request timeout in seconds.

    Returns:
        Token count, or None when the endpoint is unavailable or invalid.
    """
    try:
        payload = _http_json(
            endpoint_url(base_url, "/tokenize"),
            body={"content": text},
            timeout=timeout,
        )
    except BenchError as exc:
        logger.warning("could not tokenize prompt via server /tokenize: %s", exc)
        return None
    count = _as_int(payload.get("count"))
    if count is not None and count > 0:
        return count
    tokens = payload.get("tokens")
    if isinstance(tokens, list) and tokens:
        return len(tokens)
    logger.warning("/tokenize response did not include token counts")
    return None


def _parse_int_field(value: str) -> int | None:
    """Parse an integer from an nvidia-smi CSV field.

    Args:
        value: Raw field text, possibly containing units or ``N/A``.

    Returns:
        Parsed integer, or None when absent or invalid.
    """
    match = re.search(r"[0-9]+(?:\.[0-9]+)?", value)
    if match is None:
        return None
    return round(float(match.group(0)))


def _normalize_gpu_text(value: str) -> str | None:
    """Normalize an nvidia-smi text field, treating blank and N/A as None.

    Args:
        value: Raw CSV field text.

    Returns:
        Stripped field value, or None when blank or unavailable.
    """
    text = value.strip()
    if not text or text.upper() in {"N/A", "NA", "[N/A]"}:
        return None
    return text


def parse_gpu_csv(output: str, *, has_compute_cap: bool = True) -> GpuSnapshot | None:
    """Parse the first usable GPU row from ``nvidia-smi --format=csv,noheader,nounits``.

    Blank and ``N/A`` fields are normalized to None. A row is usable only when
    at least one field contains a real value. On multi-GPU hosts the first
    reported GPU is used.

    Args:
        output: Command stdout.
        has_compute_cap: Whether the row includes a compute capability field.

    Returns:
        Parsed GPU snapshot, or None when no usable row is found.
    """
    reader = csv.reader(output.splitlines())
    expected = 5 if has_compute_cap else 4
    for row in reader:
        cells = [cell.strip() for cell in row]
        if not any(cells):
            continue
        if len(cells) < expected:
            continue
        name = _normalize_gpu_text(cells[0])
        total = _parse_int_field(cells[1])
        used = _parse_int_field(cells[2])
        driver = _normalize_gpu_text(cells[3])
        compute_cap = _normalize_gpu_text(cells[4]) if has_compute_cap and len(cells) > 4 else None
        if (
            name is None
            and total is None
            and used is None
            and driver is None
            and compute_cap is None
        ):
            continue
        return GpuSnapshot(
            name=name,
            vram_total_mib=total,
            vram_used_mib=used,
            driver_version=driver,
            compute_capability=compute_cap,
        )
    return None


def query_gpu_snapshot() -> GpuSnapshot | None:
    """Query GPU details with ``nvidia-smi``, retrying without compute capability.

    Returns:
        Parsed GPU snapshot, or None when ``nvidia-smi`` is missing or fails.
    """
    queries = (
        ("name,memory.total,memory.used,driver_version,compute_cap", True),
        ("name,memory.total,memory.used,driver_version", False),
    )
    for fields, has_compute_cap in queries:
        result = run_command(
            ("nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits")
        )
        if result is None:
            logger.debug("nvidia-smi is not available")
            return None
        if result.returncode != 0:
            logger.debug(
                "nvidia-smi query failed (exit %d): %s",
                result.returncode,
                result.stderr.strip(),
            )
            continue
        snapshot = parse_gpu_csv(result.stdout, has_compute_cap=has_compute_cap)
        if snapshot is not None:
            return snapshot
        logger.debug("nvidia-smi output did not contain a usable GPU row")
    return None


def collect_hardware(
    *,
    no_nvidia_smi: bool = False,
    gpu_label: str | None = None,
    cuda_version: str | None = None,
    toolchain: str | None = None,
) -> HardwareInfo:
    """Collect hardware, VRAM and toolchain metadata for a result.

    When ``nvidia-smi`` reports multiple GPUs, the first GPU row is recorded.

    Args:
        no_nvidia_smi: Skip ``nvidia-smi`` detection when true.
        gpu_label: Optional GPU name override.
        cuda_version: Optional CUDA version override.
        toolchain: Optional toolchain description override.

    Returns:
        Hardware metadata; unavailable fields are None.
    """
    snapshot: GpuSnapshot | None = None
    if no_nvidia_smi:
        logger.debug("nvidia-smi detection disabled by --no-nvidia-smi")
    else:
        snapshot = query_gpu_snapshot()
    if snapshot is not None and not (
        snapshot.name is not None
        or snapshot.vram_total_mib is not None
        or snapshot.vram_used_mib is not None
        or snapshot.driver_version is not None
        or snapshot.compute_capability is not None
    ):
        snapshot = None
    gpu_name = _clean_optional(gpu_label)
    if gpu_name is None and snapshot is not None:
        gpu_name = _clean_optional(snapshot.name)
    return HardwareInfo(
        gpu_name=gpu_name,
        vram_total_mib=None if snapshot is None else snapshot.vram_total_mib,
        vram_used_mib=None if snapshot is None else snapshot.vram_used_mib,
        driver_version=None if snapshot is None else _clean_optional(snapshot.driver_version),
        compute_capability=None if snapshot is None else snapshot.compute_capability,
        cuda_version=_clean_optional(cuda_version),
        toolchain=_clean_optional(toolchain),
        platform=platform.platform(),
        machine=platform.machine(),
        nvidia_smi=snapshot is not None,
    )


def _read_json_object(path: Path) -> Mapping[str, Any] | None:
    """Read a JSON object file, returning None when unavailable.

    Args:
        path: Path to a JSON file.

    Returns:
        Parsed mapping, or None on read or parse failure.
    """
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug("could not read %s: %s", path, exc)
        return None
    if not isinstance(raw, Mapping):
        logger.debug("%s does not contain a JSON object", path)
        return None
    return cast("Mapping[str, Any]", raw)


def current_repo_commit(repo_root: Path) -> str | None:
    """Return the current git HEAD commit for the repository.

    Args:
        repo_root: Repository root directory.

    Returns:
        Full commit hash, or None when git metadata is unavailable.
    """
    result = run_command(("git", "rev-parse", "HEAD"), cwd=repo_root)
    if result is None or result.returncode != 0:
        logger.debug("could not determine git HEAD in %s", repo_root)
        return None
    commit = result.stdout.strip()
    return commit or None


def collect_pins(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Collect pinned versions, patch-series entries and repository commit.

    Args:
        repo_root: Repository root containing ``versions.json`` and
            ``patches/series.json``.

    Returns:
        Provenance mapping with llama.cpp, glimmer-turbo, repository commit and
        patch entries.
    """
    versions = _read_json_object(repo_root / "versions.json") or {}
    llama = versions.get("llama_cpp")
    llama_map = cast("Mapping[str, Any]", llama) if isinstance(llama, Mapping) else {}
    glimmer = versions.get("glimmer_turbo")
    glimmer_map = cast("Mapping[str, Any]", glimmer) if isinstance(glimmer, Mapping) else {}

    series = _read_json_object(repo_root / "patches" / "series.json") or {}
    raw_patches = series.get("patches")
    patches: list[dict[str, Any]] = []
    if isinstance(raw_patches, list):
        for entry in raw_patches:
            if not isinstance(entry, Mapping):
                continue
            entry_map = cast("Mapping[str, Any]", entry)
            path = entry_map.get("path")
            sha256 = entry_map.get("sha256")
            purpose = entry_map.get("purpose")
            patches.append(
                {
                    "path": path if isinstance(path, str) else None,
                    "sha256": sha256 if isinstance(sha256, str) else None,
                    "purpose": purpose if isinstance(purpose, str) else None,
                }
            )

    return {
        "llama_cpp": {
            "repository": _clean_optional(
                llama_map.get("repository")
                if isinstance(llama_map.get("repository"), str)
                else None
            ),
            "commit": _clean_optional(
                llama_map.get("commit") if isinstance(llama_map.get("commit"), str) else None
            ),
        },
        "glimmer_turbo": {
            "repository": _clean_optional(
                glimmer_map.get("repository")
                if isinstance(glimmer_map.get("repository"), str)
                else None
            ),
            "commit": _clean_optional(
                glimmer_map.get("commit") if isinstance(glimmer_map.get("commit"), str) else None
            ),
        },
        "repository_commit": current_repo_commit(repo_root),
        "patches": patches,
    }


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> PromptSummary:
    """Aggregate timing rows into pooled speed and acceptance metrics.

    Missing fields from older result files are tolerated and produce None
    metrics where no data is available.

    Args:
        rows: Timing rows for one prompt.

    Returns:
        Aggregated decode speed, prefill speed and draft acceptance percentage.
    """
    tokens = sum(_row_tokens(row) for row in rows)
    ms = sum(_row_ms(row) for row in rows)
    decode: float | None = 1000.0 * tokens / ms if ms > 0 else None
    if decode is None:
        decode = _mean_defined(_row_decode_tps(row) for row in rows)

    prompt_tokens = sum(_row_prompt_tokens(row) for row in rows)
    prompt_ms = sum(_row_prompt_ms(row) for row in rows)
    prefill: float | None = 1000.0 * prompt_tokens / prompt_ms if prompt_ms > 0 else None
    if prefill is None:
        prefill = _mean_defined(_row_prefill_tps(row) for row in rows)

    draft_n = sum(_row_draft_n(row) for row in rows)
    accepted = sum(_row_draft_accepted(row) for row in rows)
    acceptance_pct: float | None = 100.0 * accepted / draft_n if draft_n > 0 else None
    if acceptance_pct is None:
        acceptance_pct = _mean_defined(_row_acceptance_pct(row) for row in rows)
    return PromptSummary(
        decode_tps=decode,
        prefill_tps=prefill,
        draft_acceptance_pct=acceptance_pct,
    )


def _row_tokens(row: Mapping[str, Any]) -> float:
    """Return generated token count from a new or legacy row.

    Args:
        row: Timing row.

    Returns:
        Token count, or zero when absent.
    """
    for key in ("predicted_n", "tokens"):
        value = _as_float(row.get(key))
        if value is not None:
            return value
    return 0.0


def _row_ms(row: Mapping[str, Any]) -> float:
    """Return generation time in milliseconds from a new or legacy row.

    Args:
        row: Timing row.

    Returns:
        Generation time, or zero when absent.
    """
    for key in ("predicted_ms", "ms"):
        value = _as_float(row.get(key))
        if value is not None:
            return value
    return 0.0


def _row_prompt_tokens(row: Mapping[str, Any]) -> float:
    """Return prompt token count from a new or legacy row.

    Args:
        row: Timing row.

    Returns:
        Prompt token count, or zero when absent.
    """
    for key in ("prompt_n", "prompt_tokens"):
        value = _as_float(row.get(key))
        if value is not None:
            return value
    return 0.0


def _row_prompt_ms(row: Mapping[str, Any]) -> float:
    """Return prompt reading time in milliseconds from a row.

    Args:
        row: Timing row.

    Returns:
        Prompt reading time, or zero when absent.
    """
    value = _as_float(row.get("prompt_ms"))
    return 0.0 if value is None else value


def _row_steps(row: Mapping[str, Any]) -> float:
    """Return decoding step count from a new or legacy row.

    Args:
        row: Timing row.

    Returns:
        Step count, or zero when absent.
    """
    steps = _as_float(row.get("steps"))
    if steps is not None:
        return steps
    tokens = _row_tokens(row)
    accepted = _row_draft_accepted(row)
    return max(0.0, tokens - accepted) if tokens > 0 else 0.0


def _row_draft_n(row: Mapping[str, Any]) -> float:
    """Return drafted token count from a row.

    Args:
        row: Timing row.

    Returns:
        Drafted token count, or zero when absent.
    """
    value = _as_float(row.get("draft_n"))
    return 0.0 if value is None else value


def _row_draft_accepted(row: Mapping[str, Any]) -> float:
    """Return accepted draft token count from a row.

    Args:
        row: Timing row.

    Returns:
        Accepted draft token count, or zero when absent.
    """
    value = _as_float(row.get("draft_n_accepted"))
    return 0.0 if value is None else value


def _row_decode_tps(row: Mapping[str, Any]) -> float | None:
    """Return per-answer decode speed from a row.

    Args:
        row: Timing row.

    Returns:
        Decode tokens per second, or None when absent.
    """
    for key in ("decode_tokens_per_second", "decode_tps"):
        value = _as_float(row.get(key))
        if value is not None:
            return value
    tokens = _row_tokens(row)
    ms = _row_ms(row)
    return 1000.0 * tokens / ms if ms > 0 else None


def _row_prefill_tps(row: Mapping[str, Any]) -> float | None:
    """Return per-answer prefill speed from a row.

    Args:
        row: Timing row.

    Returns:
        Prefill tokens per second, or None when absent.
    """
    for key in ("prefill_tokens_per_second", "prefill_tps"):
        value = _as_float(row.get(key))
        if value is not None:
            return value
    prompt_tokens = _row_prompt_tokens(row)
    prompt_ms = _row_prompt_ms(row)
    return 1000.0 * prompt_tokens / prompt_ms if prompt_ms > 0 else None


def _row_acceptance_pct(row: Mapping[str, Any]) -> float | None:
    """Return draft acceptance percentage from a row.

    Args:
        row: Timing row.

    Returns:
        Draft acceptance percentage, or None when no drafts were reported.
    """
    value = _as_float(row.get("draft_acceptance_pct"))
    if value is not None:
        return value
    acceptance = _as_float(row.get("draft_acceptance"))
    if acceptance is not None:
        return acceptance * 100.0
    draft_n = _row_draft_n(row)
    accepted = _row_draft_accepted(row)
    return 100.0 * accepted / draft_n if draft_n > 0 else None


def _mean_defined(values: Iterable[float | None]) -> float | None:
    """Return the mean of the non-None values in an iterable.

    Args:
        values: Iterable of numbers or None.

    Returns:
        Mean value, or None when no values are defined.
    """
    defined = [value for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None


def _run_prompts(run: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the prompts mapping from a result, or an empty mapping.

    Args:
        run: Loaded result JSON object.

    Returns:
        Mapping of prompt label to timing rows.
    """
    prompts = run.get("prompts")
    return cast("Mapping[str, Any]", prompts) if isinstance(prompts, Mapping) else {}


def _prompt_rows(prompts: Mapping[str, Any], name: str) -> list[Mapping[str, Any]]:
    """Return valid timing row mappings for one prompt label.

    Args:
        prompts: Prompt mapping from a result.
        name: Prompt label.

    Returns:
        List of row mappings; empty when missing or malformed.
    """
    rows = prompts.get(name)
    if not isinstance(rows, list):
        return []
    return [cast("Mapping[str, Any]", row) for row in rows if isinstance(row, Mapping)]


def summarize_run(run: Mapping[str, Any]) -> dict[str, float | None]:
    """Compute aggregate totals for one recorded run.

    Args:
        run: Loaded result JSON object.

    Returns:
        Mapping with pooled decode/prefill speed, median answer speed, step
        metrics and draft acceptance.
    """
    prompts = _run_prompts(run)
    rows: list[Mapping[str, Any]] = []
    for prompt_name in prompts:
        rows.extend(_prompt_rows(prompts, prompt_name))
    tokens = sum(_row_tokens(row) for row in rows)
    ms = sum(_row_ms(row) for row in rows)
    prompt_tokens = sum(_row_prompt_tokens(row) for row in rows)
    prompt_ms = sum(_row_prompt_ms(row) for row in rows)
    steps = sum(_row_steps(row) for row in rows)
    draft_n = sum(_row_draft_n(row) for row in rows)
    accepted = sum(_row_draft_accepted(row) for row in rows)
    answer_speeds = [
        speed for row in rows if (speed := _row_decode_tps(row)) is not None and speed > 0
    ]
    return {
        "decode_tps": 1000.0 * tokens / ms if ms > 0 else None,
        "median_answer_tps": statistics.median(answer_speeds) if answer_speeds else None,
        "prefill_tps": 1000.0 * prompt_tokens / prompt_ms if prompt_ms > 0 else None,
        "tokens_per_step": tokens / steps if steps > 0 else None,
        "ms_per_step": ms / steps if steps > 0 else None,
        "draft_acceptance_pct": 100.0 * accepted / draft_n if draft_n > 0 else None,
    }


def format_progress_line(label: str, summary: PromptSummary) -> str:
    """Format a one-line progress summary for a prompt or run.

    Args:
        label: Prompt or aggregate label.
        summary: Aggregated metrics.

    Returns:
        Human-readable progress line.
    """
    decode = "n/a" if summary.decode_tps is None else f"{summary.decode_tps:.0f}"
    prefill = "n/a" if summary.prefill_tps is None else f"{summary.prefill_tps:.0f}"
    acceptance = (
        "n/a" if summary.draft_acceptance_pct is None else f"{summary.draft_acceptance_pct:.1f}%"
    )
    return (
        f"{label:12s} decode {decode:>6s} tok/s  prefill {prefill:>7s} tok/s  "
        f"accept {acceptance:>6s}"
    )


def _nested_get(mapping: Mapping[str, Any], *keys: str) -> Any:
    """Read a nested value from mappings, returning None when any key is absent.

    Args:
        mapping: Root mapping.
        *keys: Sequence of keys to traverse.

    Returns:
        Nested value, or None when a key is missing or not a mapping.
    """
    current: Any = mapping
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = cast("Mapping[str, Any]", current).get(key)
    return current


def _cell(value: Any) -> str:
    """Escape a value for a Markdown table cell.

    Args:
        value: Text, number or None.

    Returns:
        Safe single-line cell text or ``n/a``.
    """
    if value is None:
        return "n/a"
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    if not text:
        return "n/a"
    return text.replace("|", "\\|")


def _fmt_number(value: float | None, digits: int = 0) -> str:
    """Format a finite number or return ``n/a``.

    Args:
        value: Number or None.
        digits: Number of fractional digits.

    Returns:
        Formatted string.
    """
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _fmt_percent(value: float | None, digits: int = 1) -> str:
    """Format a percentage or return ``n/a``.

    Args:
        value: Percentage value or None.
        digits: Number of fractional digits.

    Returns:
        Formatted percentage string.
    """
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}%"


def _format_patch_pins(patches: Any) -> str:
    """Format patch-series provenance for a comparison metadata table.

    Args:
        patches: Patch entry list from pins metadata.

    Returns:
        Comma-separated ``name@hash`` entries or ``n/a``.
    """
    if not isinstance(patches, list) or not patches:
        return "n/a"
    parts: list[str] = []
    for entry in patches:
        if not isinstance(entry, Mapping):
            continue
        entry_map = cast("Mapping[str, Any]", entry)
        path = entry_map.get("path")
        sha256 = entry_map.get("sha256")
        if not isinstance(path, str):
            continue
        name = Path(path).name
        short_hash = sha256[:8] if isinstance(sha256, str) else "?"
        parts.append(f"{name}@{short_hash}")
    return ", ".join(parts) if parts else "n/a"


def _format_bool(value: Any) -> str | None:
    """Format a boolean JSON value as yes/no, or return None when absent.

    Args:
        value: Candidate boolean value.

    Returns:
        ``"yes"`` or ``"no"`` for booleans, otherwise None.
    """
    if isinstance(value, bool):
        return "yes" if value else "no"
    return None


def _format_contexts(value: Any) -> str | None:
    """Format a recorded context-size list for comparison metadata.

    Args:
        value: Candidate contexts list.

    Returns:
        Comma-separated sizes, ``"none"`` for an empty list, or None.
    """
    if not isinstance(value, list):
        return None
    if not value:
        return "none"
    return ", ".join(str(item) for item in value)


def _format_skipped_contexts(value: Any) -> str | None:
    """Format recorded skipped-context metadata for comparison rows.

    Args:
        value: Candidate skipped-context list.

    Returns:
        Comma-separated skipped entries, ``"none"`` for an empty list, or None.
    """
    if not isinstance(value, list):
        return None
    if not value:
        return "none"
    parts: list[str] = []
    for item in value:
        if isinstance(item, Mapping):
            item_map = cast("Mapping[str, Any]", item)
            label = item_map.get("label")
            reason = item_map.get("reason")
            if isinstance(label, str) and isinstance(reason, str):
                parts.append(f"{label} ({reason})")
            elif isinstance(label, str):
                parts.append(label)
        elif isinstance(item, str):
            parts.append(item)
    return ", ".join(parts) if parts else "none"


def _run_cache_prompt(run: Mapping[str, Any]) -> Any:
    """Return the recorded cache_prompt setting from a run.

    Args:
        run: Loaded result mapping.

    Returns:
        Recorded boolean setting or None.
    """
    value = _nested_get(run, "sampling", "cache_prompt")
    return run.get("cache_prompt") if value is None else value


def _metadata_rows(
    runs: Sequence[tuple[str, Mapping[str, Any]]],
) -> list[tuple[str, list[str]]]:
    """Build metadata table rows for a comparison.

    Args:
        runs: Pairs of label and loaded result mapping.

    Returns:
        List of ``(row label, cells)`` tuples.
    """
    row_specs: list[tuple[str, Callable[[Mapping[str, Any]], Any]]] = [
        ("variant", lambda run: run.get("variant")),
        ("timestamp (UTC)", lambda run: run.get("timestamp")),
        ("base URL", lambda run: run.get("base_url")),
        ("GPU", lambda run: _nested_get(run, "hardware", "gpu_name")),
        ("VRAM used (MiB)", lambda run: _nested_get(run, "hardware", "vram_used_mib")),
        ("VRAM total (MiB)", lambda run: _nested_get(run, "hardware", "vram_total_mib")),
        ("driver version", lambda run: _nested_get(run, "hardware", "driver_version")),
        (
            "compute capability",
            lambda run: _nested_get(run, "hardware", "compute_capability"),
        ),
        ("CUDA version", lambda run: _nested_get(run, "hardware", "cuda_version")),
        ("toolchain", lambda run: _nested_get(run, "hardware", "toolchain")),
        ("platform", lambda run: _nested_get(run, "hardware", "platform")),
        ("machine", lambda run: _nested_get(run, "hardware", "machine")),
        (
            "nvidia-smi",
            lambda run: _format_bool(_nested_get(run, "hardware", "nvidia_smi")),
        ),
        (
            "llama.cpp commit",
            lambda run: (
                _nested_get(run, "pins", "llama_cpp", "commit") or run.get("llama_cpp_commit")
            ),
        ),
        (
            "glimmer-turbo commit",
            lambda run: (
                _nested_get(run, "pins", "glimmer_turbo", "commit")
                or run.get("glimmer_turbo_commit")
            ),
        ),
        (
            "repository commit",
            lambda run: (
                _nested_get(run, "pins", "repository_commit") or run.get("repository_commit")
            ),
        ),
        ("patch series", lambda run: _format_patch_pins(_nested_get(run, "pins", "patches"))),
        ("suite", lambda run: run.get("suite")),
        ("contexts", lambda run: _format_contexts(run.get("contexts"))),
        (
            "skipped contexts",
            lambda run: _format_skipped_contexts(run.get("skipped_contexts")),
        ),
        ("cache prompt", lambda run: _format_bool(_run_cache_prompt(run))),
        ("seeds", lambda run: run.get("seeds")),
        ("max tokens", lambda run: run.get("max_tokens")),
        ("attribution", lambda run: run.get("attribution") or "unverified"),
        ("verified", lambda run: "yes" if run.get("verified") is True else "no"),
        ("notes", lambda run: run.get("notes")),
    ]
    rows: list[tuple[str, list[str]]] = []
    for row_label, getter in row_specs:
        cells = [_cell(getter(run)) for _, run in runs]
        rows.append((row_label, cells))
    return rows


def format_comparison(runs: Sequence[tuple[str, Mapping[str, Any]]]) -> str:
    """Render a Markdown comparison for recorded benchmark results.

    Args:
        runs: Pairs of label and loaded result mapping.

    Returns:
        Markdown text with metadata, per-prompt metrics and aggregate totals.
    """
    labels = [label for label, _ in runs]
    lines: list[str] = [
        "## Benchmark comparison",
        "",
        "| metadata | " + " | ".join(_cell(label) for label in labels) + " |",
        "|---|" + "---|" * len(labels),
    ]
    for row_label, cells in _metadata_rows(runs):
        lines.append(f"| {_cell(row_label)} | " + " | ".join(cells) + " |")

    prompt_names: list[str] = []
    run_prompts: list[Mapping[str, Any]] = []
    for _, run in runs:
        prompts = _run_prompts(run)
        run_prompts.append(prompts)
        for name in prompts:
            if name not in prompt_names:
                prompt_names.append(name)

    lines.extend(
        [
            "",
            "### Per-prompt results",
            "",
            "| prompt | metric | " + " | ".join(_cell(label) for label in labels) + " |",
            "|---|---|" + "---|" * len(labels),
        ]
    )
    if not prompt_names:
        lines.append("| n/a | n/a | " + " | ".join("n/a" for _ in labels) + " |")
    metrics = (
        ("decode tok/s", lambda summary: _fmt_number(summary.decode_tps, 0)),
        ("prefill tok/s", lambda summary: _fmt_number(summary.prefill_tps, 0)),
        ("draft acceptance", lambda summary: _fmt_percent(summary.draft_acceptance_pct, 1)),
    )
    for name in prompt_names:
        summaries = [summarize_rows(_prompt_rows(prompts, name)) for prompts in run_prompts]
        for metric_name, formatter in metrics:
            cells = [formatter(summary) for summary in summaries]
            lines.append(f"| {_cell(name)} | {_cell(metric_name)} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "### Totals",
            "",
            "| metric | " + " | ".join(_cell(label) for label in labels) + " |",
            "|---|" + "---|" * len(labels),
        ]
    )
    totals = [summarize_run(run) for _, run in runs]
    total_rows = (
        ("all tokens / all time (tok/s)", "decode_tps", _fmt_number),
        ("median answer (tok/s)", "median_answer_tps", _fmt_number),
        ("all prompt tokens / all time (tok/s)", "prefill_tps", _fmt_number),
        ("tokens per step", "tokens_per_step", lambda value: _fmt_number(value, 2)),
        ("milliseconds per step", "ms_per_step", lambda value: _fmt_number(value, 1)),
        ("draft acceptance", "draft_acceptance_pct", _fmt_percent),
    )
    for label, key, formatter in total_rows:
        cells = [formatter(summary.get(key)) for summary in totals]
        lines.append(f"| {_cell(label)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_result(output_dir: Path, label: str) -> dict[str, Any]:
    """Load one recorded result JSON file.

    Args:
        output_dir: Directory holding result JSON files.
        label: Result label.

    Returns:
        Loaded JSON object.

    Raises:
        BenchError: If the file is missing, unreadable or not a JSON object.
    """
    path = result_path(output_dir, label)
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BenchError(f"result file not found: {path}") from exc
    except OSError as exc:
        raise BenchError(f"could not read result file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise BenchError(f"result file is not valid JSON: {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise BenchError(f"result file must contain a JSON object: {path}")
    return cast("dict[str, Any]", raw)


def compare(labels: Sequence[str], output_dir: Path) -> str:
    """Load recorded results and return a Markdown comparison.

    Args:
        labels: Result labels loaded from ``<output_dir>/<label>.json``.
        output_dir: Directory holding result JSON files.

    Returns:
        Rendered Markdown comparison.

    Raises:
        BenchError: If any result file cannot be loaded.
    """
    loaded = [(label, load_result(output_dir, label)) for label in labels]
    return format_comparison(loaded)


def write_result(record: Mapping[str, Any], output_dir: Path, label: str) -> Path:
    """Atomically write a result mapping to ``<output_dir>/<label>.json``.

    Args:
        record: JSON-serializable result mapping.
        output_dir: Destination directory; created when missing.
        label: Result label used for the file name.

    Returns:
        Path to the written JSON file.

    Raises:
        BenchError: If the label, output directory or temporary file is invalid
            or cannot be written.
    """
    path = result_path(output_dir, label)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=output_dir,
        )
    except OSError as exc:
        raise BenchError(f"could not prepare result file {path}: {exc}") from exc
    temp_path = Path(temp_name)
    try:
        try:
            handle = os.fdopen(descriptor, "w", encoding="utf-8")
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(descriptor)
            raise
        with handle:
            json.dump(record, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(path)
    except OSError as exc:
        with contextlib.suppress(OSError):
            temp_path.unlink(missing_ok=True)
        raise BenchError(f"could not write result file {path}: {exc}") from exc
    return path


def run_benchmark(
    options: RunOptions,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the configured benchmark suite against a running llama-server.

    Args:
        options: Benchmark run options.
        progress: Optional callback receiving one progress line per prompt.

    Returns:
        Result mapping ready to be written as JSON.

    Raises:
        BenchError: If options are invalid or the server cannot be queried.
    """
    if options.seeds < 1:
        raise BenchError(f"seeds must be positive, got {options.seeds}")
    if options.max_tokens < 1:
        raise BenchError(f"max_tokens must be positive, got {options.max_tokens}")
    n_ctx = fetch_context_limit(options.base_url, timeout=min(options.timeout, 60.0))
    logger.info("server context limit: %s", n_ctx if n_ctx is not None else "unknown")

    tokenize_available = True

    def tokenize(text: str) -> int | None:
        """Tokenize prompt text while the server endpoint is available.

        Args:
            text: Prompt text to tokenize.

        Returns:
            Token count, or None when unavailable.
        """
        nonlocal tokenize_available
        if not tokenize_available:
            return None
        count = tokenize_count(options.base_url, text, timeout=min(options.timeout, 120.0))
        if count is None:
            tokenize_available = False
        return count

    skipped_contexts: list[dict[str, Any]] = []
    if options.suite == "fixed":
        specs = build_fixed_prompts(options.repo_root, options.llama_source_dir)
        if not specs:
            raise BenchError("fixed suite did not produce any prompts")
    elif options.suite == "contexts":
        ratio = calibrate_chars_per_token(tokenize)
        if not tokenize_available:
            logger.warning("server /tokenize unavailable; context prompt sizes are approximate")
        specs = prepare_context_prompts(
            options.contexts,
            max_tokens=options.max_tokens,
            n_ctx=n_ctx,
            tokenize=tokenize,
            chars_per_token=ratio,
            skipped=skipped_contexts,
        )
    else:
        raise BenchError(f"unknown suite {options.suite!r}")

    ask(
        options.base_url,
        WARMUP_PROMPT,
        WARMUP_SEED,
        WARMUP_MAX_TOKENS,
        timeout=options.timeout,
        cache_prompt=options.cache_prompt,
    )

    recorded: dict[str, list[dict[str, Any]]] = {}
    for spec in specs:
        rows: list[dict[str, Any]] = []
        for index in range(options.seeds):
            row = ask(
                options.base_url,
                spec.text,
                1 + index,
                options.max_tokens,
                timeout=options.timeout,
                cache_prompt=options.cache_prompt,
            )
            rows.append(row)
        recorded[spec.label] = rows
        if progress is not None:
            progress(format_progress_line(spec.label, summarize_rows(rows)))

    hardware = collect_hardware(
        no_nvidia_smi=options.no_nvidia_smi,
        gpu_label=options.gpu_label,
        cuda_version=options.cuda_version,
        toolchain=options.toolchain,
    )
    pins = collect_pins(options.repo_root)
    return {
        "schema_version": SCHEMA_VERSION,
        "label": validate_label(options.label),
        "variant": _clean_optional(options.variant),
        "attribution": _clean_optional(options.attribution) or "unverified",
        "verified": options.verified,
        "notes": _clean_optional(options.notes),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_url": options.base_url,
        "suite": options.suite,
        "contexts": list(options.contexts) if options.suite == "contexts" else [],
        "skipped_contexts": skipped_contexts,
        "seeds": options.seeds,
        "max_tokens": options.max_tokens,
        "sampling": {
            "temperature": SAMPLING["temperature"],
            "top_p": SAMPLING["top_p"],
            "top_k": SAMPLING["top_k"],
            "cache_prompt": options.cache_prompt,
        },
        "hardware": hardware.to_dict(),
        "pins": pins,
        "prompts": recorded,
    }


def _positive_int(value: str) -> int:
    """Parse a positive integer for argparse.

    Args:
        value: Command-line value.

    Returns:
        Positive integer.

    Raises:
        argparse.ArgumentTypeError: If the value is not a positive integer.
    """
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return number


def _port_number(value: str) -> int:
    """Parse a TCP port for argparse.

    Args:
        value: Command-line value.

    Returns:
        Port number between 1 and 65535.

    Raises:
        argparse.ArgumentTypeError: If the port is invalid.
    """
    number = _positive_int(value)
    if number > 65535:
        raise argparse.ArgumentTypeError(f"port must be between 1 and 65535, got {number}")
    return number


def _positive_float(value: str) -> float:
    """Parse a positive float for argparse.

    Args:
        value: Command-line value.

    Returns:
        Positive finite float.

    Raises:
        argparse.ArgumentTypeError: If the value is not a positive number.
    """
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {value!r}")
    return number


def _contexts_arg(value: str) -> tuple[int, ...]:
    """Parse context sizes for argparse.

    Args:
        value: Comma-separated context sizes.

    Returns:
        Tuple of unique positive context sizes.

    Raises:
        argparse.ArgumentTypeError: If parsing fails.
    """
    try:
        return parse_contexts(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser.

    Returns:
        Configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="bench.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "label",
        nargs="+",
        help="result label to record, or labels to compare with --compare",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="compare recorded results and print Markdown tables",
    )
    parser.add_argument(
        "--port",
        type=_port_number,
        default=DEFAULT_PORT,
        help="llama-server port used when --base-url is omitted (default: %(default)s)",
    )
    parser.add_argument(
        "--base-url",
        "--url",
        dest="base_url",
        default=None,
        metavar="URL",
        help="llama-server base URL (default: http://127.0.0.1:<port>)",
    )
    parser.add_argument(
        "--seeds",
        type=_positive_int,
        default=DEFAULT_SEEDS,
        help="answers per prompt (default: %(default)s)",
    )
    parser.add_argument(
        "--max-tokens",
        type=_positive_int,
        default=DEFAULT_MAX_TOKENS,
        help="maximum generated tokens per answer (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=REQUEST_TIMEOUT,
        help="request timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--suite",
        choices=("contexts", "fixed"),
        default="contexts",
        help="prompt suite to run (default: %(default)s)",
    )
    parser.add_argument(
        "--contexts",
        type=_contexts_arg,
        default=None,
        metavar="N,N,...",
        help="comma-separated context sizes for the contexts suite (default: 32768,131072,262144)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="directory for result JSON files (default: <repo>/bench/results)",
    )
    parser.add_argument("--variant", default=None, help="variant label such as stock or patched")
    parser.add_argument("--notes", default=None, help="free-form provenance notes")
    parser.add_argument("--cuda-version", default=None, help="CUDA version metadata override")
    parser.add_argument("--toolchain", default=None, help="toolchain metadata override")
    parser.add_argument(
        "--attribution",
        default="unverified",
        help="provenance label such as author-reported, community or unverified "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--verified",
        action="store_true",
        help="mark the result as verified by the repository maintainers",
    )
    parser.add_argument(
        "--no-nvidia-smi",
        action="store_true",
        help="skip nvidia-smi GPU and VRAM detection",
    )
    parser.add_argument("--gpu-label", default=None, help="override the detected GPU name")
    parser.add_argument(
        "--llama-source-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="llama.cpp checkout root for the fixed long-context prompt",
    )
    parser.add_argument(
        "--cache-prompt",
        action="store_true",
        help="allow llama-server prompt cache reuse (default: disabled for clean prefill timings)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark or comparison command-line interface.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return _dispatch(args, parser)
    except BenchError as exc:
        emit(f"error: {exc}", error=True)
        return 1


def _dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Dispatch parsed command-line arguments to record or compare mode.

    Args:
        args: Parsed arguments.
        parser: Parser used to report usage errors.

    Returns:
        Process exit code.

    Raises:
        BenchError: If validation or execution fails.
    """
    output_dir = resolve_output_dir(args.output_dir)
    labels = cast("list[str]", args.label)
    if args.compare:
        emit(compare(labels, output_dir))
        return 0
    if len(labels) != 1:
        parser.error("exactly one label is required unless --compare is used")
    if args.suite == "fixed" and args.contexts is not None:
        parser.error("--contexts is only valid with --suite contexts")
    label = validate_label(labels[0])
    base_url = resolve_base_url(cast("int", args.port), cast("str | None", args.base_url))
    contexts = (
        cast("tuple[int, ...]", args.contexts) if args.contexts is not None else DEFAULT_CONTEXTS
    )
    options = RunOptions(
        label=label,
        variant=cast("str | None", args.variant),
        base_url=base_url,
        suite=cast("str", args.suite),
        contexts=contexts,
        seeds=cast("int", args.seeds),
        max_tokens=cast("int", args.max_tokens),
        timeout=cast("float", args.timeout),
        cache_prompt=bool(args.cache_prompt),
        notes=cast("str | None", args.notes),
        cuda_version=cast("str | None", args.cuda_version),
        toolchain=cast("str | None", args.toolchain),
        attribution=cast("str", args.attribution),
        verified=bool(args.verified),
        no_nvidia_smi=bool(args.no_nvidia_smi),
        gpu_label=cast("str | None", args.gpu_label),
        llama_source_dir=cast("Path | None", args.llama_source_dir),
    )
    record = run_benchmark(options, progress=emit)
    path = write_result(record, output_dir, label)
    totals = summarize_run(record)
    emit(
        format_progress_line(
            "all",
            PromptSummary(
                decode_tps=totals.get("decode_tps"),
                prefill_tps=totals.get("prefill_tps"),
                draft_acceptance_pct=totals.get("draft_acceptance_pct"),
            ),
        )
    )
    emit(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
