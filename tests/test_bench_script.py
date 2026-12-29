"""Tests for the standalone benchmark helper in ``scripts/bench.py``."""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import logging
import subprocess
import sys
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = REPO_ROOT / "scripts" / "bench.py"


def _load_bench() -> Any:
    spec = importlib.util.spec_from_file_location("bench_script_under_test", BENCH_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench: Any = _load_bench()


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


def _completed(
    stdout: str = "",
    *,
    returncode: int = 0,
    stderr: str = "",
    args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args if args is not None else ["command"],
        returncode,
        stdout,
        stderr,
    )


def _http_error(
    url: str = "http://127.0.0.1:8080/v1/chat/completions",
    code: int = 400,
    reason: str = "Bad Request",
    body: bytes = b"",
    fp: Any = None,
) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url,
        code,
        reason,
        Message(),
        io.BytesIO(body) if fp is None else fp,
    )


def _row(
    *,
    predicted_n: int = 100,
    predicted_ms: float = 1000.0,
    prompt_n: int = 1000,
    prompt_ms: float = 500.0,
    draft_n: int = 0,
    draft_n_accepted: int = 0,
) -> dict[str, Any]:
    return bench.parse_timings(
        {
            "predicted_n": predicted_n,
            "predicted_ms": predicted_ms,
            "prompt_n": prompt_n,
            "prompt_ms": prompt_ms,
            "draft_n": draft_n,
            "draft_n_accepted": draft_n_accepted,
        }
    )


def _result(
    label: str,
    *,
    variant: str,
    gpu: str = "NVIDIA GeForce RTX 4090",
    vram_used: int = 18000,
    rows: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "label": label,
        "variant": variant,
        "attribution": "author-reported",
        "verified": False,
        "notes": "unit test",
        "timestamp": "2026-12-29T12:00:00+00:00",
        "base_url": "http://127.0.0.1:8080",
        "suite": "contexts",
        "contexts": [32768, 131072, 262144],
        "skipped_contexts": [],
        "seeds": 1,
        "max_tokens": 700,
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "cache_prompt": False,
        },
        "hardware": {
            "gpu_name": gpu,
            "vram_total_mib": 24564,
            "vram_used_mib": vram_used,
            "driver_version": "580.65.06",
            "compute_capability": "8.9",
            "cuda_version": "13.5",
            "toolchain": "GCC 15, CUDA 13.5",
            "platform": "Linux-6.12",
            "machine": "x86_64",
            "nvidia_smi": True,
        },
        "pins": {
            "llama_cpp": {
                "repository": "https://github.com/ggml-org/llama.cpp",
                "commit": "e922afc6eaafefa3aafe1ef5a806643171b46841",
            },
            "glimmer_turbo": {
                "repository": "https://github.com/NevermindNilas/glimmer-turbo",
                "commit": "d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98",
            },
            "repository_commit": "0ef3a8a7759adbbff836af9d10ed819409e3d3a4",
            "patches": [
                {
                    "path": "patches/glimmer-turbo/glimmer-turbo.patch",
                    "sha256": "44e515ba5d12dcc0ed7a096b39c8ca808718eb39109d488a5ef75f062e02424e",
                    "purpose": "core",
                }
            ],
        },
        "prompts": rows if rows is not None else {"short": [_row()]},
    }


def test_script_has_pep723_metadata() -> None:
    text = BENCH_PATH.read_text(encoding="utf-8")
    assert text.startswith(
        "#!/usr/bin/env python3\n"
        "# /// script\n"
        '# requires-python = ">=3.13"\n'
        "# dependencies = []\n"
        "# ///\n"
    )
    assert "import requests" not in text


def test_fixed_prompts_preserve_original_text_and_skip_missing_source(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="bench")
    specs = bench.build_fixed_prompts(tmp_path)
    assert [spec.label for spec in specs] == [
        "write code",
        "edit code",
        "explain code",
        "math",
        "json",
        "shell",
        "prose",
        "advice",
    ]
    prompts = {spec.label: spec.text for spec in specs}
    assert prompts["write code"] == (
        "Write a Python class for an LRU cache with a time-to-live per entry, thread safe, "
        "with type hints and a few unit tests."
    )
    assert prompts["edit code"].startswith(
        "Rewrite this file so that invalid input raises ValueError and days ('d') are supported."
    )
    assert "class Timer:" in prompts["edit code"]
    assert prompts["explain code"].startswith(
        "Explain step by step what can go wrong in this code and how you would test it."
    )
    assert prompts["math"].startswith("A tank has two inlets")
    assert prompts["json"].startswith("Return only JSON:")
    assert prompts["shell"].startswith("Write a bash script")
    assert prompts["prose"].startswith("Write a short story")
    assert prompts["advice"].startswith("What should I consider")
    assert "long context" in caplog.text


def test_fixed_prompts_read_llama_source_when_present(tmp_path: Path) -> None:
    source = tmp_path / "llama.cpp" / "src" / "llama-kv-cache.cpp"
    source.parent.mkdir(parents=True)
    source_text = "int find_slot() { return 1; }\n" + ("a" * 90000) + "EXTRA"
    source.write_text(source_text, encoding="utf-8")
    specs = bench.build_fixed_prompts(tmp_path)
    assert specs[-1].label == "long context"
    long_prompt = specs[-1].text
    assert "int find_slot() { return 1; }" in long_prompt
    assert "Describe how find_slot chooses cells" in long_prompt
    assert source_text[:90000] in long_prompt
    assert "EXTRA" not in long_prompt


def test_fixed_prompts_read_managed_glimmer_checkout(tmp_path: Path) -> None:
    source = tmp_path / ".glimmer" / "work" / "llama.cpp" / "src" / "llama-kv-cache.cpp"
    source.parent.mkdir(parents=True)
    source.write_text("managed checkout find_slot marker\n", encoding="utf-8")
    specs = bench.build_fixed_prompts(tmp_path)
    assert specs[-1].label == "long context"
    assert "managed checkout find_slot marker" in specs[-1].text


def test_fixed_prompts_support_source_root_override(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    override = tmp_path / "custom-llama"
    source = override / "src" / "llama-kv-cache.cpp"
    source.parent.mkdir(parents=True)
    source.write_text("override checkout find_slot marker\n", encoding="utf-8")
    specs = bench.build_fixed_prompts(repo_root, override)
    assert specs[-1].label == "long context"
    assert "override checkout find_slot marker" in specs[-1].text

    missing = tmp_path / "missing-llama"
    fallback = bench.build_fixed_prompts(repo_root, missing)
    assert [spec.label for spec in fallback] == list(bench.FIXED_STATIC_PROMPTS)


def test_context_prompts_are_deterministic_and_sized() -> None:
    first = bench.build_context_prompt(1024, chars_per_token=4.0)
    assert first == bench.build_context_prompt(1024, chars_per_token=4.0)
    assert first.startswith("The following reference document is provided")
    assert first.endswith(bench.CONTEXT_INSTRUCTION)
    assert len(bench.build_context_prompt(4096, chars_per_token=4.0)) > len(first)
    assert bench.build_filler(0) == ""
    assert len(bench.build_filler(500)) == 500
    with pytest.raises(bench.BenchError):
        bench.build_context_prompt(0)
    with pytest.raises(bench.BenchError):
        bench.build_context_prompt(100, chars_per_token=0)
    with pytest.raises(bench.BenchError, match="chars_per_token"):
        bench.build_context_prompt(100, chars_per_token=1.0e9)
    with pytest.raises(bench.BenchError, match="exceeds maximum"):
        bench.build_context_prompt(bench.MAX_CONTEXT_TOKENS + 1)
    with pytest.raises(bench.BenchError, match="exceeds"):
        bench.build_filler(bench.MAX_FILLER_CHARS + 1)


@pytest.mark.parametrize(
    ("tokens", "label"),
    [
        (32768, "32k"),
        (131072, "128k"),
        (262144, "262k"),
        (65536, "64k"),
        (200000, "200000"),
    ],
)
def test_context_label(tokens: int, label: str) -> None:
    assert bench.context_label(tokens) == label


def test_parse_contexts() -> None:
    assert bench.parse_contexts("32768, 131072,262144") == (32768, 131072, 262144)
    assert bench.parse_contexts("1024") == (1024,)
    assert bench.parse_contexts(str(bench.MAX_CONTEXT_TOKENS)) == (bench.MAX_CONTEXT_TOKENS,)
    for bad in ("", "0", "1,2,1", "abc", "1,,2", "-5"):
        with pytest.raises(ValueError, match="context"):
            bench.parse_contexts(bad)
    with pytest.raises(ValueError, match="exceeds maximum"):
        bench.parse_contexts(str(bench.MAX_CONTEXT_TOKENS + 1))


def test_prepare_context_prompts_skips_targets_larger_than_server_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="bench")
    specs = bench.prepare_context_prompts(
        (32768, 131072, 262144),
        max_tokens=700,
        n_ctx=131072,
    )
    assert [spec.label for spec in specs] == ["short", "32k", "128k"]
    assert specs[0].text == bench.SHORT_CONTEXT_PROMPT
    assert specs[1].target_prompt_tokens == 32768 - 700 - bench.CHAT_TEMPLATE_RESERVE_TOKENS
    assert specs[2].target_prompt_tokens == 131072 - 700 - bench.CHAT_TEMPLATE_RESERVE_TOKENS
    assert "skipping 262k context" in caplog.text


def test_prepare_context_prompts_with_262k_server_context_includes_all_defaults() -> None:
    specs = bench.prepare_context_prompts(
        bench.DEFAULT_CONTEXTS,
        max_tokens=700,
        n_ctx=262144,
    )
    assert [spec.label for spec in specs] == ["short", "32k", "128k", "262k"]
    assert specs[-1].target_prompt_tokens == 262144 - 700 - bench.CHAT_TEMPLATE_RESERVE_TOKENS
    assert specs[-1].target_prompt_tokens < 262144


def test_prepare_context_prompts_validates_and_skips_impossible_targets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(bench.BenchError):
        bench.prepare_context_prompts((1024,), max_tokens=0, n_ctx=None)
    with pytest.raises(bench.BenchError):
        bench.prepare_context_prompts((1024, 1024), max_tokens=100, n_ctx=None)
    with pytest.raises(bench.BenchError, match="exceeds maximum"):
        bench.prepare_context_prompts((bench.MAX_CONTEXT_TOKENS + 1,), max_tokens=100, n_ctx=None)
    with pytest.raises(bench.BenchError, match="chars_per_token"):
        bench.prepare_context_prompts((1024,), max_tokens=100, n_ctx=None, chars_per_token=0.0)
    caplog.set_level(logging.WARNING, logger="bench")
    skipped: list[dict[str, Any]] = []
    specs = bench.prepare_context_prompts((1024,), max_tokens=1024, n_ctx=None, skipped=skipped)
    assert [spec.label for spec in specs] == ["short"]
    assert "leaves no room" in caplog.text
    assert skipped == [
        {
            "label": "1k",
            "context_tokens": 1024,
            "reason": "max_tokens=1024 leaves no room for a prompt",
        }
    ]


def test_prepare_context_prompts_skips_when_measured_fit_stays_over_budget(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="bench")
    skipped: list[dict[str, Any]] = []
    specs = bench.prepare_context_prompts(
        (4096,),
        max_tokens=100,
        n_ctx=262144,
        tokenize=lambda _: 5000,
        chars_per_token=3.5,
        skipped=skipped,
    )
    assert [spec.label for spec in specs] == ["short"]
    assert len(skipped) == 1
    assert skipped[0]["label"] == "4k"
    assert "measured 5000 tokens exceeds target" in skipped[0]["reason"]
    assert "skipping 4k context" in caplog.text


def test_calibrate_and_fit_context_prompt() -> None:
    assert bench.calibrate_chars_per_token(lambda text: len(text) // 4) == pytest.approx(4.0)
    assert bench.calibrate_chars_per_token(None) == bench.DEFAULT_CHARS_PER_TOKEN
    assert bench.calibrate_chars_per_token(lambda _: None) == bench.DEFAULT_CHARS_PER_TOKEN
    assert bench.calibrate_chars_per_token(lambda _: 1) == bench.DEFAULT_CHARS_PER_TOKEN
    assert (
        bench.calibrate_chars_per_token(lambda text: len(text) * 10)
        == bench.DEFAULT_CHARS_PER_TOKEN
    )
    calls: list[str] = []

    def fake_tokenize(text: str) -> int:
        calls.append(text)
        return len(text) // 3

    text, count = bench.fit_context_prompt(2000, 4.0, tokenize=fake_tokenize)
    assert text
    assert count is not None
    assert count <= 2000
    assert 1 < len(calls) <= 3
    unmeasured_text, unmeasured_count = bench.fit_context_prompt(2000, 4.0)
    assert unmeasured_text
    assert unmeasured_count is None

    # With no ratio rounds left, the final truncation pass must still fit.
    truncated_text, truncated_count = bench.fit_context_prompt(
        1000,
        4.0,
        tokenize=lambda text: len(text) // 2,
        max_rounds=1,
    )
    assert truncated_text.endswith(bench.CONTEXT_INSTRUCTION)
    assert truncated_count is not None
    assert truncated_count <= 1000


def test_parse_timings_computes_speeds_acceptance_and_steps() -> None:
    row = bench.parse_timings(
        {
            "predicted_n": 700,
            "predicted_ms": 3500.0,
            "prompt_n": 32000,
            "prompt_ms": 20000.0,
            "draft_n": 400,
            "draft_n_accepted": 300,
            "cache_n": 1234,
        }
    )
    assert row["predicted_n"] == 700
    assert row["prompt_n"] == 32000
    assert row["draft_n"] == 400
    assert row["draft_n_accepted"] == 300
    assert row["cache_n"] == 1234
    assert row["tokens"] == 700
    assert row["prompt_tokens"] == 32000
    assert row["steps"] == 400
    assert row["decode_tokens_per_second"] == pytest.approx(200.0)
    assert row["prefill_tokens_per_second"] == pytest.approx(1600.0)
    assert row["draft_acceptance"] == pytest.approx(0.75)
    assert row["draft_acceptance_pct"] == pytest.approx(75.0)


def test_parse_timings_without_drafter_and_zero_durations() -> None:
    row = bench.parse_timings(
        {"predicted_n": 100, "predicted_ms": 1000.0, "prompt_n": 10, "prompt_ms": 5.0}
    )
    assert row["draft_n"] == 0
    assert row["draft_n_accepted"] == 0
    assert row["cache_n"] == 0
    assert row["draft_acceptance"] is None
    assert row["draft_acceptance_pct"] is None
    assert row["steps"] == 100
    zero = bench.parse_timings(
        {"predicted_n": 10, "predicted_ms": 0.0, "prompt_n": 5, "prompt_ms": 0.0}
    )
    assert zero["decode_tokens_per_second"] is None
    assert zero["prefill_tokens_per_second"] is None
    with pytest.raises(bench.BenchError):
        bench.parse_timings({"predicted_n": 10})
    with pytest.raises(bench.BenchError):
        bench.parse_timings(
            {"predicted_n": 10, "predicted_ms": "bad", "prompt_n": 1, "prompt_ms": 1}
        )


def test_ask_posts_request_and_parses_timings(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_open(request: Any, *, timeout: float = 0) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["data"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "timings": {
                    "predicted_n": 10,
                    "predicted_ms": 500.0,
                    "prompt_n": 100,
                    "prompt_ms": 1000.0,
                    "draft_n": 4,
                    "draft_n_accepted": 2,
                    "cache_n": 7,
                },
                "choices": [{"finish_reason": "length"}],
            }
        )

    monkeypatch.setattr(bench, "_open_url", fake_open)
    row = bench.ask(
        "http://127.0.0.1:8080",
        "hello",
        2,
        10,
        timeout=5.0,
        cache_prompt=False,
    )
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["data"]["messages"] == [{"role": "user", "content": "hello"}]
    assert captured["data"]["seed"] == 2
    assert captured["data"]["max_tokens"] == 10
    assert captured["data"]["temperature"] == 1.0
    assert captured["data"]["top_p"] == 0.95
    assert captured["data"]["top_k"] == 64
    assert captured["data"]["cache_prompt"] is False
    assert captured["timeout"] == 5.0
    assert row["decode_tokens_per_second"] == pytest.approx(20.0)
    assert row["cache_n"] == 7
    assert row["finish_reason"] == "length"


def test_fetch_context_limit_and_tokenize_with_mocked_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[str] = []
    responses: list[dict[str, Any]] = [
        {"default_generation_settings": {"n_ctx": 262144}},
        {"tokens": [1, 2, 3, 4]},
        {"count": 7},
        {"tokens": []},
    ]

    def fake_open(request: Any, *, timeout: float = 0) -> _FakeResponse:
        requests.append(request.full_url)
        return _FakeResponse(responses.pop(0))

    monkeypatch.setattr(bench, "_open_url", fake_open)
    assert bench.fetch_context_limit("http://127.0.0.1:8080", timeout=5.0) == 262144
    assert bench.tokenize_count("http://127.0.0.1:8080", "text", timeout=5.0) == 4
    assert bench.tokenize_count("http://127.0.0.1:8080", "text", timeout=5.0) == 7
    assert bench.tokenize_count("http://127.0.0.1:8080", "text", timeout=5.0) is None
    assert requests == [
        "http://127.0.0.1:8080/props",
        "http://127.0.0.1:8080/tokenize",
        "http://127.0.0.1:8080/tokenize",
        "http://127.0.0.1:8080/tokenize",
    ]


def test_http_transport_and_response_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_open(request: Any, *, timeout: float = 0) -> _FakeResponse:
        raise OSError("server unavailable")

    monkeypatch.setattr(bench, "_open_url", failing_open)
    assert bench.fetch_context_limit("http://127.0.0.1:8080", timeout=1.0) is None
    assert bench.tokenize_count("http://127.0.0.1:8080", "text", timeout=1.0) is None
    with pytest.raises(bench.BenchError, match="failed to reach"):
        bench.ask("http://127.0.0.1:8080", "hello", 1, 10, timeout=1.0)

    class IncompleteResponse:
        def read(self) -> bytes:
            raise http.client.IncompleteRead(b"partial")

        def __enter__(self) -> IncompleteResponse:
            return self

        def __exit__(self, *exc_info: object) -> bool:
            return False

    monkeypatch.setattr(bench, "_open_url", lambda request, *, timeout=0: IncompleteResponse())
    assert bench.fetch_context_limit("http://127.0.0.1:8080", timeout=1.0) is None
    with pytest.raises(bench.BenchError, match="failed to reach"):
        bench.ask("http://127.0.0.1:8080", "hello", 1, 10, timeout=1.0)

    class Response:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *exc_info: object) -> bool:
            return False

    monkeypatch.setattr(bench, "_open_url", lambda request, *, timeout=0: Response(b"\xff\xfe"))
    with pytest.raises(bench.BenchError, match="not valid UTF-8"):
        bench.ask("http://127.0.0.1:8080", "hello", 1, 10, timeout=1.0)

    monkeypatch.setattr(bench, "_open_url", lambda request, *, timeout=0: Response(b"not json"))
    with pytest.raises(bench.BenchError, match="invalid JSON"):
        bench.ask("http://127.0.0.1:8080", "hello", 1, 10, timeout=1.0)


def test_http_error_body_is_propagated_for_400_and_401(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="bench")

    def raise_400(request: Any, *, timeout: float = 0) -> _FakeResponse:
        raise _http_error(
            code=400,
            reason="Bad Request",
            body=json.dumps(
                {"error": {"message": "request exceeds context window: 270000 > 262144"}}
            ).encode("utf-8"),
        )

    monkeypatch.setattr(bench, "_open_url", raise_400)
    with pytest.raises(
        bench.BenchError,
        match=r"HTTP 400 .*request exceeds context window",
    ):
        bench.ask("http://127.0.0.1:8080", "hello", 1, 10, timeout=1.0)

    def raise_401(request: Any, *, timeout: float = 0) -> _FakeResponse:
        raise _http_error(
            code=401,
            reason="Unauthorized",
            body=json.dumps({"error": {"message": "Invalid API key"}}).encode("utf-8"),
        )

    monkeypatch.setattr(bench, "_open_url", raise_401)
    assert bench.fetch_context_limit("http://127.0.0.1:8080", timeout=1.0) is None
    assert "Invalid API key" in caplog.text
    with pytest.raises(bench.BenchError, match=r"HTTP 401 .*Invalid API key"):
        bench.ask("http://127.0.0.1:8080", "hello", 1, 10, timeout=1.0)


def test_http_error_body_read_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    class BoundedBody:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.requested_sizes: list[int] = []

        def read(self, size: int = -1) -> bytes:
            self.requested_sizes.append(size)
            if size < 0:
                return self._data
            return self._data[:size]

        def close(self) -> None:
            pass

    body = BoundedBody(b"x" * (bench.MAX_ERROR_BODY_BYTES + 1000))

    def raise_500(request: Any, *, timeout: float = 0) -> _FakeResponse:
        raise _http_error(code=500, reason="Server Error", fp=body)

    monkeypatch.setattr(bench, "_open_url", raise_500)
    with pytest.raises(bench.BenchError) as exc_info:
        bench.ask("http://127.0.0.1:8080", "hello", 1, 10, timeout=1.0)
    assert body.requested_sizes == [bench.MAX_ERROR_BODY_BYTES]
    message = str(exc_info.value)
    assert "HTTP 500" in message
    assert "x" * bench.MAX_ERROR_DETAIL_CHARS in message
    assert len(message) < bench.MAX_ERROR_DETAIL_CHARS + 200


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:8080/props", True),
        ("http://LOCALHOST.:8080/props", True),
        ("http://127.0.0.1:8080/props", True),
        ("http://127.1.2.3:8080/props", True),
        ("http://[::1]:8080/props", True),
        ("http://192.168.1.5:8080/props", False),
        ("http://gpu.local:8080/props", False),
        ("http://[2001:db8::1]:8080/props", False),
        ("http://[bad", False),
    ],
)
def test_is_loopback_url(url: str, expected: bool) -> None:
    assert bench.is_loopback_url(url) is expected


def test_loopback_requests_bypass_environment_proxies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = bench.urllib.request.Request("http://127.0.0.1:8080/props")
    captured: dict[str, Any] = {}

    class FakeOpener:
        def open(self, request: Any, timeout: float = 0) -> Any:
            captured["request"] = request
            captured["timeout"] = timeout
            return "opened"

    def fake_build_opener(*handlers: Any) -> FakeOpener:
        captured["handlers"] = handlers
        return FakeOpener()

    def fail_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("urlopen must not be used for loopback URLs")

    monkeypatch.setattr(bench.urllib.request, "build_opener", fake_build_opener)
    monkeypatch.setattr(bench.urllib.request, "urlopen", fail_urlopen)
    assert bench._open_url(request, timeout=5.0) == "opened"
    handlers = captured["handlers"]
    assert len(handlers) == 1
    assert isinstance(handlers[0], bench.urllib.request.ProxyHandler)
    assert handlers[0].proxies == {}
    assert captured["timeout"] == 5.0


def test_remote_requests_use_default_urlopen(monkeypatch: pytest.MonkeyPatch) -> None:
    request = bench.urllib.request.Request("http://gpu.local:8080/props")

    def fail_build_opener(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("remote URLs should use the default opener")

    def fake_urlopen(request: Any, timeout: float = 0) -> Any:
        return ("opened", request.full_url, timeout)

    monkeypatch.setattr(bench.urllib.request, "build_opener", fail_build_opener)
    monkeypatch.setattr(bench.urllib.request, "urlopen", fake_urlopen)
    assert bench._open_url(request, timeout=5.0) == (
        "opened",
        "http://gpu.local:8080/props",
        5.0,
    )


def test_ask_uses_proxy_free_opener_for_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeOpener:
        def open(self, request: Any, timeout: float = 0) -> _FakeResponse:
            captured["timeout"] = timeout
            return _FakeResponse(
                {
                    "timings": {
                        "predicted_n": 10,
                        "predicted_ms": 500.0,
                        "prompt_n": 100,
                        "prompt_ms": 1000.0,
                    }
                }
            )

    def fake_build_opener(*handlers: Any) -> FakeOpener:
        captured["handlers"] = handlers
        return FakeOpener()

    def fail_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("urlopen must not be used for loopback URLs")

    monkeypatch.setattr(bench.urllib.request, "build_opener", fake_build_opener)
    monkeypatch.setattr(bench.urllib.request, "urlopen", fail_urlopen)
    row = bench.ask("http://127.0.0.1:8080", "hello", 1, 10, timeout=5.0)
    assert row["predicted_n"] == 10
    assert captured["timeout"] == 5.0
    assert isinstance(captured["handlers"][0], bench.urllib.request.ProxyHandler)
    assert captured["handlers"][0].proxies == {}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://127.0.0.1:8080/", "http://127.0.0.1:8080"),
        ("https://gpu-box:8443/v1/", "https://gpu-box:8443"),
        ("http://192.168.1.5:8080", "http://192.168.1.5:8080"),
        ("http://[::1]:8080/", "http://[::1]:8080"),
    ],
)
def test_normalize_base_url(raw: str, expected: str) -> None:
    assert bench.normalize_base_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "ftp://host",
        "http://",
        "http://user:pass@host",
        "http://host?x=1",
        "http://host/#frag",
        "http://host:99999",
        "http://bad host",
    ],
)
def test_normalize_base_url_rejects_invalid_urls(raw: str) -> None:
    with pytest.raises(bench.BenchError):
        bench.normalize_base_url(raw)


def test_resolve_base_url_and_labels() -> None:
    assert bench.resolve_base_url(8080, None) == "http://127.0.0.1:8080"
    assert bench.resolve_base_url(9000, "http://gpu.local:8080/v1") == "http://gpu.local:8080"
    with pytest.raises(bench.BenchError):
        bench.resolve_base_url(0, None)
    with pytest.raises(bench.BenchError):
        bench.resolve_base_url(70000, None)
    assert bench.validate_label("stock-4090") == "stock-4090"
    for bad in ("", "../x", "a/b", "a\\b", ".hidden", "a b"):
        with pytest.raises(bench.BenchError):
            bench.validate_label(bad)


def test_parse_gpu_csv_handles_windows_newlines_and_optional_compute_cap() -> None:
    snapshot = bench.parse_gpu_csv("NVIDIA GeForce RTX 4090, 24564, 18234, 580.65.06, 8.9\r\n")
    assert snapshot == bench.GpuSnapshot(
        name="NVIDIA GeForce RTX 4090",
        vram_total_mib=24564,
        vram_used_mib=18234,
        driver_version="580.65.06",
        compute_capability="8.9",
    )
    fallback = bench.parse_gpu_csv(
        "NVIDIA GeForce RTX 3090, 24576, 19000, 570.86.16\r\n",
        has_compute_cap=False,
    )
    assert fallback is not None
    assert fallback.name == "NVIDIA GeForce RTX 3090"
    assert fallback.compute_capability is None
    assert bench.parse_gpu_csv("") is None
    assert bench.parse_gpu_csv(" , , , , \n") is None
    assert bench.parse_gpu_csv("N/A, N/A, N/A, N/A, N/A\n") is None
    partial = bench.parse_gpu_csv("N/A, N/A, 18000, N/A, [N/A]\n")
    assert partial == bench.GpuSnapshot(
        name=None,
        vram_total_mib=None,
        vram_used_mib=18000,
        driver_version=None,
        compute_capability=None,
    )


def test_query_gpu_snapshot_falls_back_without_compute_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(tuple(args))
        if "compute_cap" in args[1]:
            return _completed("", returncode=1, stderr="invalid query")
        return _completed("NVIDIA GeForce RTX 4090, 24564, 18000, 580.65.06\n", args=args)

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    snapshot = bench.query_gpu_snapshot()
    assert snapshot is not None
    assert snapshot.name == "NVIDIA GeForce RTX 4090"
    assert snapshot.vram_used_mib == 18000
    assert snapshot.compute_capability is None
    assert len(calls) == 2


def test_query_gpu_snapshot_handles_missing_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    assert bench.query_gpu_snapshot() is None


def test_query_gpu_snapshot_rejects_rows_with_only_na_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(tuple(args))
        return _completed("N/A, N/A, N/A, N/A, N/A\n", args=args)

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    assert bench.query_gpu_snapshot() is None
    assert len(calls) == 2


def test_collect_hardware_uses_overrides_and_detected_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def fake_query() -> Any:
        nonlocal called
        called = True
        return bench.GpuSnapshot("Detected GPU", 24564, 17000, "580.65.06", "8.9")

    monkeypatch.setattr(bench, "query_gpu_snapshot", fake_query)
    detected = bench.collect_hardware(cuda_version="13.5", toolchain="CUDA 13.5, GCC 15")
    assert called is True
    assert detected.gpu_name == "Detected GPU"
    assert detected.vram_used_mib == 17000
    assert detected.compute_capability == "8.9"
    assert detected.to_dict()["cuda_version"] == "13.5"
    assert detected.to_dict()["nvidia_smi"] is True

    called = False
    overridden = bench.collect_hardware(
        no_nvidia_smi=True,
        gpu_label="RTX 4090",
        cuda_version="13.5",
        toolchain="CUDA 13.5, GCC 15",
    )
    assert called is False
    assert overridden.gpu_name == "RTX 4090"
    assert overridden.vram_used_mib is None
    assert overridden.nvidia_smi is False

    monkeypatch.setattr(
        bench,
        "query_gpu_snapshot",
        lambda: bench.GpuSnapshot(None, None, None, None, None),
    )
    unusable = bench.collect_hardware()
    assert unusable.nvidia_smi is False
    assert unusable.gpu_name is None


def test_collect_pins_reads_manifests_and_git_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "versions.json").write_text(
        json.dumps(
            {
                "llama_cpp": {"repository": "https://example.com/llama", "commit": "llama-sha"},
                "glimmer_turbo": {
                    "repository": "https://example.com/glimmer",
                    "commit": "glimmer-sha",
                },
            }
        ),
        encoding="utf-8",
    )
    patches_dir = tmp_path / "patches"
    patches_dir.mkdir()
    (patches_dir / "series.json").write_text(
        json.dumps(
            {
                "patches": [
                    {
                        "path": "patches/glimmer-turbo/one.patch",
                        "sha256": "a" * 64,
                        "purpose": "first patch",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert tuple(args) == ("git", "rev-parse", "HEAD")
        assert kwargs["cwd"] == tmp_path
        return _completed("deadbeef\n", args=args)

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    pins = bench.collect_pins(tmp_path)
    assert pins["llama_cpp"] == {
        "repository": "https://example.com/llama",
        "commit": "llama-sha",
    }
    assert pins["glimmer_turbo"] == {
        "repository": "https://example.com/glimmer",
        "commit": "glimmer-sha",
    }
    assert pins["repository_commit"] == "deadbeef"
    assert pins["patches"] == [
        {
            "path": "patches/glimmer-turbo/one.patch",
            "sha256": "a" * 64,
            "purpose": "first patch",
        }
    ]


def test_collect_pins_handles_missing_manifests_and_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bench, "run_command", lambda *args, **kwargs: None)
    pins = bench.collect_pins(tmp_path)
    assert pins["llama_cpp"] == {"repository": None, "commit": None}
    assert pins["glimmer_turbo"] == {"repository": None, "commit": None}
    assert pins["repository_commit"] is None
    assert pins["patches"] == []


def test_summarize_rows_handles_legacy_rows_and_empty_input() -> None:
    summary = bench.summarize_rows(
        [
            {
                "tokens": 100,
                "ms": 1000.0,
                "steps": 100,
                "prompt_tokens": 200,
                "prompt_ms": 200.0,
            }
        ]
    )
    assert summary.decode_tps == pytest.approx(100.0)
    assert summary.prefill_tps == pytest.approx(1000.0)
    assert summary.draft_acceptance_pct is None
    empty = bench.summarize_rows([])
    assert empty.decode_tps is None
    assert empty.prefill_tps is None
    assert empty.draft_acceptance_pct is None


def test_write_and_load_result_create_output_directory(tmp_path: Path) -> None:
    output_dir = tmp_path / "bench" / "results"
    record = {"label": "stock", "prompts": {"short": []}}
    path = bench.write_result(record, output_dir, "stock")
    assert path == output_dir / "stock.json"
    assert path.read_text(encoding="utf-8").endswith("\n")
    assert not list(output_dir.glob(".*.tmp"))
    assert bench.load_result(output_dir, "stock") == record
    assert bench.resolve_output_dir(None, tmp_path) == tmp_path / "bench" / "results"
    assert bench.resolve_output_dir(tmp_path / "other", tmp_path) == tmp_path / "other"
    with pytest.raises(bench.BenchError):
        bench.write_result(record, output_dir, "../escape")
    with pytest.raises(bench.BenchError, match="not found"):
        bench.load_result(output_dir, "missing")


def test_write_result_reports_unwritable_output_directory(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(bench.BenchError, match="could not prepare result file"):
        bench.write_result({"label": "stock"}, blocker / "results", "stock")


def test_write_result_cleans_temp_file_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_replace(self: Path, target: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(bench.BenchError, match="could not write result file"):
        bench.write_result({"label": "stock"}, tmp_path, "stock")
    assert not (tmp_path / "stock.json").exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_format_comparison_renders_metadata_prompt_metrics_and_totals() -> None:
    stock = _result(
        "stock",
        variant="stock",
        vram_used=18000,
        rows={"short": [_row(predicted_n=100, predicted_ms=1000.0)]},
    )
    patched = _result(
        "patched",
        variant="patched",
        vram_used=17000,
        rows={
            "short": [
                _row(
                    predicted_n=200,
                    predicted_ms=1000.0,
                    prompt_n=1000,
                    prompt_ms=400.0,
                    draft_n=100,
                    draft_n_accepted=75,
                )
            ]
        },
    )
    markdown = bench.format_comparison([("stock", stock), ("patched", patched)])
    assert "| metadata | stock | patched |" in markdown
    assert "| base URL | http://127.0.0.1:8080 | http://127.0.0.1:8080 |" in markdown
    assert "| GPU | NVIDIA GeForce RTX 4090 | NVIDIA GeForce RTX 4090 |" in markdown
    assert "| VRAM used (MiB) | 18000 | 17000 |" in markdown
    assert "| CUDA version | 13.5 | 13.5 |" in markdown
    assert "| toolchain | GCC 15, CUDA 13.5 | GCC 15, CUDA 13.5 |" in markdown
    assert "| platform | Linux-6.12 | Linux-6.12 |" in markdown
    assert "| machine | x86_64 | x86_64 |" in markdown
    assert "| nvidia-smi | yes | yes |" in markdown
    assert "| llama.cpp commit | e922afc6eaafefa3aafe1ef5a806643171b46841 |" in markdown
    assert "glimmer-turbo.patch@44e515ba" in markdown
    assert "| suite | contexts | contexts |" in markdown
    assert "| contexts | 32768, 131072, 262144 | 32768, 131072, 262144 |" in markdown
    assert "| skipped contexts | none | none |" in markdown
    assert "| cache prompt | no | no |" in markdown
    assert "| seeds | 1 | 1 |" in markdown
    assert "| max tokens | 700 | 700 |" in markdown
    assert "| attribution | author-reported | author-reported |" in markdown
    assert "| verified | no | no |" in markdown
    assert "| short | decode tok/s | 100 | 200 |" in markdown
    assert "| short | prefill tok/s | 2000 | 2500 |" in markdown
    assert "| short | draft acceptance | n/a | 75.0% |" in markdown
    assert "| all tokens / all time (tok/s) | 100 | 200 |" in markdown
    assert "| median answer (tok/s) | 100 | 200 |" in markdown
    assert "| all prompt tokens / all time (tok/s) | 2000 | 2500 |" in markdown
    assert "| tokens per step | 1.00 | 1.60 |" in markdown
    assert "| milliseconds per step | 10.0 | 8.0 |" in markdown
    assert "| draft acceptance | n/a | 75.0% |" in markdown


def test_format_comparison_shows_skipped_context_details() -> None:
    run = _result("stock", variant="stock")
    run["skipped_contexts"] = [
        {
            "label": "262k",
            "context_tokens": 262144,
            "reason": "requested 262144 tokens exceeds server context 131072",
        }
    ]
    markdown = bench.format_comparison([("stock", run)])
    assert (
        "| skipped contexts | 262k (requested 262144 tokens exceeds server context 131072) |"
        in markdown
    )


def test_format_comparison_handles_legacy_missing_prompts_and_missing_fields() -> None:
    legacy = {
        "seeds": 2,
        "max_tokens": 700,
        "prompts": {
            "write code": [
                {
                    "tokens": 700,
                    "ms": 7000.0,
                    "steps": 200,
                    "prompt_tokens": 35,
                    "prompt_ms": 100.0,
                }
            ],
            "long context": [
                {
                    "tokens": 500,
                    "ms": 2500.0,
                    "steps": 100,
                    "prompt_tokens": 90000,
                    "prompt_ms": 60000.0,
                }
            ],
        },
    }
    modern = _result(
        "patched",
        variant="patched",
        rows={"short": [_row(predicted_n=200, predicted_ms=1000.0)]},
    )
    markdown = bench.format_comparison([("legacy", legacy), ("patched", modern)])
    assert "| metadata | legacy | patched |" in markdown
    assert "| attribution | unverified | author-reported |" in markdown
    assert "| base URL | n/a | http://127.0.0.1:8080 |" in markdown
    assert "| suite | n/a | contexts |" in markdown
    assert "| contexts | n/a | 32768, 131072, 262144 |" in markdown
    assert "| skipped contexts | n/a | none |" in markdown
    assert "| cache prompt | n/a | no |" in markdown
    assert "| platform | n/a | Linux-6.12 |" in markdown
    assert "| machine | n/a | x86_64 |" in markdown
    assert "| nvidia-smi | n/a | yes |" in markdown
    assert "| GPU | n/a | NVIDIA GeForce RTX 4090 |" in markdown
    assert "| long context | decode tok/s | 200 | n/a |" in markdown
    assert "| long context | prefill tok/s | 1500 | n/a |" in markdown
    assert "| long context | draft acceptance | n/a | n/a |" in markdown
    assert "| write code | decode tok/s | 100 | n/a |" in markdown
    assert "| write code | prefill tok/s | 350 | n/a |" in markdown
    assert "| short | decode tok/s | n/a | 200 |" in markdown


def test_compare_reports_missing_result_file(tmp_path: Path) -> None:
    with pytest.raises(bench.BenchError, match="not found"):
        bench.compare(["stock"], tmp_path)


def test_build_parser_defaults_and_options() -> None:
    parser = bench.build_parser()
    default_args = parser.parse_args(["stock"])
    assert default_args.label == ["stock"]
    assert default_args.compare is False
    assert default_args.port == 8080
    assert default_args.base_url is None
    assert default_args.seeds == 3
    assert default_args.max_tokens == 700
    assert default_args.suite == "contexts"
    assert default_args.contexts is None
    assert default_args.output_dir is None
    assert default_args.attribution == "unverified"
    assert default_args.verified is False
    assert default_args.no_nvidia_smi is False
    assert default_args.cache_prompt is False

    compare_args = parser.parse_args(["--compare", "stock", "patched"])
    assert compare_args.compare is True
    assert compare_args.label == ["stock", "patched"]

    custom = parser.parse_args(
        [
            "patched",
            "--base-url",
            "http://127.0.0.1:8081/v1/",
            "--contexts",
            "32768,131072",
            "--max-tokens",
            "512",
            "--seeds",
            "1",
            "--variant",
            "patched",
            "--notes",
            "smoke",
            "--cuda-version",
            "13.5",
            "--toolchain",
            "GCC 15",
            "--attribution",
            "author-reported",
            "--verified",
            "--no-nvidia-smi",
            "--gpu-label",
            "RTX 4090",
            "--llama-source-dir",
            "custom-llama",
            "--cache-prompt",
        ]
    )
    assert custom.base_url == "http://127.0.0.1:8081/v1/"
    assert custom.contexts == (32768, 131072)
    assert custom.max_tokens == 512
    assert custom.seeds == 1
    assert custom.variant == "patched"
    assert custom.notes == "smoke"
    assert custom.cuda_version == "13.5"
    assert custom.toolchain == "GCC 15"
    assert custom.attribution == "author-reported"
    assert custom.verified is True
    assert custom.no_nvidia_smi is True
    assert custom.gpu_label == "RTX 4090"
    assert custom.llama_source_dir == Path("custom-llama")
    assert custom.cache_prompt is True


@pytest.mark.parametrize(
    "argv",
    [
        ["stock", "--contexts", "0"],
        ["stock", "--seeds", "0"],
        ["stock", "--max-tokens", "0"],
        ["stock", "--timeout", "0"],
        ["stock", "--port", "70000"],
        ["stock", "--suite", "nope"],
        ["stock", "--contexts", "1024,1024"],
        ["stock", "--contexts", str(bench.MAX_CONTEXT_TOKENS + 1)],
    ],
)
def test_parser_rejects_invalid_options(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    parser = bench.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(argv)
    assert "error:" in capsys.readouterr().err


def test_main_records_and_compares_results_with_mocked_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_ask(
        base_url: str,
        text: str,
        seed: int,
        max_tokens: int,
        *,
        timeout: float = 0,
        cache_prompt: bool = False,
    ) -> dict[str, Any]:
        calls.append(
            {
                "base_url": base_url,
                "text_length": len(text),
                "seed": seed,
                "max_tokens": max_tokens,
                "timeout": timeout,
                "cache_prompt": cache_prompt,
            }
        )
        return bench.parse_timings(
            {
                "predicted_n": 100,
                "predicted_ms": 1000.0,
                "prompt_n": 100,
                "prompt_ms": 100.0,
                "draft_n": 10,
                "draft_n_accepted": 5,
            }
        )

    pins = {
        "llama_cpp": {"repository": "r", "commit": "llama-sha"},
        "glimmer_turbo": {"repository": "r", "commit": "glimmer-sha"},
        "repository_commit": "repo-sha",
        "patches": [],
    }
    hardware = bench.HardwareInfo(
        gpu_name="NVIDIA GeForce RTX 4090",
        vram_total_mib=24564,
        vram_used_mib=17500,
        driver_version="580.65.06",
        compute_capability="8.9",
        cuda_version="13.5",
        toolchain="GCC 15, CUDA 13.5",
        platform="Linux",
        machine="x86_64",
        nvidia_smi=True,
    )
    monkeypatch.setattr(bench, "fetch_context_limit", lambda *args, **kwargs: 262144)
    monkeypatch.setattr(bench, "tokenize_count", lambda *args, **kwargs: None)
    monkeypatch.setattr(bench, "calibrate_chars_per_token", lambda *args, **kwargs: 3.5)
    monkeypatch.setattr(bench, "ask", fake_ask)
    monkeypatch.setattr(bench, "collect_hardware", lambda **kwargs: hardware)
    monkeypatch.setattr(bench, "collect_pins", lambda *args, **kwargs: pins)

    output_dir = tmp_path / "results"
    exit_code = bench.main(
        [
            "patched",
            "--output-dir",
            str(output_dir),
            "--contexts",
            "1024",
            "--seeds",
            "2",
            "--max-tokens",
            "100",
            "--variant",
            "patched",
            "--notes",
            "mocked run",
            "--attribution",
            "author-reported",
            "--verified",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "wrote" in captured.out
    assert "patched" in captured.out
    assert [call["seed"] for call in calls] == [0, 1, 2, 1, 2]
    assert calls[0]["max_tokens"] == bench.WARMUP_MAX_TOKENS
    assert all(call["cache_prompt"] is False for call in calls)
    assert calls[1]["text_length"] == len(bench.SHORT_CONTEXT_PROMPT)
    assert calls[3]["text_length"] > calls[1]["text_length"]

    record = bench.load_result(output_dir, "patched")
    assert record["schema_version"] == 1
    assert record["label"] == "patched"
    assert record["variant"] == "patched"
    assert record["suite"] == "contexts"
    assert record["contexts"] == [1024]
    assert record["skipped_contexts"] == []
    assert record["seeds"] == 2
    assert record["max_tokens"] == 100
    assert record["attribution"] == "author-reported"
    assert record["verified"] is True
    assert record["notes"] == "mocked run"
    assert record["base_url"] == "http://127.0.0.1:8080"
    assert record["timestamp"].endswith("+00:00")
    assert record["sampling"] == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "cache_prompt": False,
    }
    assert record["hardware"]["gpu_name"] == "NVIDIA GeForce RTX 4090"
    assert record["pins"] == pins
    assert list(record["prompts"]) == ["short", "1k"]
    assert len(record["prompts"]["short"]) == 2
    assert record["prompts"]["short"][0]["draft_acceptance_pct"] == pytest.approx(50.0)

    stock = dict(record)
    stock["label"] = "stock"
    stock["variant"] = "stock"
    bench.write_result(stock, output_dir, "stock")
    calls_before_compare = len(calls)
    compare_code = bench.main(["--compare", "stock", "patched", "--output-dir", str(output_dir)])
    compared = capsys.readouterr().out
    assert compare_code == 0
    assert len(calls) == calls_before_compare
    assert "## Benchmark comparison" in compared
    assert "| metadata | stock | patched |" in compared
    assert "| variant | stock | patched |" in compared
    assert "| contexts | 1024 | 1024 |" in compared
    assert "| skipped contexts | none | none |" in compared
    assert "| cache prompt | no | no |" in compared
    assert "| nvidia-smi | yes | yes |" in compared
    assert "| short | decode tok/s | 100 | 100 |" in compared
    assert "| short | draft acceptance | 50.0% | 50.0% |" in compared


def test_main_validation_and_error_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        bench.main(["stock", "patched", "--output-dir", str(tmp_path)])
    assert exc_info.value.code == 2
    assert "exactly one label" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        bench.main(
            ["stock", "--suite", "fixed", "--contexts", "1024", "--output-dir", str(tmp_path)]
        )
    assert exc_info.value.code == 2
    assert "--contexts is only valid" in capsys.readouterr().err

    assert bench.main(["stock", "--base-url", "ftp://host", "--output-dir", str(tmp_path)]) == 1
    assert "error:" in capsys.readouterr().err


def test_emit_flushes_output(monkeypatch: pytest.MonkeyPatch) -> None:
    class RecordingStream:
        def __init__(self) -> None:
            self.writes: list[str] = []
            self.flushes = 0

        def write(self, text: str) -> int:
            self.writes.append(text)
            return len(text)

        def flush(self) -> None:
            self.flushes += 1

    stream = RecordingStream()
    monkeypatch.setattr(bench.sys, "stdout", stream)
    bench.emit("hello")
    assert "hello" in "".join(stream.writes)
    assert stream.flushes >= 1


def test_run_benchmark_fixed_suite_falls_back_without_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="bench")
    calls: list[dict[str, Any]] = []

    def fake_ask(
        base_url: str,
        text: str,
        seed: int,
        max_tokens: int,
        *,
        timeout: float = 0,
        cache_prompt: bool = False,
    ) -> dict[str, Any]:
        calls.append({"text": text, "seed": seed, "max_tokens": max_tokens})
        return bench.parse_timings(
            {"predicted_n": 10, "predicted_ms": 100.0, "prompt_n": 5, "prompt_ms": 10.0}
        )

    monkeypatch.setattr(bench, "fetch_context_limit", lambda *args, **kwargs: None)
    monkeypatch.setattr(bench, "ask", fake_ask)
    monkeypatch.setattr(
        bench,
        "collect_hardware",
        lambda **kwargs: bench.HardwareInfo(
            None, None, None, None, None, None, None, "Linux", "x86_64", False
        ),
    )
    monkeypatch.setattr(
        bench,
        "collect_pins",
        lambda *args, **kwargs: {
            "llama_cpp": {"repository": "r", "commit": "llama"},
            "glimmer_turbo": {"repository": "r", "commit": "glimmer"},
            "repository_commit": "repo",
            "patches": [],
        },
    )
    options = bench.RunOptions(
        label="fixed",
        variant="stock",
        base_url="http://127.0.0.1:8080",
        suite="fixed",
        contexts=(),
        seeds=1,
        max_tokens=10,
        repo_root=tmp_path,
    )
    record = bench.run_benchmark(options)
    assert list(record["prompts"]) == list(bench.FIXED_STATIC_PROMPTS)
    assert record["suite"] == "fixed"
    assert record["contexts"] == []
    assert record["skipped_contexts"] == []
    assert len(calls) == 1 + len(bench.FIXED_STATIC_PROMPTS)
    assert calls[0]["seed"] == bench.WARMUP_SEED
    assert "skipping fixed 'long context' prompt" in caplog.text
    assert "using 8 static prompts" in caplog.text


def test_main_fixed_suite_with_source_override_records_long_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    override = tmp_path / "llama.cpp"
    source = override / "src" / "llama-kv-cache.cpp"
    source.parent.mkdir(parents=True)
    source.write_text("int find_slot() { return 42; }\n", encoding="utf-8")
    sent_prompts: list[str] = []

    def fake_ask(
        base_url: str,
        text: str,
        seed: int,
        max_tokens: int,
        *,
        timeout: float = 0,
        cache_prompt: bool = False,
    ) -> dict[str, Any]:
        sent_prompts.append(text)
        return bench.parse_timings(
            {"predicted_n": 10, "predicted_ms": 100.0, "prompt_n": 5, "prompt_ms": 10.0}
        )

    monkeypatch.setattr(bench, "fetch_context_limit", lambda *args, **kwargs: None)
    monkeypatch.setattr(bench, "ask", fake_ask)
    monkeypatch.setattr(
        bench,
        "collect_pins",
        lambda *args, **kwargs: {
            "llama_cpp": {"repository": "r", "commit": "llama"},
            "glimmer_turbo": {"repository": "r", "commit": "glimmer"},
            "repository_commit": "repo",
            "patches": [],
        },
    )
    output_dir = tmp_path / "results"
    exit_code = bench.main(
        [
            "fixed",
            "--suite",
            "fixed",
            "--llama-source-dir",
            str(override),
            "--output-dir",
            str(output_dir),
            "--seeds",
            "1",
            "--max-tokens",
            "10",
            "--no-nvidia-smi",
        ]
    )
    assert exit_code == 0
    assert "wrote" in capsys.readouterr().out
    record = bench.load_result(output_dir, "fixed")
    assert list(record["prompts"]) == [*bench.FIXED_STATIC_PROMPTS, "long context"]
    assert record["suite"] == "fixed"
    assert record["contexts"] == []
    assert record["skipped_contexts"] == []
    assert record["hardware"]["nvidia_smi"] is False
    assert any("int find_slot() { return 42; }" in prompt for prompt in sent_prompts)


def test_run_benchmark_records_skipped_contexts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_ask(
        base_url: str,
        text: str,
        seed: int,
        max_tokens: int,
        *,
        timeout: float = 0,
        cache_prompt: bool = False,
    ) -> dict[str, Any]:
        return bench.parse_timings(
            {"predicted_n": 10, "predicted_ms": 100.0, "prompt_n": 5, "prompt_ms": 10.0}
        )

    monkeypatch.setattr(bench, "fetch_context_limit", lambda *args, **kwargs: 2048)
    monkeypatch.setattr(bench, "tokenize_count", lambda *args, **kwargs: None)
    monkeypatch.setattr(bench, "calibrate_chars_per_token", lambda *args, **kwargs: 3.5)
    monkeypatch.setattr(bench, "ask", fake_ask)
    monkeypatch.setattr(
        bench,
        "collect_hardware",
        lambda **kwargs: bench.HardwareInfo(
            None, None, None, None, None, None, None, "Linux", "x86_64", False
        ),
    )
    monkeypatch.setattr(
        bench,
        "collect_pins",
        lambda *args, **kwargs: {
            "llama_cpp": {"repository": "r", "commit": "llama"},
            "glimmer_turbo": {"repository": "r", "commit": "glimmer"},
            "repository_commit": "repo",
            "patches": [],
        },
    )
    options = bench.RunOptions(
        label="stock",
        variant="stock",
        base_url="http://127.0.0.1:8080",
        suite="contexts",
        contexts=(1024, 4096),
        seeds=1,
        max_tokens=100,
        repo_root=tmp_path,
    )
    record = bench.run_benchmark(options)
    assert list(record["prompts"]) == ["short", "1k"]
    assert record["contexts"] == [1024, 4096]
    assert record["skipped_contexts"] == [
        {
            "label": "4k",
            "context_tokens": 4096,
            "reason": "requested 4096 tokens exceeds server context 2048",
        }
    ]
