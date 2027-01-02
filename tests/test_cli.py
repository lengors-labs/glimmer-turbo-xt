"""Tests for the command-line interface."""

from __future__ import annotations

import importlib.metadata
import logging
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

from glimmer_turbo_xt import __version__, cli
from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.exceptions import ConfigError
from glimmer_turbo_xt.pipeline import PipelineOptions


@pytest.fixture(autouse=True)
def _restore_root_logger() -> Any:
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def _capture_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    result: int = 0,
    error: BaseException | None = None,
) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def fake_run_pipeline(options: PipelineOptions, console: Console) -> int:
        captured["options"] = options
        captured["console"] = console
        if error is not None:
            raise error
        return result

    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    return captured


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--", "x"], "arguments after '--' require --run"),
        (["--llama-ref", "  "], "--llama-ref must not be empty"),
        (
            ["--prebuilt", "--stock"],
            "--prebuilt cannot be combined with source build flags",
        ),
        (
            ["--prebuilt", "--llama-path", "llama"],
            "--prebuilt cannot be combined with source build flags",
        ),
        (
            ["--prebuilt", "--llama-ref", "latest"],
            "--prebuilt cannot be combined with source build flags",
        ),
        (
            ["--llama-path", "llama", "--llama-ref", "latest"],
            "--llama-ref cannot be combined with --llama-path",
        ),
        (["--model-path", "model.gguf"], "must be provided together"),
        (["--draft-path", "draft.gguf"], "must be provided together"),
        (
            ["--model-path", "model.gguf", "--draft-path", "draft.gguf", "--model", "x"],
            "cannot be combined with --model or --models-dir",
        ),
        (
            [
                "--model-path",
                "model.gguf",
                "--draft-path",
                "draft.gguf",
                "--models-dir",
                "models",
            ],
            "cannot be combined with --model or --models-dir",
        ),
        (
            [
                "--model-path",
                "model.gguf",
                "--draft-path",
                "draft.gguf",
                "--with-mmproj",
            ],
            "--with-mmproj requires a named model set",
        ),
        (["--model", "  "], "--model must not be empty"),
    ],
)
def test_main_reports_usage_validation_errors(
    argv: list[str],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(argv) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--install-missing", "--no-install-missing"],
        ["--prebuilt", "--from-source"],
        ["--arch", "89", "--universal"],
        ["--log-format", "xml"],
        ["--arch", "abc"],
        ["--arch", ""],
        ["--jobs", "0"],
        ["--jobs", "-2"],
        ["--jobs", "many"],
        ["--unknown-flag"],
    ],
)
def test_main_reports_argument_parser_errors(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(argv) == 2
    assert capsys.readouterr().err


def test_main_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out == f"glimmer-turbo-xt {__version__}\n"


def test_package_version_matches_metadata_and_has_null_handler() -> None:
    assert __version__ == importlib.metadata.version("glimmer-turbo-xt")
    assert any(
        isinstance(handler, logging.NullHandler)
        for handler in logging.getLogger("glimmer_turbo_xt").handlers
    )


def test_main_maps_options_arguments_and_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured = _capture_pipeline(monkeypatch)
    logging_calls: list[dict[str, object]] = []

    def fake_configure_logging(**kwargs: object) -> None:
        logging_calls.append(kwargs)

    monkeypatch.setattr(cli, "configure_logging", fake_configure_logging)

    llama_path = tmp_path / "llama"
    model_path = tmp_path / "model.gguf"
    draft_path = tmp_path / "draft.gguf"
    cuda_home = tmp_path / "cuda"
    work_dir = tmp_path / "work"
    dist_dir = tmp_path / "dist"

    result = cli.main(
        [
            "--install-missing",
            "-y",
            "--no-input",
            "--llama-path",
            str(llama_path),
            "--stock",
            "--from-source",
            "--model-path",
            str(model_path),
            "--draft-path",
            str(draft_path),
            "--run",
            "--arch",
            "86,89",
            "--jobs",
            "4",
            "--cuda-home",
            str(cuda_home),
            "--work-dir",
            str(work_dir),
            "--dist-dir",
            str(dist_dir),
            "--status",
            "--dry-run",
            "--force",
            "--clean",
            "-vv",
            "--log-format",
            "json",
            "--",
            "--threads",
            "8",
        ]
    )

    assert result == 0
    assert logging_calls == [{"verbosity": 2, "json_output": True}]
    options = captured["options"]
    assert isinstance(options, PipelineOptions)
    assert options.install_missing is True
    assert options.llama_path == llama_path.resolve()
    assert options.stock is True
    assert options.mode == "from_source"
    assert options.model_path == model_path.resolve()
    assert options.draft_path == draft_path.resolve()
    assert options.run is True
    assert options.arch == "86;89"
    assert options.jobs == 4
    assert options.cuda_home == cuda_home.resolve()
    assert options.work_dir == work_dir.resolve()
    assert options.dist_dir == dist_dir.resolve()
    assert options.status is True
    assert options.dry_run is True
    assert options.force is True
    assert options.clean is True
    assert options.passthrough == ("--threads", "8")
    console = captured["console"]
    assert isinstance(console, Console)
    assert console.assume_yes is True
    assert console.no_input is True
    assert options.model_name is None
    assert options.models_dir is None
    assert options.with_mmproj is False
    assert options.universal is False


def test_main_maps_named_model_defaults_and_strips_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured = _capture_pipeline(monkeypatch)
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    models_dir = tmp_path / "models"

    assert (
        cli.main(
            [
                "--no-install-missing",
                "--prebuilt",
                "--model",
                "  muse-glimmer-1.5-int4  ",
                "--models-dir",
                str(models_dir),
                "--with-mmproj",
                "--universal",
                "--dry-run",
                "--log-format",
                "console",
            ]
        )
        == 0
    )

    options = captured["options"]
    assert isinstance(options, PipelineOptions)
    assert options.install_missing is False
    assert options.llama_ref == "pinned"
    assert options.mode == "prebuilt"
    assert options.model_name == "muse-glimmer-1.5-int4"
    assert options.models_dir == models_dir.resolve()
    assert options.with_mmproj is True
    assert options.universal is True
    assert options.passthrough == ()


def test_main_accepts_gsq_rco_model_set_with_mmproj(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured = _capture_pipeline(monkeypatch)
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)

    assert (
        cli.main(
            [
                "--model",
                "muse-glimmer-1.5-gsq-rco-iq3-xxs",
                "--with-mmproj",
                "--run",
                "--dry-run",
                "--work-dir",
                str(tmp_path / "work"),
            ]
        )
        == 0
    )

    options = captured["options"]
    assert isinstance(options, PipelineOptions)
    assert options.model_name == "muse-glimmer-1.5-gsq-rco-iq3-xxs"
    assert options.with_mmproj is True
    assert options.run is True
    assert options.dry_run is True


def test_main_strips_llama_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_pipeline(monkeypatch)
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)

    assert cli.main(["--from-source", "--llama-ref", "  latest  ", "--dry-run"]) == 0
    options = captured["options"]
    assert isinstance(options, PipelineOptions)
    assert options.llama_ref == "latest"
    assert options.mode == "from_source"


def test_main_uses_sys_argv_when_argv_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_pipeline(monkeypatch)
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["glimmer-turbo-xt", "--status"])

    assert cli.main() == 0
    options = captured["options"]
    assert isinstance(options, PipelineOptions)
    assert options.status is True


def test_main_returns_pipeline_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    _capture_pipeline(monkeypatch, result=23)
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)

    assert cli.main(["--status"]) == 23


def test_main_handles_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _capture_pipeline(monkeypatch, error=ConfigError("broken config"))

    assert cli.main(["--status"]) == 1
    assert "broken config" in capsys.readouterr().err


def test_main_handles_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _capture_pipeline(monkeypatch, error=KeyboardInterrupt())

    assert cli.main(["--status"]) == 1
    assert "Interrupted" in capsys.readouterr().err


def test_main_handles_broken_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    _capture_pipeline(monkeypatch, error=BrokenPipeError())

    assert cli.main(["--status"]) == 0


@pytest.mark.parametrize(
    ("exit_code", "expected"),
    [
        (None, 0),
        ("argument error", 1),
    ],
)
def test_main_normalizes_unusual_parser_system_exit(
    monkeypatch: pytest.MonkeyPatch,
    exit_code: object,
    expected: int,
) -> None:
    class _FakeParser:
        def parse_args(self, args: list[str]) -> object:
            raise SystemExit(exit_code)

    monkeypatch.setattr(cli, "_build_parser", lambda: _FakeParser())

    assert cli.main(["whatever"]) == expected


def test_main_entry_point_runs_module(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["glimmer-turbo-xt", "--version"])
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("glimmer_turbo_xt", run_name="__main__")

    assert exc_info.value.code == 0
    assert capsys.readouterr().out == f"glimmer-turbo-xt {__version__}\n"
