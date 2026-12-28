"""Command-line interface for glimmer-turbo-xt."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from glimmer_turbo_xt import __version__
from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.exceptions import GlimmerTurboXtError
from glimmer_turbo_xt.logging_config import configure_logging
from glimmer_turbo_xt.pipeline import PipelineOptions, run_pipeline
from glimmer_turbo_xt.platforms import parse_cuda_architectures

__all__ = ["main"]

logger = logging.getLogger(__name__)


def _cuda_arch(value: str) -> str:
    try:
        return parse_cuda_architectures(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return number


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glimmer-turbo-xt",
        description=(
            "Cross-platform builder and launcher for patched llama.cpp with Muse "
            "Glimmer 1.5 30B INT4 on Windows and Linux."
        ),
        epilog=(
            "Arguments after '--' are passed to llama-server and require --run. "
            "Use --dry-run to inspect planned actions without touching the system."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    install_group = parser.add_mutually_exclusive_group()
    install_group.add_argument(
        "--install-missing",
        dest="install_missing",
        action="store_true",
        default=None,
        help="Attempt best-effort installation of missing build tools",
    )
    install_group.add_argument(
        "--no-install-missing",
        dest="install_missing",
        action="store_false",
        default=None,
        help="Never install missing tools; fail with instructions",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Accept default prompt answers for non-interactive use",
    )
    parser.add_argument(
        "--no-input",
        action="store_true",
        help="Never prompt; fail if a required choice is omitted",
    )

    parser.add_argument(
        "--llama-ref",
        default="pinned",
        metavar="pinned|latest|<ref>",
        help="llama.cpp source ref: pinned commit (default), latest release tag, or tag/branch/sha",
    )
    parser.add_argument(
        "--llama-path",
        type=Path,
        metavar="PATH",
        help="Use an existing llama.cpp Git checkout via a managed worktree",
    )
    parser.add_argument(
        "--stock",
        action="store_true",
        help="Build unpatched llama.cpp (skip the patch series)",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--prebuilt",
        dest="mode",
        action="store_const",
        const="prebuilt",
        help="Use the pinned prebuilt release asset for this platform",
    )
    mode_group.add_argument(
        "--from-source",
        dest="mode",
        action="store_const",
        const="from_source",
        help="Build llama.cpp locally from source",
    )
    parser.set_defaults(mode=None)

    parser.add_argument(
        "--model",
        metavar="NAME",
        help="Download a named model set from versions.json",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        metavar="PATH",
        help="Use an existing target GGUF file (requires --draft-path)",
    )
    parser.add_argument(
        "--draft-path",
        type=Path,
        metavar="PATH",
        help="Use an existing draft GGUF file (requires --model-path)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        metavar="DIR",
        help="Directory containing known model filenames",
    )
    parser.add_argument(
        "--with-mmproj",
        action="store_true",
        help="Include the model set's optional mmproj projector file",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Launch llama-server after ensuring all preceding stages",
    )

    arch_group = parser.add_mutually_exclusive_group()
    arch_group.add_argument(
        "--arch",
        type=_cuda_arch,
        metavar="ARCH",
        help="CUDA architecture list, e.g. 89, 86,89, or 86;89",
    )
    arch_group.add_argument(
        "--universal",
        action="store_true",
        help="Build CUDA kernels for both sm_86 and sm_89 (86;89)",
    )
    parser.add_argument(
        "--jobs",
        type=_positive_int,
        metavar="N",
        help="Parallel build jobs for CMake",
    )
    parser.add_argument(
        "--cuda-home",
        type=Path,
        metavar="PATH",
        help="CUDA Toolkit root directory",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        metavar="DIR",
        help="Managed work directory (default: <repo>/.glimmer)",
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        metavar="DIR",
        help="Distribution output directory (default: <repo>/dist)",
    )

    parser.add_argument(
        "--status",
        action="store_true",
        help="Print the current state summary and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned stages and exit without executing commands",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass stage-skip and fingerprint checks",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove managed work and dist directories (prompts unless --yes)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity (-v INFO, -vv DEBUG)",
    )
    parser.add_argument(
        "--log-format",
        choices=("console", "json"),
        default="console",
        help="Log output format (default: console)",
    )
    return parser


def _validate_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    passthrough: tuple[str, ...],
) -> None:
    if passthrough and not args.run:
        parser.error("arguments after '--' require --run")
    if not args.llama_ref.strip():
        parser.error("--llama-ref must not be empty")
    if args.mode == "prebuilt" and (
        args.stock or args.llama_path is not None or args.llama_ref.strip() != "pinned"
    ):
        parser.error(
            "--prebuilt cannot be combined with source build flags "
            "(--stock, --llama-path, or a non-pinned --llama-ref)"
        )
    if args.llama_path is not None and args.llama_ref.strip() != "pinned":
        parser.error("--llama-ref cannot be combined with --llama-path")
    if (args.model_path is None) != (args.draft_path is None):
        parser.error("--model-path and --draft-path must be provided together")
    if args.model_path is not None and (args.model is not None or args.models_dir is not None):
        parser.error("--model-path/--draft-path cannot be combined with --model or --models-dir")
    if args.with_mmproj and args.model_path is not None:
        parser.error(
            "--with-mmproj requires a named model set and cannot be combined with "
            "explicit model paths"
        )
    if args.model is not None and not args.model.strip():
        parser.error("--model must not be empty")


def _resolve_user_path(value: Path | None) -> Path | None:
    return value.expanduser().resolve() if value is not None else None


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Command-line arguments without the program name; defaults to
            ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` on success, ``1`` on runtime errors, and
        ``2`` for usage errors.
    """
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_args:
        separator = raw_args.index("--")
        parser_args = raw_args[:separator]
        passthrough = tuple(raw_args[separator + 1 :])
    else:
        parser_args = raw_args
        passthrough = ()

    parser = _build_parser()
    try:
        args = parser.parse_args(parser_args)
        _validate_args(parser, args, passthrough)
    except SystemExit as exc:
        code = exc.code
        if isinstance(code, int):
            return code
        return 0 if code is None else 1

    configure_logging(
        verbosity=args.verbose,
        json_output=args.log_format == "json",
    )
    console = Console(assume_yes=args.yes, no_input=args.no_input)
    options = PipelineOptions(
        llama_ref=args.llama_ref.strip(),
        llama_path=_resolve_user_path(args.llama_path),
        stock=bool(args.stock),
        mode=args.mode,
        model_name=args.model.strip() if isinstance(args.model, str) else None,
        model_path=_resolve_user_path(args.model_path),
        draft_path=_resolve_user_path(args.draft_path),
        models_dir=_resolve_user_path(args.models_dir),
        with_mmproj=bool(args.with_mmproj),
        run=bool(args.run),
        arch=args.arch,
        universal=bool(args.universal),
        jobs=args.jobs,
        cuda_home=_resolve_user_path(args.cuda_home),
        work_dir=_resolve_user_path(args.work_dir),
        dist_dir=_resolve_user_path(args.dist_dir),
        status=bool(args.status),
        dry_run=bool(args.dry_run),
        force=bool(args.force),
        clean=bool(args.clean),
        install_missing=args.install_missing,
        passthrough=passthrough,
    )

    try:
        return run_pipeline(options, console)
    except GlimmerTurboXtError as exc:
        logger.log(logging.ERROR, "%s", exc)
        logger.debug("error details", exc_info=True)
        return 1
    except KeyboardInterrupt:
        logger.log(logging.ERROR, "Interrupted")
        return 1
    except BrokenPipeError:
        return 0
