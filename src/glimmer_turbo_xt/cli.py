"""Command-line interface for glimmer-turbo-xt."""

from collections.abc import Sequence

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Placeholder implementation: the full CLI is tracked in #11.

    Args:
        argv: Command-line arguments without the program name; defaults to
            ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` on success, non-zero on failure.
    """
    return 0
