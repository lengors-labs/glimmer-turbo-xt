"""User-facing console output and interactive prompt helpers."""

from __future__ import annotations

import sys
from typing import TextIO, cast

from glimmer_turbo_xt.exceptions import UserInputError

__all__ = ["Console"]


class Console:
    """User-facing console output and interactive prompts.

    Args:
        assume_yes: Accept default prompt answers without asking.
        no_input: Never prompt; conflicting operations fail unless ``assume_yes``.
        stdin: Standard input stream override.
        stdout: Standard output stream override.
        stderr: Standard error stream override.
    """

    def __init__(
        self,
        *,
        assume_yes: bool = False,
        no_input: bool = False,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
    ) -> None:
        """Initialize the console helper.

        Args:
            assume_yes: Accept default prompt answers without asking.
            no_input: Never prompt; conflicting operations fail unless ``assume_yes``.
            stdin: Standard input stream override.
            stdout: Standard output stream override.
            stderr: Standard error stream override.
        """
        self.assume_yes = assume_yes
        self.no_input = no_input
        self._stdin = stdin
        self._stdout = stdout
        self._stderr = stderr

    def _stdin_stream(self) -> TextIO:
        return self._stdin if self._stdin is not None else cast(TextIO, sys.stdin)

    def _stdout_stream(self) -> TextIO:
        return self._stdout if self._stdout is not None else cast(TextIO, sys.stdout)

    def _stderr_stream(self) -> TextIO:
        return self._stderr if self._stderr is not None else cast(TextIO, sys.stderr)

    def echo(self, message: str = "", *, err: bool = False) -> None:
        """Write one primary-output line to stdout or stderr.

        Args:
            message: Text to write.
            err: Write to stderr instead of stdout.
        """
        if err:
            # print() is reserved for primary program output in CLI modules.
            print(message, file=self._stderr_stream(), flush=True)
            return
        stream = self._stdout_stream()
        if stream is sys.stdout:
            # print() is reserved for primary program output in CLI modules.
            print(message, flush=True)  # noqa: T201
        else:
            # print() is reserved for primary program output in CLI modules.
            print(message, file=stream, flush=True)

    def is_interactive(self) -> bool:
        """Return whether prompting is allowed and stdin is a terminal.

        Returns:
            True when interactive prompting is possible.
        """
        if self.no_input:
            return False
        return bool(self._stdin_stream().isatty())

    def confirm(
        self,
        question: str,
        *,
        default: bool = False,
        yes_accepts: bool | None = None,
    ) -> bool:
        """Ask a yes/no question, honouring non-interactive flags.

        Args:
            question: Prompt text without the yes/no suffix.
            default: Answer used when the user presses Enter or ``assume_yes``.
            yes_accepts: Optional override for ``assume_yes`` when the default
                would reject an explicitly requested action.

        Returns:
            True for yes, False for no.

        Raises:
            UserInputError: Prompting is unavailable or the answer is invalid.
        """
        if self.assume_yes:
            return default if yes_accepts is None else yes_accepts
        if self.no_input or not self._stdin_stream().isatty():
            message = (
                f"{question} Cannot prompt in a non-interactive session; "
                "pass --yes to accept the default or provide explicit flags."
            )
            raise UserInputError(message)

        suffix = " [Y/n]" if default else " [y/N]"
        self.echo(f"{question}{suffix}")
        answer = self._stdin_stream().readline()
        if answer == "":
            message = (
                f"{question} No input received; pass --yes to accept the default "
                "or provide explicit flags."
            )
            raise UserInputError(message)
        normalized = answer.strip().lower()
        if not normalized:
            return default
        if normalized in {"y", "yes"}:
            return True
        if normalized in {"n", "no"}:
            return False
        raise UserInputError(f"Invalid answer {answer.strip()!r}; expected yes or no.")
