"""Tests for the user-facing Console helper."""

from __future__ import annotations

import io
from typing import override

import pytest

from glimmer_turbo_xt.console import Console
from glimmer_turbo_xt.exceptions import UserInputError


class _TTYStream(io.StringIO):
    @override
    def isatty(self) -> bool:
        return True


class _NonTTYStream(io.StringIO):
    @override
    def isatty(self) -> bool:
        return False


def test_echo_writes_to_output_and_error_streams() -> None:
    out = io.StringIO()
    err = io.StringIO()
    console = Console(stdout=out, stderr=err)

    console.echo("hello")
    console.echo()
    console.echo("problem", err=True)

    assert out.getvalue() == "hello\n\n"
    assert err.getvalue() == "problem\n"


def test_echo_defaults_to_sys_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    console = Console()

    console.echo("default output")

    captured = capsys.readouterr()
    assert captured.out == "default output\n"
    assert captured.err == ""


def test_is_interactive_respects_no_input_and_tty() -> None:
    assert Console(assume_yes=True).is_interactive() is False
    assert Console(stdin=_TTYStream(), no_input=True).is_interactive() is False
    assert Console(stdin=_TTYStream()).is_interactive() is True
    assert Console(stdin=_NonTTYStream()).is_interactive() is False


def test_confirm_assume_yes_returns_default_or_override() -> None:
    console = Console(assume_yes=True, stdin=_TTYStream())
    assert console.confirm("Proceed?") is False
    assert console.confirm("Proceed?", default=True) is True
    assert console.confirm("Delete?", default=False, yes_accepts=True) is True


def test_confirm_rejects_no_input_sessions() -> None:
    console = Console(no_input=True, stdin=_TTYStream())
    with pytest.raises(UserInputError, match="Cannot prompt in a non-interactive session"):
        console.confirm("Proceed?")


def test_confirm_rejects_non_tty_sessions() -> None:
    console = Console(stdin=_NonTTYStream())
    with pytest.raises(UserInputError, match="Cannot prompt in a non-interactive session"):
        console.confirm("Proceed?")


@pytest.mark.parametrize(
    ("answer", "default", "expected"),
    [
        ("y\n", False, True),
        ("yes\n", False, True),
        (" Y ", False, True),
        ("n\n", True, False),
        ("NO\n", True, False),
        ("\n", True, True),
        ("\n", False, False),
    ],
)
def test_confirm_reads_answers(answer: str, default: bool, expected: bool) -> None:
    stdin = _TTYStream(answer)
    out = io.StringIO()
    console = Console(stdin=stdin, stdout=out)

    assert console.confirm("Proceed?", default=default) is expected
    suffix = "[Y/n]" if default else "[y/N]"
    assert out.getvalue() == f"Proceed? {suffix}\n"


def test_confirm_eof_raises() -> None:
    console = Console(stdin=_TTYStream(""), stdout=io.StringIO())

    with pytest.raises(UserInputError, match="No input received"):
        console.confirm("Proceed?")


def test_confirm_invalid_answer_raises() -> None:
    console = Console(stdin=_TTYStream("maybe\n"), stdout=io.StringIO())

    with pytest.raises(UserInputError, match="Invalid answer 'maybe'"):
        console.confirm("Proceed?")
