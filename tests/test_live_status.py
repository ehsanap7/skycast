"""Tests for the in-place status line."""

import io
import logging
from collections.abc import Iterator

import pytest

from skycast.live_status import CLEAR_LINE, PlainLines, live_status


class FakeTerminal(io.StringIO):
    """A text buffer that says it is a terminal."""

    def isatty(self) -> bool:
        """Pretend to be an interactive terminal."""
        return True


@pytest.fixture
def root_handler() -> Iterator[tuple[FakeTerminal, logging.Handler]]:
    """Send root log lines to a fake terminal for one test."""
    stream = FakeTerminal()
    handler = logging.StreamHandler(stream)
    root = logging.getLogger()
    root.addHandler(handler)
    yield stream, handler
    root.removeHandler(handler)


def test_terminal_redraws_one_line(root_handler: tuple[FakeTerminal, logging.Handler]) -> None:
    """Each update replaces the previous text, and the line is cleared at the end."""
    stream, _handler = root_handler

    with live_status(stream) as show:
        show("run: running ... 1 s")
        show("run: running ... 2 s")

    expected = f"{CLEAR_LINE}run: running ... 1 s{CLEAR_LINE}run: running ... 2 s{CLEAR_LINE}"
    assert stream.getvalue() == expected


def test_log_line_clears_status_first(
    root_handler: tuple[FakeTerminal, logging.Handler],
) -> None:
    """A log line starts on a clean line instead of after the status text."""
    stream, handler = root_handler

    with live_status(stream) as show:
        show("waiting")
        logging.getLogger("sample").warning("step done")

    assert f"waiting{CLEAR_LINE}step done\n" in stream.getvalue()
    assert handler.filters == []


def test_plain_output_prints_lines_now_and_then() -> None:
    """Without a terminal, status lines are printed at most once per interval."""
    stream = io.StringIO()

    with live_status(stream) as show:
        show("first")
        show("second")

    assert stream.getvalue() == "first\n"


def test_plain_output_prints_again_after_interval() -> None:
    """Without a terminal, a new line appears once the interval has passed."""
    stream = io.StringIO()
    lines = PlainLines(stream, every_seconds=0)

    lines.show("first")
    lines.show("second")

    assert stream.getvalue() == "first\nsecond\n"
