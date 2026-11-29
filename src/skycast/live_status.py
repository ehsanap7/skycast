"""Show a status line that updates in place while a command waits."""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import monotonic
from typing import TextIO

CLEAR_LINE = "\r\033[K"
PLAIN_EVERY_SECONDS = 10.0


class TerminalLine:
    """Redraws one line on a terminal and steps aside for log output."""

    def __init__(self, stream: TextIO) -> None:
        """Write to a terminal stream."""
        self._stream = stream
        self._visible = False

    def show(self, text: str) -> None:
        """Replace the current status text."""
        self._stream.write(f"{CLEAR_LINE}{text}")
        self._stream.flush()
        self._visible = True

    def clear(self) -> None:
        """Remove the status text so other output starts on a clean line."""
        if self._visible:
            self._stream.write(CLEAR_LINE)
            self._stream.flush()
            self._visible = False

    def filter(self, _record: logging.LogRecord) -> bool:
        """Clear the status line before a log line is written."""
        self.clear()
        return True


class PlainLines:
    """Prints a status line now and then, for output that is not a terminal."""

    def __init__(self, stream: TextIO, every_seconds: float = PLAIN_EVERY_SECONDS) -> None:
        """Write to a file or pipe at most once per interval."""
        self._stream = stream
        self._every = every_seconds
        self._last: float | None = None

    def show(self, text: str) -> None:
        """Print the status text if enough time has passed."""
        now = monotonic()
        if self._last is None or now - self._last >= self._every:
            print(text, file=self._stream, flush=True)
            self._last = now


def _attach(line: TerminalLine) -> list[logging.Handler]:
    """Make every root log handler clear the status line first."""
    handlers = list(logging.getLogger().handlers)
    for handler in handlers:
        handler.addFilter(line)
    return handlers


@contextmanager
def live_status(stream: TextIO) -> Iterator[Callable[[str], None]]:
    """Give a function that shows status text, redrawn in place on a terminal."""
    if not stream.isatty():
        yield PlainLines(stream).show
        return
    line = TerminalLine(stream)
    handlers = _attach(line)
    try:
        yield line.show
    finally:
        line.clear()
        for handler in handlers:
            handler.removeFilter(line)
