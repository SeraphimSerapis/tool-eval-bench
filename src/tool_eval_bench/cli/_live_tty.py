"""Shared terminal input (cbreak Ctrl+R), signal, and alternate-screen helpers for live monitors."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import sys
from collections.abc import Callable, Iterable

logger = logging.getLogger(__name__)


def leave_alt_screen() -> None:
    """Exit the terminal alternate screen buffer without raising on dead stdout."""
    with contextlib.suppress(OSError, ValueError):
        sys.stdout.write("\033[?1049l")
        sys.stdout.flush()


def enter_alt_screen() -> None:
    """Enter the terminal alternate screen buffer."""
    sys.stdout.write("\033[?1049h")
    sys.stdout.flush()


def attach_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    signals: Iterable[signal.Signals],
    callback: Callable[[signal.Signals], None],
) -> list[signal.Signals]:
    """Register *callback* for supported *signals* and return the attached subset."""
    attached: list[signal.Signals] = []
    for sig in signals:
        with contextlib.suppress(NotImplementedError):

            def _trigger(bound: signal.Signals = sig) -> None:
                callback(bound)

            loop.add_signal_handler(sig, _trigger)
            attached.append(sig)
    return attached


def remove_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    signals: Iterable[signal.Signals],
) -> None:
    """Detach signal handlers registered by :func:`attach_signal_handlers`."""
    for sig in signals:
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.remove_signal_handler(sig)


async def wait_for_poll_or_reset(
    stop: asyncio.Event,
    timeout: float,
    *,
    require_tty: bool = False,
    set_tty_restore: Callable[[Callable[[], None] | None], None] | None = None,
) -> bool:
    """Wait up to *timeout* seconds; return True if Ctrl+R (``\\x12``) was pressed.

    Uses cbreak mode when stdin is backed by a termios terminal so Ctrl+C still
    delivers signals, detaches on stdin EOF, and falls back to ``stop.wait()``
    when stdin cannot be watched.
    """
    try:
        import termios
        import tty
    except ImportError:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=timeout)
        return False

    if require_tty and not sys.stdin.isatty():
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=timeout)
        return False

    try:
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
    except (termios.error, OSError, ValueError):
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=timeout)
        return False

    def _restore_tty() -> None:
        with contextlib.suppress(termios.error, OSError, ValueError):
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    reset = asyncio.Event()
    loop = asyncio.get_running_loop()
    reader_added = False
    try:
        tty.setcbreak(fd)
        if set_tty_restore is not None:
            set_tty_restore(_restore_tty)

        def _on_key() -> None:
            nonlocal reader_added
            try:
                ch = sys.stdin.read(1)
            except (OSError, ValueError):
                ch = ""
            if ch == "":
                if reader_added:
                    reader_added = False
                    with contextlib.suppress(OSError, ValueError):
                        loop.remove_reader(fd)
                return
            if ch == "\x12":
                reset.set()

        loop.add_reader(fd, _on_key)
        reader_added = True
        stop_task = asyncio.create_task(stop.wait())
        reset_task = asyncio.create_task(reset.wait())
        try:
            await asyncio.wait(
                {stop_task, reset_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            stop_task.cancel()
            reset_task.cancel()
            await asyncio.gather(stop_task, reset_task, return_exceptions=True)
    finally:
        if reader_added:
            try:
                loop.remove_reader(fd)
            except (OSError, ValueError):
                logger.debug("Failed to remove stdin reader")
        _restore_tty()
        if set_tty_restore is not None:
            set_tty_restore(None)
    return reset.is_set()
