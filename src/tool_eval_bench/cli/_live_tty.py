"""Shared terminal input (cbreak Ctrl+R), signal, and alternate-screen helpers for live monitors."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class _ShutdownPhase(Enum):
    """Lifecycle of graceful vs. forced termination for live terminal monitors."""

    RUNNING = "running"
    STOPPING = "stopping"
    FORCE_EXIT = "force_exit"


class _ReaderState(Enum):
    """Registration lifecycle of the asyncio stdin reader file descriptor."""

    DETACHED = "detached"
    ATTACHED = "attached"
    EOF = "eof"


@dataclass(frozen=True)
class _FlashBanner:
    """Transient banner message paired with its remaining display ticks."""

    message: str
    ticks_left: int

    def __post_init__(self) -> None:
        if self.ticks_left <= 0:
            raise ValueError(f"ticks_left must be positive, got {self.ticks_left}")

    def tick(self) -> _FlashBanner | None:
        """Advance one tick, returning None once the banner expires."""
        remaining = self.ticks_left - 1
        return _FlashBanner(self.message, remaining) if remaining > 0 else None


@dataclass
class LiveShutdownState:
    """Signal, terminal-restore, and stop state shared by live terminal monitors."""

    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    phase: _ShutdownPhase = _ShutdownPhase.RUNNING
    received_hup: bool = False
    tty_restore: Callable[[], None] | None = None

    def set_tty_restore(self, fn: Callable[[], None] | None) -> None:
        self.tty_restore = fn

    def restore_tty(self) -> None:
        if self.tty_restore is not None:
            with contextlib.suppress(OSError, ValueError):
                self.tty_restore()

    def request_stop(self, sig: signal.Signals) -> _ShutdownPhase:
        """Advance shutdown state for *sig* and return the resulting phase."""
        if hasattr(signal, "SIGHUP") and sig == signal.SIGHUP:
            self.received_hup = True
        if self.phase is _ShutdownPhase.RUNNING:
            self.phase = _ShutdownPhase.STOPPING
            self.stop_event.set()
        else:
            self.phase = _ShutdownPhase.FORCE_EXIT
        return self.phase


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
    reader_state = _ReaderState.DETACHED

    def _detach_reader(target_state: _ReaderState) -> None:
        nonlocal reader_state
        if reader_state is _ReaderState.ATTACHED:
            reader_state = target_state
            try:
                loop.remove_reader(fd)
            except (OSError, ValueError):
                logger.debug("Failed to remove stdin reader")

    try:
        tty.setcbreak(fd)
        if set_tty_restore is not None:
            set_tty_restore(_restore_tty)

        def _on_key() -> None:
            try:
                ch = sys.stdin.read(1)
            except (OSError, ValueError):
                ch = ""
            if ch == "":
                _detach_reader(_ReaderState.EOF)
                return
            if ch == "\x12":
                reset.set()

        reader_state = _ReaderState.ATTACHED
        try:
            loop.add_reader(fd, _on_key)
        except BaseException:
            reader_state = _ReaderState.DETACHED
            raise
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
        _detach_reader(_ReaderState.DETACHED)
        _restore_tty()
        if set_tty_restore is not None:
            set_tty_restore(None)
    return reset.is_set()
