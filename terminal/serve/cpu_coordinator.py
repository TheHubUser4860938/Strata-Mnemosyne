"""Process-wide CPU coordinator for the helper ONNX models (Phase 7).

One rule: the embedder and the decision model never run at the same time, and
background work never competes with a chat turn. Foreground asks take the slot
at once; background asks wait until the server has been idle for the cooldown.
"""
from __future__ import annotations

import contextlib
import os
import threading
import time

MAX_INTRA_THREADS = 4
FOREGROUND_TIMEOUT_SEC = 10.0
BACKGROUND_TIMEOUT_SEC = 180.0   # must exceed the 45 s idle cooldown or background work times out instead of waiting (review finding)


def clamp_threads(threads) -> int:
    try:
        n = int(threads)
    except (TypeError, ValueError):
        n = 4
    return max(1, min(n, MAX_INTRA_THREADS, os.cpu_count() or 1))


class CpuCoordinator:
    def __init__(self, idle_cooldown_sec: float = 45.0):
        self._cond = threading.Condition()
        self._active = 0
        self._onnx_busy = False
        self._last_activity = 0.0
        self.idle_cooldown_sec = float(idle_cooldown_sec)

    @property
    def active(self) -> int:
        with self._cond:
            return self._active

    def mark_active(self) -> None:
        with self._cond:
            self._active += 1
            self._cond.notify_all()

    def mark_idle(self) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            self._last_activity = time.monotonic()
            self._cond.notify_all()

    @contextlib.contextmanager
    def strata_active(self):
        self.mark_active()
        try:
            yield
        finally:
            self.mark_idle()

    mark_strata_active = strata_active

    @contextlib.contextmanager
    def onnx_slot(self, foreground: bool = True, timeout: float | None = None):
        """The single ONNX slot. ``timeout=None`` uses the bounded default
        for the mode (10s); pass an explicit timeout to bound the caller,
        or ``float("inf")`` to wait without a bound."""
        if timeout is None:
            timeout = FOREGROUND_TIMEOUT_SEC if foreground else BACKGROUND_TIMEOUT_SEC
        deadline = None if timeout == float("inf") else time.monotonic() + timeout
        with self._cond:
            while True:
                now = time.monotonic()
                if not foreground and self._active > 0:
                    wait = 0.25
                elif not foreground and self._last_activity and \
                        now - self._last_activity < self.idle_cooldown_sec:
                    wait = max(0.05, self.idle_cooldown_sec - (now - self._last_activity))
                elif self._onnx_busy:
                    wait = 0.25
                else:
                    break
                remaining = None if deadline is None else deadline - now
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("cpu_coordinator: ONNX slot wait timed out")
                self._cond.wait(timeout=min(wait, remaining) if remaining is not None else wait)
            self._onnx_busy = True
        try:
            yield
        finally:
            with self._cond:
                self._onnx_busy = False
                self._cond.notify_all()


_default = CpuCoordinator()


def get_coordinator() -> CpuCoordinator:
    return _default


@contextlib.contextmanager
def mark_strata_active():
    with _default.strata_active():
        yield


@contextlib.contextmanager
def mark_strata_idle():
    # A turn span: active on entry, idle on exit (leaving decrements _active
    # and stamps last-activity, so the background cooldown runs from here).
    _default.mark_active()
    try:
        yield
    finally:
        _default.mark_idle()


@contextlib.contextmanager
def onnx_slot(foreground: bool = True, timeout: float | None = None):
    with _default.onnx_slot(foreground=foreground, timeout=timeout):
        yield
