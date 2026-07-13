"""Wall-clock tracker (context manager) for per-epoch timing."""
from __future__ import annotations

import time
from typing import Optional


class RunTimer:
    """Context manager that records step time and cumulative wall-clock seconds."""

    def __init__(self) -> None:
        self._start_total: float = time.perf_counter()
        self._step_start: float = self._start_total
        self.step_time: float = 0.0
        self.total_time: float = 0.0

    def __enter__(self) -> "RunTimer":
        self._step_start = time.perf_counter()
        return self

    def __exit__(self, *_) -> None:
        now = time.perf_counter()
        self.step_time = now - self._step_start
        self.total_time = now - self._start_total
