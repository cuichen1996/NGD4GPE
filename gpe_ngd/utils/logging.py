"""JSON-lines metric logger and loguru console setup."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from loguru import logger


def setup_console_logger(level: str = "INFO") -> None:
    logger.remove()
    logger.add(sys.stderr, level=level, format=(
        "<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}"
    ))


class JSONMetricLogger:
    """Appends one JSON line per epoch to <run_dir>/metrics.jsonl."""

    def __init__(self, run_dir: Path) -> None:
        self._path = run_dir / "metrics.jsonl"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self._path.open("w", encoding="utf-8", buffering=1)

    def log(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, allow_nan=False) + "\n")

    def close(self) -> None:
        self._fh.close()

    def __del__(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass

    @staticmethod
    def load(run_dir: Path) -> list[dict[str, Any]]:
        path = run_dir / "metrics.jsonl"
        if not path.exists():
            return []
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning(f"Skipping malformed line in {path.name}: {exc}")
        return records
