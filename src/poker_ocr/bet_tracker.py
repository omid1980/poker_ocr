"""Tracker for per-seat bet OCR values."""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Mapping


class BetTracker:
    """Persist a short history of per-seat bet OCR readings."""

    HISTORY_LIMIT = 10
    BET_EPS = 0.05  # ignore tiny OCR noise/zeros

    def __init__(self, profile_key: str | None) -> None:
        key = profile_key or "default"
        self.output_path = Path("data/poker_output/bets") / f"{key}.json"
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.state: dict[str, object] = {}
        self._history: dict[int, deque[float]] = {}

    def update(
        self,
        bets: Mapping[int, float | None],
        timestamp: datetime,
    ) -> None:
        lines: list[str] = []
        for seat in sorted(bets.keys()):
            history = self._history.setdefault(seat, deque(maxlen=self.HISTORY_LIMIT))
            value = bets.get(seat)
            numeric = None if value is None else round(float(value), 2)
            if numeric is not None and abs(numeric) > self.BET_EPS:
                last_value = history[-1] if history else None
                if last_value is None or abs(numeric - last_value) >= self.BET_EPS:
                    history.append(numeric)
            ordered = list(reversed(history))
            values_text = " ".join(str(val) for val in ordered)
            line = f"seat {seat}: {values_text}".rstrip()
            lines.append(line)

        self.state = {
            "timestamp": timestamp.isoformat(),
            "bets": lines,
        }
        self._persist()

    def reset(self) -> None:
        self.state = {}
        self._history.clear()
        self._persist()

    def _persist(self) -> None:
        try:
            with self.output_path.open("w", encoding="utf8") as handle:
                json.dump(self.state, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        except OSError:
            pass


__all__ = ["BetTracker"]
