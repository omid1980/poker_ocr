"""Determine poker street (preflop/flop/turn/river) from board crops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np


@dataclass
class StreetTracker:
    """Simple state machine that infers the current street from board snapshots."""

    threshold: float = 230.0  # whiteness threshold (0..255)
    min_ratio: float = 0.80   # proportion of bright pixels required

    def __post_init__(self) -> None:
        self._order = ["flop", "turn", "river"]
        self._names = ["Preflop", "Flop", "Turn", "River"]
        self.reset()

    def reset(self) -> None:
        """Reset to start of hand (preflop)."""

        self._current_index = 0  # waiting for flop
        self.current_street = self._names[0]

    def update(self, crops: Mapping[str, np.ndarray]) -> str:
        """Update state based on the latest board crops."""

        if self._current_index > 0 and self._boards_cleared(crops):
            self.reset()

        if self._current_index >= len(self._order):
            self.current_street = self._names[-1]
            return self.current_street

        region_name = self._order[self._current_index]
        image = crops.get(region_name)
        if image is not None and image.size > 0 and self._is_white(image):
            self._current_index += 1
            self.current_street = self._names[self._current_index]
        return self.current_street

    def _is_white(self, image: np.ndarray) -> bool:
        data = image
        if data.ndim == 3:
            data = data[..., :3]
            data = data.mean(axis=2)
        bright_ratio = float((data >= self.threshold).mean())
        return bright_ratio >= self.min_ratio

    def _boards_cleared(self, crops: Mapping[str, np.ndarray]) -> bool:
        for name in self._order:
            image = crops.get(name)
            if image is None or image.size == 0:
                continue
            if self._is_white(image):
                return False
        return True


__all__ = ["StreetTracker"]
