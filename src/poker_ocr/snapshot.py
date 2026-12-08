"""Utilities for saving periodic frame snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import time
from typing import Dict

import numpy as np
from PIL import Image  # type: ignore

from .config import SnapshotConfig


CROP_SUFFIX_FOLDERS = {
    "_action": "action",
    "_stack": "stack",
    "_live": "live",
    "_button": "button",
}
EXACT_CROP_FOLDERS = {
    "flop": "street",
    "turn": "street",
    "river": "street",
    "total_pot": "pot",
}
FULL_FRAME_SUBDIR = "table"


@dataclass(slots=True)
class SnapshotWriter:
    """Save full-frame and cropped snapshots at a fixed interval."""

    config: SnapshotConfig
    _last_written: float = field(default=0.0, init=False)

    def reset_timer(self) -> None:
        """Allow the next snapshot to be written immediately."""

        self._last_written = 0.0

    def maybe_save(self, frame: np.ndarray, crops: Dict[str, np.ndarray]) -> Path | None:
        if not self.config.enabled:
            return None

        now = time.perf_counter()
        if self._last_written and (now - self._last_written) < self.config.interval:
            return None

        self._last_written = now
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.config.directory.mkdir(parents=True, exist_ok=True)

        table_dir = self.config.directory / FULL_FRAME_SUBDIR
        table_dir.mkdir(parents=True, exist_ok=True)

        frame_path = table_dir / f"{self.config.prefix}_{timestamp}.png"
        Image.fromarray(frame).save(frame_path)

        if self.config.save_crops:
            for name, crop in crops.items():
                if crop.size == 0:
                    continue
                crop_dir = self._directory_for_crop(name)
                crop_dir.mkdir(parents=True, exist_ok=True)
                crop_path = crop_dir / f"{self.config.prefix}_{timestamp}_{name}.png"
                Image.fromarray(crop).save(crop_path)

        return frame_path

    def _directory_for_crop(self, region_name: str) -> Path:
        if region_name.endswith("_bet"):
            return self.config.directory / "bet"
        exact_dir = EXACT_CROP_FOLDERS.get(region_name)
        if exact_dir:
            return self.config.directory / exact_dir
        for suffix, subdir in CROP_SUFFIX_FOLDERS.items():
            if region_name.endswith(suffix):
                return self.config.directory / subdir
        return self.config.directory
