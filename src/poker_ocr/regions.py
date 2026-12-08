"""Helpers for managing static regions on the poker table layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, Tuple

import numpy as np

from .config import Box, RegionConfig


@dataclass(slots=True)
class Region:
    """Runtime representation of a region of interest (ROI)."""

    config: RegionConfig

    def extract(self, frame: np.ndarray, scale: Tuple[float, float]) -> np.ndarray:
        """Return the cropped frame for this region."""

        left, top, width, height = self.config.box
        scale_x, scale_y = scale
        scaled_left = max(int(round(left * scale_x)), 0)
        scaled_top = max(int(round(top * scale_y)), 0)
        scaled_width = int(round(width * scale_x))
        scaled_height = int(round(height * scale_y))
        channels = frame.shape[2] if frame.ndim == 3 else 1
        if scaled_width <= 0 or scaled_height <= 0:
            return np.zeros((0, 0, channels), dtype=frame.dtype)

        right = min(scaled_left + scaled_width, frame.shape[1])
        bottom = min(scaled_top + scaled_height, frame.shape[0])
        return frame[scaled_top:bottom, scaled_left:right]


class RegionMap:
    """Collection of regions indexed by name."""

    def __init__(self, regions: Dict[str, RegionConfig]) -> None:
        self._regions = {name: Region(cfg) for name, cfg in regions.items()}
        self._scale: Tuple[float, float] = (1.0, 1.0)

    def __getitem__(self, key: str) -> Region:
        return self._regions[key]

    def update_scale(self, frame_shape: Tuple[int, int, int], reference_resolution: Tuple[int, int] | None) -> None:
        """Update scale factors based on the current frame shape."""

        height, width = frame_shape[0], frame_shape[1]
        if reference_resolution is None:
            self._scale = (1.0, 1.0)
            return

        ref_width, ref_height = reference_resolution
        if ref_width <= 0 or ref_height <= 0:
            self._scale = (1.0, 1.0)
            return

        scale_x = width / ref_width
        scale_y = height / ref_height
        self._scale = (scale_x, scale_y)

    def crops(self, frame: np.ndarray) -> Dict[str, np.ndarray]:
        """Return cropped regions for the given frame using the current scale."""

        return {
            name: region.extract(frame, self._scale)
            for name, region in self._regions.items()
        }

    def values(self) -> Iterable[Region]:
        return self._regions.values()

    def keys(self) -> Iterable[str]:
        return self._regions.keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self._regions)
