"""Detector that checks if a bet chip image is present in front of a seat."""

from __future__ import annotations

from typing import Optional

import cv2  # type: ignore
import numpy as np


class BetPresenceDetector:
    """Detect bets by measuring edge density within the bet crop."""

    def __init__(self, edge_ratio_threshold: float = 0.015) -> None:
        if cv2 is None:
            raise RuntimeError("OpenCV is required for BetPresenceDetector.")
        self.edge_ratio_threshold = edge_ratio_threshold

    def detect(self, crop: np.ndarray) -> bool:
        """Return True if a bet appears to be present in the crop."""

        prepared = self._prepare_gray(crop)
        if prepared is None:
            return False
        edges = cv2.Canny(prepared, 30, 120)
        ratio = self._edge_ratio(edges)
        return ratio >= self.edge_ratio_threshold

    def _prepare_gray(self, image: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if image is None or image.size == 0:
            return None
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        # Slight blur to reduce noise
        return cv2.GaussianBlur(gray, (3, 3), 0)

    def _edge_ratio(self, edges: np.ndarray) -> float:
        if edges is None or edges.size == 0:
            return 0.0
        edge_pixels = np.count_nonzero(edges)
        total = edges.size
        return edge_pixels / total if total else 0.0


__all__ = ["BetPresenceDetector"]
