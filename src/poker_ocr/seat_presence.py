"""Seat occupancy detection using edge density (no templates)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import numpy as np

DEFAULT_SEAT_OCCUPIED_THRESHOLD = 0.55
EDGE_THRESHOLD = 12.0


def load_seat_templates(
    layout_source: Path | None = None,
    layout_name: str | None = None,
    device_id: str | None = None,
    base_dir: Path | None = None,
) -> list:
    """Legacy compatibility stub; edge detection no longer requires templates."""

    return []


def detect_seat_presence(
    crops: Dict[str, np.ndarray],
    seat_numbers: Sequence[int],
    templates=None,
    edge_threshold: float = EDGE_THRESHOLD,
) -> Dict[int, float]:
    """Return occupancy scores (0..1+) for each seat using simple edge density."""

    scores: Dict[int, float] = {}
    if edge_threshold <= 0:
        edge_threshold = EDGE_THRESHOLD
    scale = edge_threshold * 1.5

    for seat in seat_numbers:
        key = f"seat{seat}_stack"
        image = crops.get(key)
        if image is None or image.size == 0:
            scores[seat] = 0.0
            continue
        score = _edge_score(image)
        normalized = min(1.0, max(0.0, score / scale))
        scores[seat] = float(normalized)

    return scores


def _edge_score(image: np.ndarray) -> float:
    gray = image.astype(np.float32)
    if gray.ndim == 3:
        gray = gray.mean(axis=2)
    if gray.size == 0:
        return 0.0
    dx = np.abs(gray[:, 1:] - gray[:, :-1])
    dy = np.abs(gray[1:, :] - gray[:-1, :])
    return float(dx.mean() + dy.mean())


__all__ = ["DEFAULT_SEAT_OCCUPIED_THRESHOLD", "EDGE_THRESHOLD", "load_seat_templates", "detect_seat_presence"]
