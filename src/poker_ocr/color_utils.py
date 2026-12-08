"""Shared helpers for colour-based template matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - OpenCV is optional
    cv2 = None


@dataclass(slots=True)
class LabColorProfile:
    """Summarised LAB statistics for a template."""

    mean: np.ndarray
    bright_threshold: float
    bright_ratio: float


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """Return an RGB uint8 view of the image."""

    if image.ndim == 2:
        rgb = np.stack([image] * 3, axis=-1)
    else:
        rgb = image
    if rgb.dtype != np.uint8:
        rgb = rgb.astype(np.uint8)
    return rgb


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Return a float32 grayscale view of the image."""

    if image.ndim == 2:
        gray = image.astype(np.float32)
    else:
        rgb = image.astype(np.float32)
        gray = 0.2989 * rgb[:, :, 0] + 0.5870 * rgb[:, :, 1] + 0.1140 * rgb[:, :, 2]
    return gray


def normalise_gray(array: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance normalisation for correlation."""

    arr = array.astype(np.float32, copy=False)
    mean = float(arr.mean())
    std = float(arr.std())
    arr = arr - mean
    if std > 1e-6:
        arr = arr / std
    return arr


def compute_lab_profile(image: np.ndarray) -> LabColorProfile | None:
    """Compute LAB statistics for a template image."""

    if cv2 is None:
        return None

    rgb = ensure_rgb(image)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0]

    threshold = float(np.percentile(L, 75))
    mask = L >= threshold

    if mask.sum() < 10:
        flat = L.reshape(-1)
        k = min(10, flat.size)
        idx = np.argpartition(flat, -k)[-k:]
        new_mask = np.zeros_like(flat, dtype=bool)
        new_mask[idx] = True
        mask = new_mask.reshape(L.shape)

    region = lab[mask]
    mean = region.mean(axis=0)
    bright_threshold = float(max(mean[0] - 12.0, 0.0))
    bright_ratio = float(mask.sum() / mask.size)

    return LabColorProfile(mean=mean, bright_threshold=bright_threshold, bright_ratio=bright_ratio)


def score_lab_profile(image: np.ndarray, profile: LabColorProfile | None) -> float | None:
    """Return similarity score (0..1) between a crop and a LAB profile."""

    if cv2 is None or profile is None:
        return None

    lab = cv2.cvtColor(ensure_rgb(image), cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0]
    mask = L >= profile.bright_threshold

    min_required = max(int(profile.bright_ratio * mask.size * 0.4), 3)
    coverage = int(mask.sum())
    if coverage < min_required:
        return 0.0

    region = lab[mask]
    mean = region.mean(axis=0)
    distance = float(np.linalg.norm(mean - profile.mean))
    color_score = max(0.0, 1.0 - distance / 40.0)

    ratio = coverage / mask.size
    ratio_score = max(0.0, min(1.0, ratio / max(profile.bright_ratio, 1e-3)))

    return float(max(0.0, min(1.0, 0.7 * color_score + 0.3 * ratio_score)))


def score_normalized_correlation(
    crop_gray: np.ndarray,
    template_normalized: np.ndarray,
) -> float:
    """Return similarity score based on normalised correlation (0..1)."""

    crop_norm = normalise_gray(crop_gray)
    template = template_normalized

    h = min(crop_norm.shape[0], template.shape[0])
    w = min(crop_norm.shape[1], template.shape[1])
    if h <= 0 or w <= 0:
        return 0.0

    crop_view = crop_norm[:h, :w]
    template_view = template[:h, :w]

    corr = float((crop_view * template_view).mean())
    return max(0.0, min(1.0, (corr + 1.0) * 0.5))


def estimate_blue_presence(image: np.ndarray) -> float:
    """Heuristic for cyan/blue coverage used for seat presence fallback."""

    rgb = ensure_rgb(image)
    if cv2 is None:
        blue = rgb[:, :, 2].astype(np.float32)
        green = rgb[:, :, 1].astype(np.float32)
        mask = (blue > green + 20) & (blue > 80)
        return float(mask.mean())

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = (
        (h >= 160) & (h <= 210) &
        (s >= 40) &
        (v >= 60)
    )
    return float(mask.mean())


