"""Helpers for detecting live player indicators via template matching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

from .color_utils import (
    LabColorProfile,
    compute_lab_profile,
    ensure_rgb,
    normalise_gray,
    score_lab_profile,
    score_normalized_correlation,
    to_grayscale,
)

try:
    _BILINEAR = Image.Resampling.BILINEAR  # type: ignore[attr-defined]
except AttributeError:  # pragma: no cover - Pillow < 9
    _BILINEAR = Image.BILINEAR


@dataclass(slots=True)
class LiveTemplate:
    """Template image used to determine whether a seat is active/live."""

    source: Path
    shape: tuple[int, int]
    gray: np.ndarray
    normalized_gray: np.ndarray
    color_profile: LabColorProfile | None


def _candidate_directories(
    layout_source: Path | None,
    layout_name: str | None,
    device_id: str | None,
    base_dir: Path,
) -> List[Path]:
    root = base_dir.resolve()
    candidates: List[Path] = []

    def add(name: str | None) -> None:
        if not name:
            return
        stem = Path(name).stem
        if stem:
            candidates.append(root / stem)
        if Path(name).suffix:
            candidates.append(root / name)

    if layout_source:
        add(layout_source.stem)
        add(layout_source.name)
    add(layout_name)
    add(device_id)
    candidates.append(root / "default")
    return candidates


def load_live_templates(
    seat_numbers: Sequence[int],
    layout_source: Path | None = None,
    layout_name: str | None = None,
    device_id: str | None = None,
    base_dir: Path | None = None,
) -> Dict[int, List[LiveTemplate]]:
    """Load live-indicator templates; allow per-seat variants."""

    root = base_dir or Path("config/templates")
    seat_templates: Dict[int, List[LiveTemplate]] = {seat: [] for seat in seat_numbers}
    generic_templates: List[LiveTemplate] = []
    seen: set[Path] = set()

    def _load_template(path: Path) -> LiveTemplate | None:
        try:
            image = Image.open(path).convert("RGB")
        except OSError:
            return None
        rgb = np.array(image, dtype=np.uint8)
        gray = to_grayscale(rgb)
        return LiveTemplate(
            source=path,
            shape=gray.shape,
            gray=gray,
            normalized_gray=normalise_gray(gray),
            color_profile=compute_lab_profile(rgb),
        )

    for directory in _candidate_directories(layout_source, layout_name, device_id, root):
        search_roots: List[Path] = []
        live_dir = directory / "live"
        if live_dir.exists():
            search_roots.append(live_dir)
        if directory.exists():
            search_roots.append(directory)
        for base in search_roots:
            for path in sorted(base.glob("live*.png")):
                if path in seen:
                    continue
                template = _load_template(path)
                if template is None:
                    continue
                seat = _extract_seat_index(path.stem)
                if seat is not None and seat in seat_templates:
                    seat_templates[seat].append(template)
                else:
                    generic_templates.append(template)
                seen.add(path)

        candidate = directory / "live.png"
        if candidate.exists() and candidate not in seen:
            template = _load_template(candidate)
            if template is not None:
                generic_templates.append(template)
            seen.add(candidate)

    primary_template = None
    if generic_templates:
        primary_template = generic_templates[0]
        generic_templates = [primary_template]

    if primary_template is not None:
        for seat in seat_numbers:
            seat_templates[seat] = [primary_template]
    else:
        for seat in seat_numbers:
            if seat_templates[seat]:
                seat_templates[seat] = [seat_templates[seat][0]]

    return seat_templates


def _extract_seat_index(stem: str) -> int | None:
    for token in stem.split("_"):
        if token.lower().startswith("seat"):
            suffix = token[4:]
            if suffix.isdigit():
                return int(suffix)
    return None


def detect_live_status(
    crops: Dict[str, np.ndarray],
    seat_numbers: Sequence[int],
    seat_templates: Mapping[int, Sequence[LiveTemplate]] | None,
    threshold: float = 0.95,
) -> Dict[int, tuple[float, bool]]:
    """Compare live-indicator crops against the template and return scores."""

    results: Dict[int, tuple[float, bool]] = {}
    if not seat_templates:
        for seat in seat_numbers:
            results[seat] = (0.0, False)
        return results

    use_cv2 = cv2 is not None

    for seat in seat_numbers:
        key = f"seat{seat}_live"
        image = crops.get(key)
        if image is None or image.size == 0:
            results[seat] = (0.0, False)
            continue

        gray = to_grayscale(image).astype(np.float32, copy=False)

        templates_for_seat = seat_templates.get(seat) if seat_templates else None
        if not templates_for_seat:
            templates_for_seat = []

        require_color = any(template.color_profile is not None for template in templates_for_seat)
        rgb = ensure_rgb(image) if require_color else None

        best = 0.0

        for template in templates_for_seat:
            if use_cv2 and gray.shape[0] >= template.shape[0] and gray.shape[1] >= template.shape[1]:
                score = _score_match_template(gray, template.gray)
            else:
                scaled_gray = _resize_to_shape(gray, template.shape)
                lab_score = 0.0
                if require_color and template.color_profile is not None and rgb is not None:
                    scaled_rgb = _resize_rgb(rgb, template.shape)
                    lab_score = score_lab_profile(scaled_rgb, template.color_profile) or 0.0
                corr = score_normalized_correlation(scaled_gray, template.normalized_gray)
                score = max(corr, lab_score)

            resized_template, binary_template = _cached_resized_template(template, gray.shape)
            diff = np.abs(gray - resized_template)
            mad_score = 1.0 - float(diff.mean()) / 255.0 if diff.size else 0.0
            mad_score = max(0.0, min(1.0, mad_score))
            bin_score = _binary_similarity_cached(gray, binary_template)

            score = max(score, mad_score, bin_score)
            best = max(best, score)

        score = float(best)
        is_live = score >= threshold
        results[seat] = (score, is_live)
    return results


def _score_match_template(crop_gray: np.ndarray, template_gray: np.ndarray) -> float:
    if cv2 is None:
        return 0.0
    crop = crop_gray.astype(np.float32, copy=False)
    templ = template_gray.astype(np.float32, copy=False)
    res = cv2.matchTemplate(crop, templ, cv2.TM_CCOEFF_NORMED)
    score = float(res.max()) if res.size else 0.0
    return max(0.0, min(1.0, score))


def _resize_to_shape(gray: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    target_h, target_w = shape
    if gray.shape == shape:
        return gray.astype(np.float32, copy=False)
    img = Image.fromarray(gray.astype(np.uint8))
    resized = img.resize((target_w, target_h), _BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def _resize_rgb(rgb: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    target_h, target_w = shape
    if rgb.shape[0] == target_h and rgb.shape[1] == target_w:
        return rgb.astype(np.uint8, copy=False)
    img = Image.fromarray(rgb.astype(np.uint8))
    resized = img.resize((target_w, target_h), _BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _binary_similarity(crop_gray: np.ndarray, template_gray: np.ndarray) -> float:
    crop = _binarize(crop_gray)
    templ = _binarize(template_gray)
    if crop.shape != templ.shape:
        templ = _resize_to_shape(templ, crop.shape)
    return float((crop == templ).mean()) if crop.size else 0.0


def _binarize(array: np.ndarray) -> np.ndarray:
    data = array.astype(np.float32, copy=False)
    threshold = float(data.mean())
    return (data >= threshold).astype(np.uint8)


_RESIZED_TEMPLATE_CACHE: Dict[Tuple[str, Tuple[int, int]], Tuple[np.ndarray, np.ndarray]] = {}


def _cached_resized_template(template: LiveTemplate, target_shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    key = (str(template.source), target_shape)
    cached = _RESIZED_TEMPLATE_CACHE.get(key)
    if cached is not None:
        return cached
    resized = _resize_to_shape(template.gray, target_shape)
    binary = _binarize(resized)
    cached_entry = (resized, binary)
    _RESIZED_TEMPLATE_CACHE[key] = cached_entry
    return cached_entry


def _binary_similarity_cached(crop_gray: np.ndarray, template_binary: np.ndarray) -> float:
    crop = _binarize(crop_gray)
    templ = template_binary
    if crop.shape != templ.shape:
        resized = _resize_to_shape(templ, crop.shape)
        templ = (resized >= 0.5).astype(np.uint8)
    return float((crop == templ).mean()) if crop.size else 0.0
