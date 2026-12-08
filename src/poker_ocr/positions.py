"""Utilities for assigning poker table positions based on dealer button detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image  # type: ignore

from .color_utils import (
    LabColorProfile,
    compute_lab_profile,
    ensure_rgb,
    normalise_gray,
    score_lab_profile,
    score_normalized_correlation,
    to_grayscale,
)


LOGGER = logging.getLogger(__name__)

TEMPLATE_ROOT = Path("config/templates")


POSITION_ORDER: Dict[int, List[str]] = {
    2: ["BTN", "BB"],
    3: ["BTN", "SB", "BB"],
    4: ["BTN", "SB", "BB", "UTG"],
    5: ["BTN", "SB", "BB", "UTG", "CO"],
    6: ["BTN", "SB", "BB", "UTG", "HJ", "CO"],
    7: ["BTN", "SB", "BB", "UTG", "UTG+1", "HJ", "CO"],
    8: ["BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "HJ", "CO"],
    9: ["BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO"],
    10: ["BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "UTG+3", "LJ", "HJ", "CO"],
}


@dataclass(slots=True)
class DealerTemplate:
    """Template image used to identify the dealer button."""

    shape: tuple[int, int]  # (height, width)
    source: Path
    normalized_gray: np.ndarray
    color_profile: LabColorProfile | None


def load_dealer_templates(
    layout_source: Path | None = None,
    layout_name: str | None = None,
    device_id: str | None = None,
    base_dir: Path | None = None,
) -> List[DealerTemplate]:
    """Load dealer button templates from disk based on layout metadata."""

    root = base_dir or TEMPLATE_ROOT
    candidate_dirs: List[Path] = []

    def _add_candidate(name: str | None) -> None:
        if not name:
            return
        sanitized = Path(name).stem
        if sanitized:
            candidate_dirs.append(root / sanitized)

    if layout_source:
        _add_candidate(layout_source.stem)
        _add_candidate(layout_source.name)
    _add_candidate(layout_name)
    _add_candidate(device_id)
    candidate_dirs.append(root / "default")

    templates: List[DealerTemplate] = []
    seen_paths: set[Path] = set()
    for directory in candidate_dirs:
        search_roots: List[Path] = []
        button_dir = directory / "button"
        if button_dir.exists():
            search_roots.append(button_dir)
        if directory.exists():
            search_roots.append(directory)
        for base in search_roots:
            for path in sorted(base.glob("*.png")):
                if path in seen_paths:
                    continue
                try:
                    image = Image.open(path).convert("RGB")
                except OSError:
                    LOGGER.warning("Failed to load template %s", path)
                    continue
                rgb = np.array(image, dtype=np.uint8)
                gray = to_grayscale(rgb)
                templates.append(
                    DealerTemplate(
                        shape=gray.shape,
                        source=path,
                        normalized_gray=normalise_gray(gray),
                        color_profile=compute_lab_profile(rgb),
                    )
                )
                seen_paths.add(path)

    if templates:
        LOGGER.info("Loaded %d dealer button template(s): %s", len(templates), ", ".join(str(t.source) for t in templates))
    else:
        LOGGER.debug("No dealer button templates found under %s", root)

    return templates


def detect_dealer_button(
    crops: Dict[str, np.ndarray],
    seat_numbers: Sequence[int],
    templates: Sequence[DealerTemplate] | None = None,
) -> int | None:
    """Return the seat index that has the dealer button, or None if not detected."""

    seat_scores = score_dealer_candidates(crops, seat_numbers, templates)
    if not seat_scores:
        if not templates:
            LOGGER.debug("Dealer detection skipped: no templates available.")
        else:
            LOGGER.warning("Dealer detection failed: no template matched the provided crops.")
        return None

    dealer_seat, best_score = max(seat_scores.items(), key=lambda item: item[1])
    other_scores = [value for seat, value in seat_scores.items() if seat != dealer_seat]
    best_percent = _score_to_percent(best_score)
    margin_percent = (
        best_percent - _score_to_percent(max(other_scores)) if other_scores else best_percent
    )

    if best_percent < 55.0 or margin_percent < 2.0:
        LOGGER.debug(
            "Dealer detection inconclusive (best %.1f%%, margin %.1f%%); rejecting.",
            best_percent,
            margin_percent,
        )
        return None

    return dealer_seat


def assign_positions(seat_numbers: Sequence[int], dealer_seat: int) -> Dict[int, str]:
    """Return mapping of seat index to position labels based on dealer seat."""

    sorted_seats = sorted(seat_numbers)
    if dealer_seat not in sorted_seats:
        return {}

    count = len(sorted_seats)
    roles = POSITION_ORDER.get(count)
    if roles is None:
        roles = _build_generic_roles(count)

    dealer_index = sorted_seats.index(dealer_seat)
    ordered_seats = sorted_seats[dealer_index:] + sorted_seats[:dealer_index]

    assignments: Dict[int, str] = {}
    for seat, role in zip(ordered_seats, roles):
        assignments[seat] = role
    return assignments


def _build_generic_roles(count: int) -> List[str]:
    """Generate a generic list of position names for uncommon table sizes."""

    roles = ["BTN", "SB", "BB"]
    remaining = max(count - len(roles), 0)
    for idx in range(remaining):
        if idx == 0:
            roles.append("UTG")
        else:
            roles.append(f"UTG+{idx}")
    return roles[:count]


def score_dealer_candidates(
    crops: Dict[str, np.ndarray],
    seat_numbers: Sequence[int],
    templates: Sequence[DealerTemplate] | None = None,
) -> Dict[int, float]:
    """Return template similarity scores (0..1) for each seat button."""

    scores: Dict[int, float] = {}
    if not templates:
        return scores

    for seat in seat_numbers:
        key = f"seat{seat}_button"
        image = crops.get(key)
        if image is None or image.size == 0:
            continue
        gray = to_grayscale(image)
        rgb = ensure_rgb(image)
        best: float | None = None
        for template in templates:
            score = _compare_with_template(rgb, gray, template)
            if score is None:
                continue
            if best is None or score > best:
                best = score
        if best is not None:
            scores[seat] = float(np.clip(best, 0.0, 1.0))
    return scores




def _score_to_percent(score: float) -> float:
    """Convert a 0..1 similarity score to 0..100%."""

    return max(0.0, min(100.0, score * 100.0))


def _compare_with_template(
    crop_rgb: np.ndarray,
    crop_gray: np.ndarray,
    template: DealerTemplate,
) -> float | None:
    """Return similarity score between crop and template."""

    color_score = score_lab_profile(crop_rgb, template.color_profile)
    corr_score = score_normalized_correlation(crop_gray, template.normalized_gray)

    if color_score is None:
        return corr_score

    return max(color_score, corr_score)





