"""Interactive calibration utility for defining region coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence
from types import ModuleType

import numpy as np

from .capture import FrameCapture, frame_generator
from .config import AppConfig, DEFAULT_REGION_LAYOUT, RegionConfig
from .layouts import load_device_layout, save_device_layout


@dataclass(slots=True)
class CalibrationResult:
    """Holds the calibrated regions and reference metadata."""

    regions: Dict[str, RegionConfig]
    reference_resolution: tuple[int, int]
    output_path: Path


def _ensure_cv2() -> ModuleType:
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "OpenCV (cv2) is required for calibration. Install 'opencv-python'."
        ) from exc
    return cv2


def parse_target_tokens(tokens: Sequence[str] | None) -> List[tuple[str, str | None]]:
    targets: List[tuple[str, str | None]] = []
    if not tokens:
        return targets
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            name, kind = token.split(":", 1)
            targets.append((name.strip(), kind.strip() or None))
        else:
            targets.append((token, None))
    return targets


def build_default_target_list(
    existing_regions: Dict[str, RegionConfig],
    player_count: int,
    hero_seat: int | None,
) -> List[tuple[str, str | None]]:
    targets: List[tuple[str, str | None]] = [(name, None) for name in existing_regions.keys()]

    common_defaults = [
        ("total_pot", "numeric"),
        ("game_variant", "text"),
        ("community_flop1", "card"),
        ("community_flop2", "card"),
        ("community_flop3", "card"),
        ("community_turn", "card"),
        ("community_river", "card"),
        ("flop", "numeric"),
        ("turn", "numeric"),
        ("river", "numeric"),
    ]
    targets.extend(common_defaults)

    seat_fields = [
        ("name", "text"),
        ("stack", "numeric"),
        ("bet", "numeric"),
        ("live", "icon"),
        ("vpip", "numeric"),
        ("button", "icon"),
        ("action", "text"),
    ]

    for seat in range(1, player_count + 1):
        prefix = f"seat{seat}"
        for suffix, kind in seat_fields:
            targets.append((f"{prefix}_{suffix}", kind))

    if hero_seat:
        hero_fields = [
            ("hero_card1", "card"),
            ("hero_card2", "card"),
            ("hero_action", "text"),
        ]
        for name, kind in hero_fields:
            targets.append((name, kind))

    seen: set[str] = set()
    unique_targets: List[tuple[str, str | None]] = []
    for name, kind in targets:
        if name in seen:
            continue
        seen.add(name)
        unique_targets.append((name, kind))
    return unique_targets


def _prompt_int(prompt: str, default: int, minimum: int, maximum: int) -> int:
    while True:
        try:
            raw = input(f"{prompt} [{default}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCalibration interrupted by user.")
            raise KeyboardInterrupt from None
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if value < minimum or value > maximum:
            print(f"Value must be between {minimum} and {maximum}.")
            continue
        return value


def _prompt_optional_int(prompt: str, minimum: int, maximum: int, default: int | None = None) -> int | None:
    default_label = f" [{default}]" if default is not None else ""
    while True:
        try:
            raw = input(f"{prompt}{default_label}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCalibration interrupted by user.")
            raise KeyboardInterrupt from None
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if value < minimum or value > maximum:
            print(f"Value must be between {minimum} and {maximum}.")
            continue
        return value


def save_layout(
    device_id: str,
    regions: Dict[str, RegionConfig],
    reference_resolution: tuple[int, int],
    layout_name: str | None = None,
    layout_path: Path | None = None,
) -> Path:
    return save_device_layout(
        device_id=device_id,
        regions=regions,
        reference_resolution=reference_resolution,
        layout_name=layout_name,
        layout_path=layout_path,
    )


def run_calibration(config: AppConfig, targets: Sequence[str] | None = None) -> CalibrationResult:
    """Run the interactive calibration workflow."""

    if not config.capture.device_id:
        raise ValueError("Calibration requires a device id (--device-id).")

    cv2 = _ensure_cv2()

    player_count = _prompt_int("Number of seats at the table", default=8, minimum=2, maximum=10)
    hero_seat = _prompt_optional_int(
        "Hero seat number (1-indexed, blank if unknown)",
        minimum=1,
        maximum=player_count,
        default=1,
    )

    if config.layout_path is None and config.layout_name is None:
        try:
            layout_input = input("Layout name to load/save (blank for default): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCalibration interrupted by user.")
            raise KeyboardInterrupt from None
        if layout_input:
            config.layout_name = layout_input
            config.layout_path = None

    layout = load_device_layout(
        config.capture.device_id,
        layout_name=config.layout_name,
        layout_path=config.layout_path,
    )
    regions: Dict[str, RegionConfig] = {}
    if layout and layout.regions:
        regions.update(layout.regions)
        if layout.reference_resolution:
            config.capture.reference_resolution = layout.reference_resolution
    elif config.regions:
        regions.update(config.regions)
    else:
        regions.update(DEFAULT_REGION_LAYOUT)

    frame = capture_single_frame(config.capture)

    display = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    window = "Poker OCR Calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.imshow(window, display)
    cv2.resizeWindow(window, min(display.shape[1], 1280), min(display.shape[0], 720))
    cv2.waitKey(1)

    print("=== Poker Table Calibration ===")
    print("Instructions:")
    print("  1. When prompted, confirm or edit the region name/kind.")
    print("  2. Draw a rectangle on the scrcpy frame and press ENTER/SPACE to accept.")
    print("     Press ESC to skip (keeps old box if one exists).")
    print("  3. After the predefined list you can keep adding new regions by name.")
    print("  4. Press Ctrl+C at any text prompt to abort. Close the window to finish.")

    target_list = parse_target_tokens(targets)
    if not target_list:
        target_list = build_default_target_list(regions, player_count, hero_seat)

    updated_regions: Dict[str, RegionConfig] = {}

    def calibrate_region(default_name: str, kind_override: str | None = None) -> None:
        try:
            name_input = input(f"\nRegion name [{default_name}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCalibration interrupted by user.")
            raise KeyboardInterrupt from None
        name = name_input or default_name
        if not name:
            print("Empty name supplied. Skipping.")
            return

        existing = regions.get(name) or regions.get(default_name)
        base_kind = kind_override or (existing.kind if existing else "generic")
        try:
            kind_input = input(f"Kind for '{name}' [{base_kind}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCalibration interrupted by user.")
            raise KeyboardInterrupt from None
        kind = kind_input or base_kind

        if existing:
            print(f"Existing box: {existing.box}")

        print("Draw region (ENTER/SPACE=accept, ESC=skip).")
        roi = cv2.selectROI(window, display, showCrosshair=True, fromCenter=False)
        x, y, w, h = (int(v) for v in roi)
        if w <= 0 or h <= 0:
            if existing:
                print("Skipped new selection; keeping existing box.")
                updated_regions[name] = RegionConfig(
                    name=name,
                    box=existing.box,
                    kind=kind,
                    preprocessing=dict(existing.preprocessing),
                )
            else:
                print("No box selected; region will be omitted.")
            return

        updated_regions[name] = RegionConfig(
            name=name,
            box=(x, y, w, h),
            kind=kind,
            preprocessing=dict(existing.preprocessing) if existing else {},
        )
        print(f"Saved '{name}' box {updated_regions[name].box} (kind={kind})")

    try:
        for default_name, kind in target_list:
            calibrate_region(default_name, kind)

        while True:
            try:
                user_input = input(
                    "\nAdd another region (blank to finish) [format name or name:kind]: "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nCalibration interrupted by user.")
                break
            if not user_input:
                break
            if ":" in user_input:
                name_part, kind_part = user_input.split(":", 1)
                calibrate_region(name_part.strip(), kind_part.strip() or None)
            else:
                calibrate_region(user_input.strip(), None)
    finally:
        cv2.destroyAllWindows()

    if not updated_regions:
        raise RuntimeError("No regions were captured; calibration aborted.")

    reference_resolution = (frame.shape[1], frame.shape[0])  # width, height
    config.regions = updated_regions
    config.capture.reference_resolution = reference_resolution

    output_path = save_layout(
        device_id=config.capture.device_id,
        regions=updated_regions,
        reference_resolution=reference_resolution,
        layout_name=config.layout_name,
        layout_path=config.layout_path,
    )

    result = CalibrationResult(
        regions=updated_regions,
        reference_resolution=reference_resolution,
        output_path=output_path,
    )
    print(f"\nCalibration saved to {output_path}")
    return result


def capture_single_frame(capture_config) -> np.ndarray:
    """Capture a single non-empty frame from the configured backend."""

    capture = FrameCapture(capture_config)
    frame: np.ndarray | None = None
    try:
        frame_iter = frame_generator(capture)
        for _ in range(60):
            candidate = next(frame_iter)
            if candidate is None or candidate.size == 0:
                continue
            if np.mean(candidate) < 1:
                continue
            frame = candidate
            break
        if frame is None:
            raise RuntimeError(
                "Could not capture a valid frame. Ensure the scrcpy window is visible and showing the table."
            )
        if getattr(capture_config, "auto_launch", False):
            capture_config.auto_launch = False
        return frame
    except StopIteration as exc:  # pragma: no cover - capture failure
        raise RuntimeError("Could not capture frame. Ensure scrcpy window is visible.") from exc
    finally:
        capture.close()
