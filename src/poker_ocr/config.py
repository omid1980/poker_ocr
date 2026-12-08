"""Configuration objects for the poker table OCR pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


Point = Tuple[int, int]
Box = Tuple[int, int, int, int]  # left, top, width, height


@dataclass(slots=True)
class CaptureConfig:
    """Settings that control how frames are captured."""

    window_title: str = "scrcpy"
    device_id: str | None = None
    auto_launch: bool = False
    scrcpy_executable: str = "scrcpy"
    startup_timeout: float = 10.0
    window_poll_interval: float = 0.25
    max_fps: int = 12
    downscale: float = 1.0  # Scaling factor applied after capture.
    reference_resolution: tuple[int, int] | None = None  # width, height


@dataclass(slots=True)
class OCRConfig:
    """Settings for the OCR backend."""

    engine: str = "easyocr"
    language: str = "eng"
    whitelist: str | None = None
    tesseract_cmd: str | None = "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
    use_four_color_deck: bool = True
    easyocr_gpu: bool = False
    change_threshold: float = 1.5


@dataclass(slots=True)
class RegionConfig:
    """Definition of an on-screen region that should be parsed."""

    name: str
    box: Box
    kind: str
    preprocessing: Dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class StorageConfig:
    """Settings for persisting parsed poker table events."""

    output_dir: Path = Path("data/poker_output/events")
    flush_interval: float = 1.0  # seconds
    rotate_logs: bool = False
    file_name: str = "events.jsonl"


@dataclass(slots=True)
class SnapshotConfig:
    """Settings for periodic snapshot capture."""

    enabled: bool = False
    directory: Path = Path("data/snapshots")
    interval: float = 0.25  # seconds between snapshots
    save_crops: bool = True
    prefix: str = "snapshot"


@dataclass(slots=True)
class AppConfig:
    """Main configuration entry point for the application."""

    capture: CaptureConfig = field(default_factory=CaptureConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    snapshot: SnapshotConfig = field(default_factory=SnapshotConfig)
    layout_name: str | None = None
    layout_path: Path | None = None
    regions: Dict[str, RegionConfig] = field(default_factory=dict)


DEFAULT_REGION_LAYOUT: Dict[str, RegionConfig] = {
    "hero_card1": RegionConfig(
        name="hero_card1",
        box=(490, 1030, 150, 160),
        kind="card",
        preprocessing={"contrast": 1.5, "grayscale": 1},
    ),
    "hero_card2": RegionConfig(
        name="hero_card2",
        box=(640, 1030, 150, 160),
        kind="card",
        preprocessing={"contrast": 1.5, "grayscale": 1},
    ),
    "community_cards": RegionConfig(
        name="community_cards",
        box=(330, 600, 660, 180),
        kind="cards",
        preprocessing={"contrast": 1.6, "grayscale": 1},
    ),
    "pot": RegionConfig(
        name="pot",
        box=(470, 560, 260, 60),
        kind="numeric",
        preprocessing={"contrast": 1.4, "grayscale": 1, "threshold": 150},
    ),
}
