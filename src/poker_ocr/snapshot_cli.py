"""Standalone CLI for capturing table/crop snapshots without running the full pipeline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .capture import FrameCapture, frame_generator
from .config import AppConfig, CaptureConfig, DEFAULT_REGION_LAYOUT
from .layouts import load_device_layout
from .regions import RegionMap
from .snapshot import SnapshotWriter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture raw table/crop snapshots from the scrcpy window.",
    )
    parser.add_argument("--frames", type=int, default=20, help="Number of frames to capture (0 for infinite).")
    parser.add_argument("--device-id", type=str, help="ADB device serial passed to scrcpy.")
    parser.add_argument("--auto-launch", action="store_true", help="Launch scrcpy automatically.")
    parser.add_argument("--window-title", type=str, help="Explicit scrcpy window title.")
    parser.add_argument("--layout-name", type=str, help="Layout name (e.g. ce0617__S8_1).")
    parser.add_argument("--layout-file", type=str, help="Path to a layout JSON file.")
    parser.add_argument("--snapshot-dir", type=str, help="Directory for snapshot output.")
    parser.add_argument("--snapshot-interval", type=float, default=0.5, help="Seconds between captures.")
    parser.add_argument("--snapshot-no-crops", action="store_true", help="Skip saving cropped regions.")
    parser.add_argument("--max-fps", type=int, default=None, help="Limit capture FPS.")
    return parser


def main(args: list[str] | None = None) -> None:
    parser = build_parser()
    options = parser.parse_args(args)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    capture_cfg = CaptureConfig()
    if options.device_id:
        capture_cfg.device_id = options.device_id
    if options.auto_launch:
        capture_cfg.auto_launch = True
    if options.window_title:
        capture_cfg.window_title = options.window_title
    if options.max_fps and options.max_fps > 0:
        capture_cfg.max_fps = options.max_fps

    config = AppConfig(capture=capture_cfg)
    config.snapshot.enabled = True
    config.snapshot.interval = max(options.snapshot_interval, 0.1)
    if options.snapshot_dir:
        config.snapshot.directory = Path(options.snapshot_dir)
    if options.snapshot_no_crops:
        config.snapshot.save_crops = False

    if options.layout_name:
        config.layout_name = options.layout_name
    layout_path = Path(options.layout_file).expanduser() if options.layout_file else None
    if layout_path:
        config.layout_path = layout_path

    layout = _apply_layout_overrides(config)

    region_map = RegionMap(config.regions or DEFAULT_REGION_LAYOUT.copy())
    writer = SnapshotWriter(config.snapshot)
    capture = FrameCapture(config.capture)

    max_frames = None if options.frames == 0 else options.frames
    logging.info(
        "Starting snapshot capture (device=%s, layout=%s, output=%s)",
        config.capture.device_id,
        layout.source if layout else None,
        config.snapshot.directory,
    )
    try:
        for idx, frame in enumerate(frame_generator(capture), 1):
            region_map.update_scale(frame.shape, config.capture.reference_resolution)
            crops = region_map.crops(frame)
            writer.maybe_save(frame, crops)
            if max_frames is not None and idx >= max_frames:
                break
    except KeyboardInterrupt:
        logging.info("Snapshot capture interrupted by user.")
    finally:
        capture.close()


def _apply_layout_overrides(config: AppConfig):
    layout = None
    device_id = config.capture.device_id or ""
    try:
        if device_id:
            layout = load_device_layout(
                device_id=device_id,
                layout_name=config.layout_name,
                layout_path=config.layout_path,
            )
    except Exception:
        layout = None

    if layout:
        if layout.reference_resolution:
            config.capture.reference_resolution = layout.reference_resolution
        if layout.regions:
            config.regions = layout.regions

    if not config.regions:
        config.regions = DEFAULT_REGION_LAYOUT.copy()

    return layout


if __name__ == "__main__":
    main()
