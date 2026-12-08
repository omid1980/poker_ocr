"""Command-line entry point for the poker OCR pipeline."""

from __future__ import annotations

import argparse
import logging

from pathlib import Path

from .config import AppConfig, CaptureConfig
from .calibration import run_calibration
from .calibration_gui import run_calibration_gui
from .async_pipeline.pipeline import AsyncPokerPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the poker table OCR pipeline against an scrcpy window.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=10,
        help="Number of frames to process before exiting (0 for infinite).",
    )
    parser.add_argument(
        "--flush",
        action="store_true",
        help="Flush events to disk after processing.",
    )
    parser.add_argument(
        "--device-id",
        type=str,
        default=None,
        help="ADB device serial to pass to scrcpy (e.g. ce0617161c72c70102).",
    )
    parser.add_argument(
        "--auto-launch",
        action="store_true",
        help="Launch scrcpy automatically using the provided device ID.",
    )
    parser.add_argument(
        "--max-fps",
        type=int,
        default=None,
        help="Override capture FPS limit (frames per second).",
    )
    parser.add_argument(
        "--window-title",
        type=str,
        default=None,
        help="Override the expected scrcpy window title.",
    )
    parser.add_argument(
        "--snapshots",
        action="store_true",
        help="Enable periodic snapshot saving.",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=str,
        default=None,
        help="Directory to store snapshot images (default: data/snapshots).",
    )
    parser.add_argument(
        "--snapshot-interval",
        type=float,
        default=None,
        help="Seconds between snapshots (default: 1.0).",
    )
    parser.add_argument(
        "--snapshot-no-crops",
        action="store_true",
        help="Skip saving cropped regions alongside full-frame snapshots.",
    )
    parser.add_argument(
        "--layout-name",
        type=str,
        default=None,
        help="Name used to load/save the layout JSON (stored as <device>__<name>.json).",
    )
    parser.add_argument(
        "--layout-file",
        type=str,
        default=None,
        help="Explicit layout JSON file to load or save.",
    )
    parser.add_argument(
        "--calibrate",
        nargs="*",
        help=(
            "Launch the interactive calibration tool and exit. "
            "Optionally supply region names or name:kind entries to guide the workflow."
        ),
    )
    parser.add_argument(
        "--calibrate-gui",
        nargs="*",
        help=(
            "Launch the calibration GUI (side panel with live frame preview). "
            "Optionally supply region names or name:kind entries."
        ),
    )
    return parser


def main(args: list[str] | None = None) -> None:
    parser = build_parser()
    options = parser.parse_args(args=args)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    capture_cfg = CaptureConfig()
    if options.window_title:
        capture_cfg.window_title = options.window_title
    if options.device_id:
        capture_cfg.device_id = options.device_id
    if options.auto_launch:
        capture_cfg.auto_launch = True
    if options.max_fps is not None and options.max_fps > 0:
        capture_cfg.max_fps = options.max_fps

    layout_name = options.layout_name.strip() if options.layout_name else None
    layout_path = Path(options.layout_file).expanduser() if options.layout_file else None

    config = AppConfig(capture=capture_cfg)
    config.layout_name = layout_name
    if layout_path:
        config.layout_path = layout_path
    if options.snapshots:
        config.snapshot.enabled = True
    if options.snapshot_dir or options.snapshot_interval is not None or options.snapshot_no_crops:
        config.snapshot.enabled = True
    if options.snapshot_dir:
        config.snapshot.directory = Path(options.snapshot_dir)
    if options.snapshot_interval is not None:
        config.snapshot.interval = max(options.snapshot_interval, 0.1)
    if options.snapshot_no_crops:
        config.snapshot.save_crops = False

    if options.calibrate is not None:
        if not config.capture.device_id:
            parser.error("--calibrate requires --device-id to be specified.")
        try:
            run_calibration(config=config, targets=options.calibrate)
        except KeyboardInterrupt:
            logging.info("Calibration cancelled by user.")
        except RuntimeError as exc:
            logging.error("Calibration failed: %s", exc)
        return

    if options.calibrate_gui is not None:
        if not config.capture.device_id:
            parser.error("--calibrate-gui requires --device-id to be specified.")
        try:
            result = run_calibration_gui(config=config, targets=options.calibrate_gui)
            if result:
                logging.info("Calibration saved to %s", result.output_path)
            else:
                logging.info("Calibration GUI closed without saving.")
        except Exception as exc:  # broad to surface GUI errors
            logging.error("Calibration GUI failed: %s", exc)
        return

    pipeline = AsyncPokerPipeline(config=config)
    logging.info("Starting pipeline with window=%s", pipeline.config.capture.window_title)

    max_frames = None if options.frames == 0 else options.frames
    try:
        for idx, data in enumerate(pipeline.stream(max_frames=max_frames), 1):
            logging.info("Frame %d: %s", idx, data)
    except KeyboardInterrupt:
        logging.info("Interrupted by user; stopping stream.")
    finally:
        if options.flush:
            pipeline.flush()


if __name__ == "__main__":
    main()
