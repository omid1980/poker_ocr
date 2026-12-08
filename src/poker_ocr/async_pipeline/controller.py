"""Controller coordinating the asynchronous worker pipeline."""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from .frame_grabber import FrameGrabber
from .frame_queue import FrameQueue
from .shared_state import SharedState
from .state_writer import SharedStateJSONWriter
from .snapshot_manager import AsyncSnapshotManager
from .workers import (
    BetPresenceWorker,
    DealerDetectionWorker,
    LiveStatusWorker,
    MotionWorker,
    SeatPresenceWorker,
    StackWorker,
    StreetWorker,
    TotalPotWorker,
)
from ..bet_inference import BetInferenceEngine
from ..config import AppConfig, DEFAULT_REGION_LAYOUT
from ..ocr import OCRPipeline
from ..regions import RegionMap
from ..live_detector import load_live_templates
from ..capture import FrameCapture


class AsyncPipelineController:
    """Owns the frame grabber, workers, and merged snapshots."""

    def __init__(
        self,
        config: AppConfig,
        *,
        layout_source: Path | None = None,
        profile_key: str | None = None,
    ) -> None:
        self.config = config
        self._layout_source_override = layout_source
        self._profile_key_override = profile_key
        self.region_map = RegionMap(config.regions or DEFAULT_REGION_LAYOUT.copy())
        self.seat_numbers = self._extract_seat_numbers(self.region_map)
        self.frame_queue = FrameQueue(maxlen=8)
        self.shared_state = SharedState()
        self.stop_event = threading.Event()
        self.frame_grabber = FrameGrabber(
            capture_factory=lambda: FrameCapture(self.config.capture),
            region_map=self.region_map,
            frame_queue=self.frame_queue,
            reference_resolution=self.config.capture.reference_resolution,
            target_fps=float(max(10, min(self.config.capture.max_fps or 12, 30))),
        )
        profile_key = self._profile_key_override or self._discover_profile_key()
        self.state_writer = SharedStateJSONWriter(profile_key)
        self.bet_presence_writer = None
        self.bet_inference = BetInferenceEngine(self.seat_numbers, self.shared_state, bet_tracker=None)
        self.snapshot_manager = (
            AsyncSnapshotManager(self.config.snapshot, self.frame_queue)
            if getattr(self.config.snapshot, "enabled", False)
            else None
        )

        resolved_layout = self._layout_source()
        live_templates = load_live_templates(
            self.seat_numbers,
            layout_source=resolved_layout,
            layout_name=self.config.layout_name,
            device_id=self.config.capture.device_id,
        )

        stack_ocr = OCRPipeline(self.config.ocr)
        pot_ocr = OCRPipeline(self.config.ocr)

        regions = self.config.regions or DEFAULT_REGION_LAYOUT.copy()

        self.workers = [
            SeatPresenceWorker(
                seat_numbers=self.seat_numbers,
                frame_queue=self.frame_queue,
                shared_state=self.shared_state,
                stop_event=self.stop_event,
            ),
            LiveStatusWorker(
                seat_numbers=self.seat_numbers,
                templates=live_templates,
                frame_queue=self.frame_queue,
                shared_state=self.shared_state,
                stop_event=self.stop_event,
            ),
            MotionWorker(
                seat_numbers=self.seat_numbers,
                frame_queue=self.frame_queue,
                shared_state=self.shared_state,
                stop_event=self.stop_event,
            ),
            StackWorker(
                seat_numbers=self.seat_numbers,
                regions=regions,
                ocr=stack_ocr,
                frame_queue=self.frame_queue,
                shared_state=self.shared_state,
                stop_event=self.stop_event,
            ),
            TotalPotWorker(
                regions=regions,
                ocr=pot_ocr,
                frame_queue=self.frame_queue,
                shared_state=self.shared_state,
                stop_event=self.stop_event,
            ),
            StreetWorker(
                frame_queue=self.frame_queue,
                shared_state=self.shared_state,
                stop_event=self.stop_event,
            ),
        ]

        has_bet_regions = any(f"seat{seat}_bet" in regions for seat in self.seat_numbers)
        if has_bet_regions:
            self.workers.append(
                BetPresenceWorker(
                    seat_numbers=self.seat_numbers,
                    regions=regions,
                    frame_queue=self.frame_queue,
                    shared_state=self.shared_state,
                    stop_event=self.stop_event,
                )
            )

        self.workers.append(
            DealerDetectionWorker(
                seat_numbers=self.seat_numbers,
                frame_queue=self.frame_queue,
                shared_state=self.shared_state,
                stop_event=self.stop_event,
                layout_source=resolved_layout,
                layout_name=self.config.layout_name,
                device_id=self.config.capture.device_id,
            )
        )

        interval = getattr(self.config.snapshot, "interval", 0.25)
        self.snapshot_interval = max(0.05, float(interval or 0.25))
        self._snapshot_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._snapshot_thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the grabber, workers, and snapshot loop."""

        self.stop_event.clear()
        self.frame_grabber.start()
        for worker in self.workers:
            worker.start()
        if self._snapshot_thread is None or not self._snapshot_thread.is_alive():
            self._snapshot_thread = threading.Thread(
                target=self._run_snapshot_loop,
                name="AsyncSnapshotLoop",
                daemon=True,
            )
            self._snapshot_thread.start()

    def stop(self) -> None:
        """Stop all background threads."""

        self.stop_event.set()
        self.frame_grabber.stop()
        for worker in self.workers:
            worker.join(timeout=0.5)
        if self._snapshot_thread:
            self._snapshot_thread.join(timeout=0.5)

    def snapshot_stream(self) -> Iterable[Dict[str, Any]]:
        """Yield merged snapshots every ~50-100 ms."""

        self.start()
        try:
            while not self.stop_event.is_set():
                try:
                    snapshot = self._snapshot_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                yield snapshot
        finally:
            self.stop()

    def _run_snapshot_loop(self) -> None:
        while not self.stop_event.is_set():
            snapshot = self.shared_state.snapshot()
            self.bet_inference.handle_snapshot(snapshot)
            snapshot = self.shared_state.snapshot()
            self.state_writer.write(snapshot)
            if self.bet_presence_writer is not None:
                self.bet_presence_writer.write(snapshot)
            if self.snapshot_manager is not None:
                self.snapshot_manager.capture_latest()
            self._snapshot_queue.put(snapshot)
            time.sleep(self.snapshot_interval)

    def _discover_profile_key(self) -> str:
        if self._profile_key_override:
            return self._profile_key_override
        if self.config.layout_name:
            return Path(self.config.layout_name).stem
        if self.config.layout_path:
            return self.config.layout_path.stem
        if self.config.capture.device_id:
            return self.config.capture.device_id
        return "default"

    def _layout_source(self) -> Path | None:
        if self._layout_source_override:
            return self._layout_source_override
        if self.config.layout_path:
            return self.config.layout_path
        if self.config.layout_name:
            return Path(self.config.layout_name)
        return None

    @staticmethod
    def _extract_seat_numbers(region_map: RegionMap) -> List[int]:
        seats = set()
        for name in region_map.keys():
            if name.startswith("seat") and "_stack" in name:
                try:
                    index = int(name.split("_")[0].replace("seat", ""))
                except ValueError:
                    continue
                seats.add(index)
        return sorted(seats)


__all__ = ["AsyncPipelineController"]
