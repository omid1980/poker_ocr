"""Background frame grabber that feeds the shared frame queue."""

from __future__ import annotations

from datetime import datetime
from typing import Callable
import threading
import time

from .frame_queue import FramePacket, FrameQueue
from ..capture import FrameCapture, frame_generator
from ..regions import RegionMap


class FrameGrabber:
    """Capture frames on a dedicated thread and push them to the queue."""

    def __init__(
        self,
        capture_factory: Callable[[], FrameCapture],
        region_map: RegionMap,
        frame_queue: FrameQueue,
        reference_resolution: tuple[int, int] | None,
        target_fps: float = 20.0,
    ) -> None:
        self.capture_factory = capture_factory
        self.region_map = region_map
        self.frame_queue = frame_queue
        self.reference_resolution = reference_resolution
        self.target_fps = max(10.0, min(target_fps, 30.0))
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._capture: FrameCapture | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="FrameGrabber", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._capture is not None:
            self._capture.close()
            self._capture = None
        self.frame_queue.close()

    def _run(self) -> None:
        capture = self.capture_factory()
        self._capture = capture
        try:
            delay = 1.0 / self.target_fps
            next_tick = time.perf_counter()
            for frame in frame_generator(capture):
                if self._stop_event.is_set():
                    break
                timestamp = datetime.utcnow()
                self.region_map.update_scale(frame.shape, self.reference_resolution)
                crops = self.region_map.crops(frame)
                packet = FramePacket(frame=frame, crops=crops, timestamp=timestamp)
                self.frame_queue.push(packet)
                next_tick += delay
                sleep_for = next_tick - time.perf_counter()
                if sleep_for > 0:
                    time.sleep(sleep_for)
        finally:
            capture.close()
            self._capture = None
            self.frame_queue.close()


__all__ = ["FrameGrabber"]
