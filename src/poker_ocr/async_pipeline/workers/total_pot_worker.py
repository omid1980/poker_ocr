"""Worker that monitors total pot OCR readings."""

from __future__ import annotations

from typing import Dict

from ..frame_queue import FramePacket, FrameQueue
from ..shared_state import SharedState
from ..workers.base import BaseWorker
from ...config import RegionConfig
from ...ocr import OCRPipeline
from .stack_worker import _parse_numeric_value


class _ValueSmoother:
    def __init__(self, window_size: int = 3) -> None:
        self.window_size = max(1, window_size)
        self.values: list[float] = []

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.current()
        self.values.append(value)
        if len(self.values) > self.window_size:
            self.values.pop(0)
        return self.current()

    def current(self) -> float | None:
        if not self.values:
            return None
        return sum(self.values) / len(self.values)


class TotalPotWorker(BaseWorker):
    """Read and smooth the total pot value."""

    def __init__(
        self,
        regions: Dict[str, RegionConfig],
        ocr: OCRPipeline,
        frame_queue: FrameQueue,
        shared_state: SharedState,
        stop_event,
        poll_interval: float = 0.08,
    ) -> None:
        super().__init__("TotalPotWorker", frame_queue, shared_state, stop_event, poll_interval)
        self.ocr = ocr
        self.region_config = regions.get("total_pot")
        self.smoother = _ValueSmoother(window_size=2)

    def process(self, packet: FramePacket) -> None:
        if self.region_config is None:
            return
        crop = packet.crops.get("total_pot")
        if crop is None:
            return
        texts = self.ocr.run({"total_pot": crop}, {"total_pot": self.region_config})
        parsed = _parse_numeric_value(texts.get("total_pot", ""))
        smoothed = self.smoother.update(parsed)
        if smoothed is not None:
            self.shared_state.update(pot=smoothed, timestamp=packet.timestamp)


__all__ = ["TotalPotWorker"]
