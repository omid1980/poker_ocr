"""Worker that reads stack values via OCR."""

from __future__ import annotations

import re
from typing import Dict, Sequence

from ..frame_queue import FramePacket, FrameQueue
from ..shared_state import SharedState
from ..workers.base import BaseWorker
from ...config import RegionConfig
from ...ocr import OCRPipeline

STACK_VALUE_RE = re.compile(r"(\d+[.,]\d+|\d+|[.,]\d+)")


def _parse_numeric_value(text: str) -> float | None:
    if not text:
        return None
    match = STACK_VALUE_RE.search(text)
    if not match:
        return None
    value = match.group(1)
    if value.startswith((".", ",")):
        value = "0" + value
    value = value.replace(",", ".")
    try:
        return round(float(value), 1)
    except ValueError:
        return None


class StackWorker(BaseWorker):
    """Continuously OCR seat stack regions and publish structured values."""

    def __init__(
        self,
        seat_numbers: Sequence[int],
        regions: Dict[str, RegionConfig],
        ocr: OCRPipeline,
        frame_queue: FrameQueue,
        shared_state: SharedState,
        stop_event,
        poll_interval: float = 0.06,
    ) -> None:
        super().__init__("StackWorker", frame_queue, shared_state, stop_event, poll_interval)
        self.seat_numbers = list(seat_numbers)
        self.ocr = ocr
        self.region_configs = {
            f"seat{seat}_stack": regions[f"seat{seat}_stack"]
            for seat in self.seat_numbers
            if f"seat{seat}_stack" in regions
        }

    def process(self, packet: FramePacket) -> None:
        if not self.region_configs:
            return
        crops = {
            name: packet.crops.get(name)
            for name in self.region_configs.keys()
            if packet.crops.get(name) is not None
        }
        if not crops:
            return
        texts = self.ocr.run(crops, self.region_configs)
        values = {}
        for seat in self.seat_numbers:
            text = texts.get(f"seat{seat}_stack", "")
            parsed = _parse_numeric_value(text)
            if parsed is not None:
                values[seat] = parsed
        if values:
            self.shared_state.update(stacks=values, timestamp=packet.timestamp)


__all__ = ["StackWorker"]
