"""Worker that keeps seat live/fold state up to date."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

from ..frame_queue import FramePacket, FrameQueue
from ..shared_state import SharedState
from ..workers.base import BaseWorker
from ...live_detector import LiveTemplate, detect_live_status


class LiveStatusWorker(BaseWorker):
    """Run live-indicator detection independently from other modules."""

    def __init__(
        self,
        seat_numbers: Sequence[int],
        templates: Mapping[int, Sequence[LiveTemplate]] | None,
        frame_queue: FrameQueue,
        shared_state: SharedState,
        stop_event,
        threshold: float = 0.8,
        poll_interval: float = 0.05,
    ) -> None:
        super().__init__("LiveStatusWorker", frame_queue, shared_state, stop_event, poll_interval)
        self.seat_numbers = list(seat_numbers)
        self.templates = templates
        self.threshold = threshold

    def process(self, packet: FramePacket) -> None:
        results = detect_live_status(
            packet.crops,
            self.seat_numbers,
            self.templates,
            threshold=self.threshold,
        )
        self.shared_state.update(live=results, timestamp=packet.timestamp)


__all__ = ["LiveStatusWorker"]
