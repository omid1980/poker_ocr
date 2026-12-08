"""Worker responsible for seat presence detection using edge density."""

from __future__ import annotations

from typing import Sequence

from ..frame_queue import FramePacket, FrameQueue
from ..shared_state import SharedState
from ..workers.base import BaseWorker
from ...seat_presence import (
    DEFAULT_SEAT_OCCUPIED_THRESHOLD,
    EDGE_THRESHOLD,
    detect_seat_presence,
)


class SeatPresenceWorker(BaseWorker):
    """Evaluate seat occupancy scores on incoming frames."""

    def __init__(
        self,
        seat_numbers: Sequence[int],
        frame_queue: FrameQueue,
        shared_state: SharedState,
        stop_event,
        poll_interval: float = 0.05,
        threshold: float = EDGE_THRESHOLD,
    ) -> None:
        super().__init__("SeatPresenceWorker", frame_queue, shared_state, stop_event, poll_interval)
        self.seat_numbers = list(seat_numbers)
        self.threshold = threshold

    def process(self, packet: FramePacket) -> None:
        scores = detect_seat_presence(packet.crops, self.seat_numbers, edge_threshold=self.threshold)
        occupied = sum(1 for value in scores.values() if value >= DEFAULT_SEAT_OCCUPIED_THRESHOLD)
        self.shared_state.update(
            seat_presence=scores,
            edge_occupied_count=occupied,
            timestamp=packet.timestamp,
        )


__all__ = ["SeatPresenceWorker"]
