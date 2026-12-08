"""Worker that tracks poker street progression."""

from __future__ import annotations

from ..frame_queue import FramePacket, FrameQueue
from ..shared_state import SharedState
from ..workers.base import BaseWorker
from ...street_tracker import StreetTracker


class StreetWorker(BaseWorker):
    """Update current street (Preflop/Flop/Turn/River) using board crops."""

    def __init__(
        self,
        frame_queue: FrameQueue,
        shared_state: SharedState,
        stop_event,
        poll_interval: float = 0.1,
    ) -> None:
        super().__init__("StreetWorker", frame_queue, shared_state, stop_event, poll_interval)
        self.tracker = StreetTracker()

    def process(self, packet: FramePacket) -> None:
        street = self.tracker.update(packet.crops)
        self.shared_state.update(street=street, timestamp=packet.timestamp)


__all__ = ["StreetWorker"]
