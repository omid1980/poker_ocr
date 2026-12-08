"""Worker that tracks motion-based acting hints."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from ..frame_queue import FramePacket, FrameQueue
from ..shared_state import SharedState
from ..workers.base import BaseWorker
from ...motion import MotionTracker, MotionResult


class MotionWorker(BaseWorker):
    """Continuously evaluate seat motion to surface acting hints."""

    def __init__(
        self,
        seat_numbers: Sequence[int],
        frame_queue: FrameQueue,
        shared_state: SharedState,
        stop_event,
        poll_interval: float = 0.03,
    ) -> None:
        super().__init__("MotionWorker", frame_queue, shared_state, stop_event, poll_interval)
        self.seat_numbers = list(seat_numbers)
        self.tracker = MotionTracker(self.seat_numbers)
        self._prev_frames: Dict[int, np.ndarray] = {}

    def process(self, packet: FramePacket) -> None:
        current_frames: Dict[int, np.ndarray] = {}
        for seat in self.seat_numbers:
            crop = packet.crops.get(f"seat{seat}_action")
            if crop is not None and crop.size:
                current_frames[seat] = crop.copy()

        if not current_frames:
            self._prev_frames = {}
            self.shared_state.update(
                motion={"acting_seat": None, "results": {}},
                timestamp=packet.timestamp,
            )
            return

        live_snapshot = self.shared_state.snapshot().get("live", {})
        live_map = {
            seat: ("live" if live_snapshot.get(seat, (0.0, False))[1] else "fold")
            for seat in self.seat_numbers
        }

        acting_seat, motion_results = self.tracker.update(
            current=current_frames,
            previous=self._prev_frames,
            live_status=live_map,
        )
        self._prev_frames = current_frames

        formatted = {
            seat: {
                "state": result.state,
                "raw": result.raw_score,
                "smoothed": result.smoothed_score,
            }
            for seat, result in motion_results.items()
        }
        self.shared_state.update(
            motion={"acting_seat": acting_seat, "results": formatted},
            timestamp=packet.timestamp,
        )


__all__ = ["MotionWorker"]
