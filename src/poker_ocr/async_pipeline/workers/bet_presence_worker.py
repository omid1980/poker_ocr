"""Worker that flags whether a bet chip is present for each seat."""

from __future__ import annotations

from typing import Dict, Sequence

from ..frame_queue import FramePacket, FrameQueue
from ..shared_state import SharedState
from ..workers.base import BaseWorker
from ...bet_presence import BetPresenceDetector
from ...config import RegionConfig


class BetPresenceWorker(BaseWorker):
    """Detect bet presence without OCR."""

    def __init__(
        self,
        seat_numbers: Sequence[int],
        regions: Dict[str, RegionConfig],
        frame_queue: FrameQueue,
        shared_state: SharedState,
        stop_event,
        threshold: float = 0.015,
        poll_interval: float = 0.08,
    ) -> None:
        super().__init__("BetPresenceWorker", frame_queue, shared_state, stop_event, poll_interval)
        self.seat_numbers = list(seat_numbers)
        self.region_names = {
            seat: f"seat{seat}_bet"
            for seat in self.seat_numbers
            if f"seat{seat}_bet" in regions
        }
        self.detector = BetPresenceDetector(edge_ratio_threshold=threshold)

    def process(self, packet: FramePacket) -> None:
        if not self.region_names:
            return
        presence = {}
        for seat, region_name in self.region_names.items():
            crop = packet.crops.get(region_name)
            bet_present = self.detector.detect(crop) if crop is not None else False
            presence[seat] = bet_present
        if presence:
            self.shared_state.update(bet_presence=presence, timestamp=packet.timestamp)


__all__ = ["BetPresenceWorker"]
