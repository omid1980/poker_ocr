"""Worker that detects the dealer button and assigns positions."""

from __future__ import annotations

from typing import Dict, Sequence

from ..frame_queue import FramePacket, FrameQueue
from ..shared_state import SharedState
from ..workers.base import BaseWorker
from ...positions import assign_positions, detect_dealer_button, load_dealer_templates


class DealerDetectionWorker(BaseWorker):
    """Detect dealer seat from button crops and update positions."""

    def __init__(
        self,
        seat_numbers: Sequence[int],
        frame_queue: FrameQueue,
        shared_state: SharedState,
        stop_event,
        layout_source,
        layout_name,
        device_id,
        poll_interval: float = 0.2,
    ) -> None:
        super().__init__("DealerWorker", frame_queue, shared_state, stop_event, poll_interval)
        self.seat_numbers = list(seat_numbers)
        self.templates = load_dealer_templates(
            layout_source=layout_source,
            layout_name=layout_name,
            device_id=device_id,
        )

    def process(self, packet: FramePacket) -> None:
        if not self.templates:
            return
        dealer = detect_dealer_button(packet.crops, self.seat_numbers, self.templates)
        if dealer is None:
            return
        positions = assign_positions(self.seat_numbers, dealer)
        self.shared_state.update(dealer=dealer, positions=positions, timestamp=packet.timestamp)


__all__ = ["DealerDetectionWorker"]
