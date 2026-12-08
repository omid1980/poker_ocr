"""Capture frame/crop snapshots without blocking the async pipeline."""

from __future__ import annotations

from datetime import datetime

from .frame_queue import FrameQueue, FramePacket
from ..snapshot import SnapshotWriter
from ..config import SnapshotConfig


class AsyncSnapshotManager:
    """Wrapper around SnapshotWriter that pulls frames from the shared queue."""

    def __init__(self, config: SnapshotConfig, frame_queue: FrameQueue) -> None:
        self.writer = SnapshotWriter(config)
        self.frame_queue = frame_queue
        self._last_timestamp: datetime | None = None

    def capture_latest(self) -> None:
        packet = self.frame_queue.get_latest(
            last_timestamp=self._last_timestamp,
            timeout=0.0,
        )
        if packet is None:
            return
        self._last_timestamp = packet.timestamp
        self.writer.maybe_save(packet.frame, packet.crops)


__all__ = ["AsyncSnapshotManager"]
