"""Base class for asynchronous workers."""

from __future__ import annotations

import logging
from datetime import datetime
import threading
from typing import Optional

from ..frame_queue import FrameQueue, FramePacket
from ..shared_state import SharedState


class BaseWorker:
    """Skeleton for module-specific workers."""

    def __init__(
        self,
        name: str,
        frame_queue: FrameQueue,
        shared_state: SharedState,
        stop_event: threading.Event,
        poll_interval: float = 0.05,
    ) -> None:
        self.name = name
        self.frame_queue = frame_queue
        self.shared_state = shared_state
        self.stop_event = stop_event
        self.poll_interval = poll_interval
        self._thread: threading.Thread | None = None
        self._last_timestamp: Optional[datetime] = None
        self._logger = logging.getLogger(f"poker_ocr.async.{name}")

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            packet = self.frame_queue.get_latest(
                last_timestamp=self._last_timestamp,
                timeout=self.poll_interval,
            )
            if packet is None:
                continue
            self._last_timestamp = packet.timestamp
            try:
                self.process(packet)
            except Exception:
                self._logger.exception("Worker %s failed while processing frame.", self.name)

    def process(self, packet: FramePacket) -> None:  # pragma: no cover - abstract hook
        raise NotImplementedError


__all__ = ["BaseWorker"]
