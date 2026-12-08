"""Thread-safe frame queue with drop-tail semantics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import threading
import time
from typing import Deque, Dict, Optional

import numpy as np


@dataclass(slots=True)
class FramePacket:
    """Container for a captured frame and its derived crops."""

    frame: np.ndarray
    crops: Dict[str, np.ndarray]
    timestamp: datetime


class FrameQueue:
    """Queue that favours newest frames and drops the oldest when full."""

    def __init__(self, maxlen: int = 6) -> None:
        self.maxlen = max(1, maxlen)
        self._frames: Deque[FramePacket] = deque()
        self._condition = threading.Condition()
        self._closed = False

    def push(self, packet: FramePacket) -> None:
        """Add a new frame packet, removing the oldest if necessary."""

        with self._condition:
            if len(self._frames) >= self.maxlen:
                self._frames.popleft()
            self._frames.append(packet)
            self._condition.notify_all()

    def get_latest(
        self,
        last_timestamp: Optional[datetime] = None,
        timeout: Optional[float] = None,
    ) -> Optional[FramePacket]:
        """Return the most recent frame newer than `last_timestamp`."""

        end_time = None if timeout is None else time.perf_counter() + max(timeout, 0.0)
        with self._condition:
            while True:
                if self._closed:
                    return None
                packet = self._frames[-1] if self._frames else None
                if packet and (last_timestamp is None or packet.timestamp > last_timestamp):
                    return packet
                if timeout is not None:
                    remaining = end_time - time.perf_counter()
                    if remaining <= 0:
                        return None
                    self._condition.wait(timeout=remaining)
                else:
                    self._condition.wait()

    def close(self) -> None:
        """Wake any waiting threads and prevent further waits."""

        with self._condition:
            self._closed = True
            self._condition.notify_all()


__all__ = ["FramePacket", "FrameQueue"]
