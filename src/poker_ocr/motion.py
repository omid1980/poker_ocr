"""Motion detection module with smoothing similar to the legacy system."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, Mapping, Optional, Tuple

import cv2  # type: ignore
import numpy as np

SMOOTHING_WINDOW = 2


@dataclass(slots=True)
class MotionResult:
    """Outcome for a single seat."""

    state: str
    raw_score: float
    smoothed_score: float


class MotionTracker:
    """Track motion scores per seat and determine the acting player."""

    def __init__(self, seat_ids: Iterable[int], window: int = SMOOTHING_WINDOW) -> None:
        self.window = max(1, window)
        self.history: Dict[int, Deque[float]] = {seat: deque(maxlen=self.window) for seat in seat_ids}
        self.last_active: Optional[int] = None

    def update(
        self,
        current: Mapping[int, np.ndarray],
        previous: Mapping[int, np.ndarray],
        live_status: Mapping[int, str],
    ) -> Tuple[Optional[int], Dict[int, MotionResult]]:
        """Compute motion scores and return the current acting player."""

        results: Dict[int, MotionResult] = {}
        motion_scores: Dict[int, float] = {}

        for seat, frame in current.items():
            state = live_status.get(seat, "fold")
            if state == "fold":
                self.history.setdefault(seat, deque(maxlen=self.window)).clear()
                results[seat] = MotionResult(state="fold", raw_score=0.0, smoothed_score=0.0)
                continue

            prev_frame = previous.get(seat)
            if prev_frame is None:
                history = self.history.setdefault(seat, deque(maxlen=self.window))
                history.append(0.0)
                results[seat] = MotionResult(state="live", raw_score=0.0, smoothed_score=0.0)
                continue

            diff = cv2.absdiff(frame, prev_frame)
            gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            raw_score = float(np.std(gray))
            history = self.history.setdefault(seat, deque(maxlen=self.window))
            history.append(raw_score)
            smoothed = float(np.mean(history)) if history else raw_score
            motion_scores[seat] = smoothed
            results[seat] = MotionResult(state="live", raw_score=raw_score, smoothed_score=smoothed)

        if not motion_scores:
            self.last_active = None
            return None, results

        seat_candidates = sorted(motion_scores.items(), key=lambda item: item[1], reverse=True)
        best_seat, best_score = seat_candidates[0]
        runner_up = seat_candidates[1][1] if len(seat_candidates) > 1 else 0.0

        if best_score <= 0.0:
            self.last_active = None
            return None, results

        if self.last_active == best_seat:
            return self.last_active, results

        if self.last_active is not None:
            prev_score = motion_scores.get(self.last_active, 0.0)
            if prev_score > 0.0 and prev_score >= best_score:
                return self.last_active, results

        if best_score == runner_up:
            return self.last_active, results

        self.last_active = best_seat
        return best_seat, results


__all__ = ["MotionTracker", "MotionResult"]
