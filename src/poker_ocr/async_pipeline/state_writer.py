"""Utility for emitting SharedState snapshots as JSON files."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping


EMPTY_THRESHOLD = 0.4


class SharedStateJSONWriter:
    """Persist the latest snapshot in a human-friendly JSON structure."""

    def __init__(self, profile_key: str) -> None:
        self.output_path = Path("data/poker_output/async_state") / f"{profile_key}.json"
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.bet_history: Dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=12))
        self._current_bet: Dict[int, float] = {}
        self._last_dealer: int | None = None
        self._bet_active: Dict[int, bool] = {}

    def write(self, snapshot: Dict[str, Any]) -> None:
        dealer = snapshot.get("dealer")
        if isinstance(dealer, int) and dealer != self._last_dealer:
            self.bet_history.clear()
            self._current_bet = {}
            self._last_dealer = dealer
            self._bet_active = {}
        payload = self._format_snapshot(snapshot)
        try:
            with self.output_path.open("w", encoding="utf8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        except OSError:
            # Swallow filesystem errors to avoid disrupting the async loop.
            pass

    def _format_snapshot(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        seat_presence: Dict[int, float] = snapshot.get("seat_presence", {}) or {}
        live_data: Dict[int, Any] = snapshot.get("live", {}) or {}
        stacks: Dict[int, float] = snapshot.get("stacks", {}) or {}
        bets: Dict[int, float] = snapshot.get("bet", {}) or {}
        bet_presence: Dict[int, bool] = snapshot.get("bet_presence", {}) or {}
        positions: Dict[int, str] = snapshot.get("positions", {}) or {}

        motion_section = snapshot.get("motion") or {}
        motion_results: Dict[int, Any] = motion_section.get("results") or {}
        acting_seat = motion_section.get("acting_seat")

        street = snapshot.get("street", "Preflop")
        dealer = snapshot.get("dealer")
        ante_value = snapshot.get("ante", 0.0)
        pot_value = snapshot.get("pot")
        edge_count = snapshot.get("edge_occupied_count")
        if edge_count is not None:
            try:
                edge_count = int(edge_count)
            except (TypeError, ValueError):
                pass
        edge_count = snapshot.get("edge_occupied_count")
        occupied_count: int | None = None
        if edge_count is not None:
            try:
                occupied_count = int(edge_count)
            except (TypeError, ValueError):
                pass
        if occupied_count is None:
            temp_count = 0
            for presence in seat_presence.values():
                try:
                    value = float(presence)
                except (TypeError, ValueError):
                    continue
                if value >= EMPTY_THRESHOLD:
                    temp_count += 1
            occupied_count = temp_count

        live_count = 0
        for entry in live_data.values():
            if isinstance(entry, (list, tuple)) and len(entry) > 1:
                if bool(entry[1]):
                    live_count += 1
            elif isinstance(entry, Mapping):
                if bool(entry.get("is_live")):
                    live_count += 1
            elif isinstance(entry, bool):
                if entry:
                    live_count += 1

        seat_ids = sorted(
            {
                *seat_presence.keys(),
                *live_data.keys(),
                *stacks.keys(),
                *bets.keys(),
                *motion_results.keys(),
            }
        )

        self._update_bet_history(bets, bet_presence)

        seat_lines: list[str] = []
        for seat in seat_ids:
            presence = seat_presence.get(seat)
            live_entry = live_data.get(seat, (None, None))
            live_score = live_entry[0]
            is_live = live_entry[1]
            stack_value = stacks.get(seat)
            bet_value = bets.get(seat)
            motion_entry = motion_results.get(seat) or {}
            motion_raw = float(motion_entry.get("raw") or 0.0)
            motion_active = motion_raw > 0.0
            bet_present = bet_presence.get(seat)
            position = positions.get(seat, "")
            is_empty = presence is None or presence < EMPTY_THRESHOLD

            line1 = (
                f"seat {seat}: "
                f"pos={position or '-'} | "
                f"presence={self._fmt_float(presence)} | "
                f"live={'live' if is_live else 'fold'}({self._fmt_float(live_score)}) | "
                f"stack={self._fmt_float(stack_value)}"
            )
            line2 = (
                f"  bet_present={'yes' if bet_present else 'no'} | "
                f"motion_active={'true' if motion_active else 'false'} (raw={self._fmt_float(motion_raw)})"
            )
            seat_lines.append(line1)
            seat_lines.append(line2)
            bet_line = self._format_bet_history_line(seat, is_empty)
            seat_lines.append(bet_line)

        timestamp = snapshot.get("timestamp")
        if isinstance(timestamp, datetime):
            timestamp_str = timestamp.isoformat()
        else:
            timestamp_str = timestamp

        return {
            "timestamp": timestamp_str,
            "street": street,
            "live_count": live_count,
            "occupied_seats": occupied_count,
            "dealer": dealer,
            "ante": self._fmt_float(ante_value),
            "pot": self._fmt_float(pot_value),
            "acting_seat": acting_seat,
            "seats": seat_lines,
        }

    @staticmethod
    def _fmt_float(value: Any) -> str:
        if value is None:
            return "-"
        try:
            return f"{float(value):.1f}"
        except (TypeError, ValueError):
            return str(value)

    def _update_bet_history(self, bet_values: Dict[int, float], bet_presence: Dict[int, bool]) -> None:
        seats = set(bet_values.keys()) | set(bet_presence.keys()) | set(self._current_bet.keys())
        for seat in seats:
            is_present = bool(bet_presence.get(seat))
            numeric = self._coerce_float(bet_values.get(seat))
            if is_present:
                if numeric is not None and numeric > 0.0:
                    self._current_bet[seat] = numeric
                self._bet_active[seat] = True
            else:
                if self._bet_active.get(seat) and self._current_bet.get(seat, 0.0) > 0.0:
                    history = self.bet_history[seat]
                    value = self._current_bet[seat]
                    if not history or abs(history[0] - value) >= 0.01:
                        history.appendleft(value)
                self._current_bet[seat] = 0.0
                self._bet_active[seat] = False

        for seat in list(self.bet_history.keys()):
            self._current_bet.setdefault(seat, 0.0)

    @staticmethod
    def _coerce_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _format_bet_history_line(self, seat: int, is_empty: bool) -> str:
        if is_empty:
            return "  bets: empty"
        history = list(self.bet_history.get(seat, []))
        current_value = self._current_bet.get(seat, 0.0)
        line = f"  bets: {self._fmt_float(current_value)}"
        if history:
            tail_text = ", ".join(self._fmt_float(value) for value in history)
            line += f" | {tail_text}"
        return line

__all__ = ["SharedStateJSONWriter"]
