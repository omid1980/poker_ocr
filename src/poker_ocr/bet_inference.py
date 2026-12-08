"""Infer per-seat bet amounts using total pot deltas and bet presence signals."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional


class BetInferenceEngine:
    """Track bet amounts per seat based on total pot deltas and bet presence."""

    POT_EPS = 0.08
    SMALL_BLIND = 0.5
    BIG_BLIND = 1.0
    PRESENCE_THRESHOLD = 0.4

    def __init__(
        self,
        seat_numbers: List[int],
        shared_state,
        bet_tracker=None,
    ) -> None:
        self.seat_numbers = sorted(seat_numbers)
        self.shared_state = shared_state
        self.bet_tracker = bet_tracker
        self.current_bets: Dict[int, float] = {seat: 0.0 for seat in seat_numbers}
        self.last_pot: Optional[float] = None
        self.last_snapshot: Optional[datetime] = None
        self._last_emitted: Optional[Dict[int, float]] = None
        self.current_dealer: Optional[int] = None
        self.current_positions: Dict[int, str] = {}
        self.current_bet_presence: Dict[int, bool] = {seat: False for seat in seat_numbers}
        self.current_live: Dict[int, bool] = {seat: False for seat in seat_numbers}
        self._order_index: int = 0
        self.current_ante_value: float = 0.0
        self._prev_live_count: Optional[int] = None
        self._hand_pot_offset: float = 0.0
        self._blinds_assigned: bool = False

    def handle_snapshot(self, snapshot: Dict[str, object]) -> None:
        pot = snapshot.get("pot")
        bet_presence = snapshot.get("bet_presence")
        seat_presence = snapshot.get("seat_presence") or {}
        timestamp = snapshot.get("timestamp")
        if pot is None or bet_presence is None or not isinstance(bet_presence, dict):
            return

        pot_value = float(pot)
        ts = timestamp if isinstance(timestamp, datetime) else datetime.utcnow()
        dealer = snapshot.get("dealer")
        if isinstance(dealer, int):
            if self.current_dealer is not None and dealer != self.current_dealer:
                self._reset_round()
                self.current_dealer = dealer
                self._flush_bets(ts, force=True)
            else:
                self.current_dealer = dealer
        positions = snapshot.get("positions")
        if isinstance(positions, dict):
            self.current_positions = {int(seat): str(pos) for seat, pos in positions.items()}

        live_status = snapshot.get("live") or {}
        live_count = 0
        if isinstance(live_status, dict):
            for seat in self.seat_numbers:
                entry = live_status.get(seat) or live_status.get(str(seat))
                is_live = bool(entry[1]) if isinstance(entry, (list, tuple)) and len(entry) > 1 else False
                self.current_live[seat] = is_live
                if is_live:
                    live_count += 1
        else:
            self.current_live = {seat: True for seat in self.seat_numbers}
            live_count = len(self.seat_numbers)
        occupied_count = self._occupied_seat_count(seat_presence)
        self._maybe_update_ante(occupied_count, live_count, ts)

        if self.last_pot is None:
            self._hand_pot_offset = self.current_ante_value
        effective_pot = max(pot_value - self._hand_pot_offset, 0.0)

        if live_count <= 1:
            self._reset_round()
            self._flush_bets(ts, force=True)
            return

        if self.last_pot is not None and effective_pot + self.POT_EPS < self.last_pot:
            self._reset_round()

        prev_presence = self.current_bet_presence.copy()
        self.current_bet_presence = {
            seat: bool(bet_presence.get(seat) or bet_presence.get(str(seat), False))
            for seat in self.seat_numbers
        }
        for seat in self.seat_numbers:
            if not self.current_bet_presence.get(seat) and prev_presence.get(seat):
                self.current_bets[seat] = 0.0

        if self.last_pot is None:
            self._assign_initial_blinds()
            self.last_pot = effective_pot
            self._flush_bets(ts, force=True)
            return

        delta = effective_pot - self.last_pot
        if delta >= self.POT_EPS:
            self._assign_delta(delta)
        elif self.last_pot <= self.POT_EPS:
            self._assign_initial_blinds()

        self.last_pot = effective_pot
        self._flush_bets(ts)

    def _assign_delta(self, delta: float) -> None:
        seat = self._next_bettor()
        if seat is None:
            return
        self.current_bets[seat] = round(self.current_bets.get(seat, 0.0) + delta, 2)

    def _next_bettor(self) -> Optional[int]:
        order = self._seat_order()
        if not order:
            return None
        n = len(order)
        for i in range(n):
            idx = (self._order_index + i) % n
            seat = order[idx]
            if self.current_bet_presence.get(seat) and self.current_live.get(seat, True):
                self._order_index = (idx + 1) % n
                return seat
        seat = order[self._order_index]
        self._order_index = (self._order_index + 1) % n
        return seat

    def _seat_order(self) -> List[int]:
        dealer = self.current_dealer or self._dealer_from_positions()
        if dealer and dealer in self.seat_numbers:
            idx = self.seat_numbers.index(dealer)
            return self.seat_numbers[idx + 1 :] + self.seat_numbers[: idx + 1]
        return list(self.seat_numbers)

    TABLE_ANTE = 0.5

    def _assign_initial_blinds(self) -> None:
        if self._blinds_assigned:
            return
        order = self._seat_order()
        if len(order) < 2:
            return
        self.current_bets[order[0]] = self.SMALL_BLIND
        self.current_bets[order[1]] = self.BIG_BLIND
        self._order_index = 2 % len(order)
        self._blinds_assigned = True

    def _reset_round(self) -> None:
        self.current_bets = {seat: 0.0 for seat in self.seat_numbers}
        self.current_bet_presence = {seat: False for seat in self.seat_numbers}
        self.current_live = {seat: False for seat in self.seat_numbers}
        self._order_index = 0
        self.last_pot = None
        self._hand_pot_offset = 0.0
        self._blinds_assigned = False

    def _flush_bets(self, timestamp: datetime, force: bool = False) -> None:
        if not force and self.last_snapshot and self.current_bets == getattr(self, "_last_emitted", None):
            return
        bet_map = {seat: round(self.current_bets.get(seat, 0.0), 2) for seat in self.seat_numbers}
        self.shared_state.update(bet=bet_map, timestamp=timestamp)
        if self.bet_tracker is not None:
            self.bet_tracker.update(bet_map, timestamp)
        self._last_emitted = bet_map.copy()
        self.last_snapshot = timestamp

    def _dealer_from_positions(self) -> Optional[int]:
        for seat, role in self.current_positions.items():
            if role.upper() == "BTN":
                return seat
        return None

    def _maybe_update_ante(self, occupied_count: int, live_count: int, timestamp: datetime) -> None:
        previous = self._prev_live_count
        hand_ended = live_count <= 1 and (previous is None or previous > 1)
        if hand_ended:
            self.current_ante_value = self.TABLE_ANTE * max(occupied_count, 0)
            self.shared_state.update(ante=self.current_ante_value, timestamp=timestamp)
        self._prev_live_count = live_count

    def _occupied_seat_count(self, seat_presence: Dict[int, float]) -> int:
        if not isinstance(seat_presence, dict):
            return 0
        count = 0
        for seat in self.seat_numbers:
            value = seat_presence.get(seat) or seat_presence.get(str(seat))
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if numeric >= self.PRESENCE_THRESHOLD:
                count += 1
        return count


__all__ = ["BetInferenceEngine"]
