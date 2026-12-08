"""Live state tracker driven by bet/motion/live data."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from .hand_tracker import HandPlayer


MOTION_THRESHOLD = 5.0
BET_EPS = 0.05
STACK_EPS = 0.5
POSITION_ORDER = [
    "SB",
    "BB",
    "UTG",
    "UTG+1",
    "UTG+2",
    "UTG+3",
    "LJ",
    "HJ",
    "CO",
    "BTN",
]
RAISE_LABELS = ["Bet", "Raise", "3-Bet", "4-Bet", "5-Bet"]


@dataclass
class SeatActionState:
    seat: int
    position: str = ""
    stack: float | None = None
    status: str = ""
    motion: float = 0.0
    last_bet: float = 0.0
    has_acted: bool = False
    actions: List[str] = field(default_factory=list)
    last_action: Optional[str] = None


class LiveStateTracker:
    """Track actions per street using bet/motion/live data."""

    def __init__(self, profile_key: str | None = None) -> None:
        key = profile_key or "default"
        self.output_path = Path("data/poker_output/live_state") / f"{key}.json"
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self.current_dealer: int | None = None
        self.current_state: Dict = {}
        self.current_street: str = "Preflop"
        self.seat_states: Dict[int, SeatActionState] = {}
        self.raise_count: int = 0
        self.last_raise_amount: Optional[float] = None

    def update(
        self,
        dealer_seat: int | None,
        players: Sequence[HandPlayer],
        live_status: Mapping[int, str],
        motion_scores: Mapping[int, float],
        acting_seat: Optional[int],
        total_pot: float | None = None,
        street: str | None = None,
        bets: Mapping[int, float] | None = None,
    ) -> None:
        if dealer_seat is None:
            return

        if self.current_dealer is not None and dealer_seat != self.current_dealer:
            self.reset()

        self.current_dealer = dealer_seat
        street_name = street or self.current_street
        if street_name != self.current_street:
            self._start_new_street(street_name)

        order = self._build_action_order(players)
        bet_map = bets or {}

        for player in players:
            state = self.seat_states.setdefault(player.seat, SeatActionState(seat=player.seat))
            state.position = (player.position or "").upper()
            state.stack = player.stack if player.stack is not None else state.stack

        active_seats = {player.seat for player in players}
        for seat in list(self.seat_states.keys()):
            if seat not in active_seats:
                self.seat_states.pop(seat, None)

        for seat in order:
            state = self.seat_states.setdefault(seat, SeatActionState(seat=seat))
            status = live_status.get(seat, "empty")
            motion = motion_scores.get(seat, 0.0)
            bet_total = bet_map.get(seat, 0.0) or 0.0
            state.status = status
            state.motion = motion

            action = self._detect_action(state, status, motion, bet_total)
            if action:
                state.actions.append(action)
                state.last_action = action
                state.has_acted = True

        self._build_snapshot(dealer_seat, total_pot)

    def reset(self) -> None:
        self.current_dealer = None
        self.current_state = {}
        self.current_street = "Preflop"
        self.seat_states.clear()
        self.raise_count = 0
        self.last_raise_amount = None

    def _start_new_street(self, street: str) -> None:
        self.current_street = street
        self.raise_count = 0
        self.last_raise_amount = None
        for state in self.seat_states.values():
            state.has_acted = False
            state.last_bet = 0.0
            state.actions.clear()
            state.last_action = None

    def _build_action_order(self, players: Sequence[HandPlayer]) -> List[int]:
        position_map = {player.seat: (player.position or "").upper() for player in players}

        def sort_key(seat: int) -> tuple[int, int]:
            pos = position_map.get(seat, "")
            try:
                pos_index = POSITION_ORDER.index(pos)
            except ValueError:
                pos_index = len(POSITION_ORDER) + seat
            return pos_index, seat

        return [seat for seat in sorted(position_map.keys(), key=sort_key)]

    def _detect_action(
        self,
        state: SeatActionState,
        status: str,
        motion: float,
        bet_total: float,
    ) -> Optional[str]:
        if status == "fold" and state.last_action != "Fold":
            return "Fold"

        delta = bet_total - state.last_bet
        if delta > BET_EPS:
            state.last_bet = bet_total
            label = self._classify_bet(delta)
            if state.stack is not None and state.stack <= STACK_EPS:
                label = "All-in"
            return label

        if motion > MOTION_THRESHOLD and not state.has_acted:
            return "Check"

        return None

    def _classify_bet(self, delta: float) -> str:
        if self.last_raise_amount is None:
            self.last_raise_amount = max(delta, BET_EPS)
            self.raise_count = 1
            return "Bet"

        tolerance = max(0.2, 0.05 * self.last_raise_amount)
        if abs(delta - self.last_raise_amount) <= tolerance:
            return "Call"

        self.raise_count += 1
        index = min(self.raise_count, len(RAISE_LABELS)) - 1
        label = RAISE_LABELS[index]
        self.last_raise_amount = delta
        return label

    def _build_snapshot(self, dealer_seat: int, total_pot: float | None) -> None:
        players_lines: List[str] = []
        for seat, state in sorted(self.seat_states.items(), key=lambda item: item[0]):
            position = state.position or ""
            stack_value = 0.0 if state.stack is None else state.stack
            line = (
                f"seat {seat}:  | "
                f"stack {stack_value:.2f} | "
                f"motion {state.motion:.2f} | "
                f"position {position} | "
                f"status {state.status}"
            )
            actions = ", ".join(state.actions) if state.actions else ""
            players_lines.append(line)
            players_lines.append(f"  actions: {actions}")

        self.current_state = {
            "street": self.current_street,
            "dealer": dealer_seat,
            "timestamp": datetime.utcnow().isoformat(),
            "players": players_lines,
            "total_pot": f"{total_pot:.2f}" if total_pot is not None else "",
        }
        self._persist()

    def _persist(self) -> None:
        try:
            with self.output_path.open("w", encoding="utf8") as f:
                json.dump(self.current_state, f, ensure_ascii=False, indent=2)
                f.write("\n")
        except OSError as exc:
            import logging
            logging.getLogger(__name__).warning(f"Failed to write live state: {exc}")


__all__ = ["LiveStateTracker"]
