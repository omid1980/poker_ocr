"""Main orchestration pipeline."""

from __future__ import annotations

import json
import logging
import re
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from .capture import FrameCapture, frame_generator
from .config import AppConfig, DEFAULT_REGION_LAYOUT
from .events import EventLog, PokerEvent
from .layouts import load_device_layout
from .ocr import OCRPipeline
from .positions import (
    assign_positions,
    detect_dealer_button,
    load_dealer_templates,
    score_dealer_candidates,
)
from .hand_tracker import HandPlayer, HandTracker
from .seat_presence import (
    DEFAULT_SEAT_OCCUPIED_THRESHOLD,
    detect_seat_presence,
    load_seat_templates,
)
from .live_detector import detect_live_status, load_live_templates
from .action_detector import build_snapshots
from .action_detection import ActionDetectionModule, DetectedAction
from .motion import MotionTracker, MotionResult
from .action_status_log import ActionStatusLog
from .action_timeline import ActionTimelineWriter
from .live_state_tracker import LiveStateTracker
from .bet_tracker import BetTracker
from .street_tracker import StreetTracker
from .regions import RegionMap
from .snapshot import SnapshotWriter


STACK_VALUE_RE = re.compile(r"(\d+(?:[.,]\d+)?)")


def _parse_stack_value(text: str) -> float | None:
    if not text:
        return None
    match = STACK_VALUE_RE.search(text)
    if not match:
        return None
    value = match.group(1).replace(",", ".")
    try:
        return round(float(value), 2)
    except ValueError:
        return None


class StackSmoother:
    """Maintain a short rolling average of stack values per seat."""

    def __init__(self, window_size: int = 3) -> None:
        self.window_size = max(1, window_size)
        self.history: Dict[int, deque[float]] = {}

    def retain(self, active_seats: Iterable[int]) -> None:
        active = set(active_seats)
        for seat in list(self.history.keys()):
            if seat not in active:
                self.history.pop(seat, None)

    def update(self, seat: int, value: float | None) -> float | None:
        if value is None:
            return self.current(seat)
        bucket = self.history.setdefault(seat, deque(maxlen=self.window_size))
        bucket.append(value)
        return self._average(bucket)

    def current(self, seat: int) -> float | None:
        bucket = self.history.get(seat)
        if not bucket:
            return None
        return self._average(bucket)

    @staticmethod
    def _average(bucket: deque[float]) -> float | None:
        if not bucket:
            return None
        return sum(bucket) / len(bucket)


class ValueSmoother:
    """Maintain a simple rolling average for scalar values."""

    def __init__(self, window_size: int = 3) -> None:
        self.window_size = max(1, window_size)
        self.history: deque[float] = deque(maxlen=self.window_size)

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.current()
        self.history.append(value)
        return self.current()

    def current(self) -> float | None:
        if not self.history:
            return None
        return sum(self.history) / len(self.history)

    def reset(self) -> None:
        self.history.clear()


class PokerTablePipeline:
    """Coordinates frame capture, OCR, diffing, and persistence."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.layout_source: Path | None = None
        self.profile_key: str | None = None
        self.dealer_templates = []
        self._apply_device_overrides()
        self.layout_region_names: set[str] = set(self.config.regions.keys())
        if not self.config.regions:
            self.config.regions = DEFAULT_REGION_LAYOUT.copy()
            self.layout_region_names = set(self.config.regions.keys())
        else:
            for name, region in DEFAULT_REGION_LAYOUT.items():
                self.config.regions.setdefault(name, region)

        self.capture = FrameCapture(self.config.capture)
        self.ocr = OCRPipeline(self.config.ocr)
        self.region_map = RegionMap(self.config.regions)
        self.snapshots = SnapshotWriter(self.config.snapshot)
        self._snapshots_enabled = False
        self.event_log = EventLog(history=[])
        self._last_snapshot: Dict[str, str] = {}
        self.seat_numbers = self._extract_seat_numbers(self.config.regions)
        self.dealer_templates = load_dealer_templates(
            layout_source=self.layout_source,
            layout_name=self.config.layout_name,
            device_id=self.config.capture.device_id,
        )
        self.seat_presence_threshold = DEFAULT_SEAT_OCCUPIED_THRESHOLD
        self.seat_templates = load_seat_templates(
            layout_source=self.layout_source,
            layout_name=self.config.layout_name,
            device_id=self.config.capture.device_id,
        )
        self.live_templates = load_live_templates(
            self.seat_numbers,
            layout_source=self.layout_source,
            layout_name=self.config.layout_name,
            device_id=self.config.capture.device_id,
        )
        self.live_status_path = Path("data/poker_output/live_status/live_status.json")
        self.live_status_path.parent.mkdir(parents=True, exist_ok=True)
        self.action_detector = ActionDetectionModule(self.seat_numbers)
        profile_key = self.profile_key or self.config.capture.device_id or "default"
        self.timeline_log = ActionTimelineWriter(profile_key)
        self.action_motion_tracker = MotionTracker(self.seat_numbers)
        self.prev_action_frames: Dict[int, np.ndarray] = {}
        self.action_status_log = ActionStatusLog(profile_key, self.seat_numbers)
        self.hand_tracker = HandTracker(profile_key)
        self.live_state_tracker = LiveStateTracker(profile_key)
        self.bet_tracker = BetTracker(profile_key)
        self.street_tracker = StreetTracker()
        self.stack_smoother = StackSmoother(window_size=1)
        self.total_pot_smoother = ValueSmoother(window_size=2)
        self.bet_last_values: Dict[int, float] = {}
        self._initial_dealer: int | None = None
        self._waiting_for_rotation: bool = True
        self._hand_active_seats: set[int] = set()
        self._dealer_cache: Dict[str, float | int | None] = {"seat": None, "score": 0.0, "stale": 0}
        self._dealer_rescan_interval: int = 5
        self._dealer_score_threshold: float = 0.55
        self._live_boost_frames: int = 0

    def process_frame(self, frame: np.ndarray) -> Dict[str, str]:
        """Run the full pipeline for a single frame."""

        frame_timestamp = datetime.utcnow()
        dealer_changed = False
        pause_for_rotation = False
        snapshot_path: Path | None = None

        self.region_map.update_scale(frame.shape, self.config.capture.reference_resolution)
        crops = self.region_map.crops(frame)
        layout_crops = {name: crop for name, crop in crops.items() if name in self.layout_region_names}
        texts = self.ocr.run(crops, self.config.regions)
        current_street = self.street_tracker.update(crops)
        texts["current_street"] = current_street
        if self.seat_numbers:
            stack_values: Dict[int, float | None] = {}
            raw_bet_values: Dict[int, float | None] = {}
            presence_scores = detect_seat_presence(crops, self.seat_numbers, self.seat_templates)
            raw_scores = [presence_scores.get(seat, 0.0) for seat in self.seat_numbers]
            max_score = max(raw_scores, default=0.0)
            adaptive = max(0.35, max_score * 0.6)
            presence_threshold = max(0.45, min(self.seat_presence_threshold, adaptive))
            texts["seat_presence_threshold"] = f"{presence_threshold:.2f}"
            occupied_seats = [
                seat for seat, score in presence_scores.items() if score >= presence_threshold
            ]
            occupied_set = set(occupied_seats)
            for seat in self.seat_numbers:
                score = presence_scores.get(seat, 0.0)
                texts[f"seat{seat}_occupied"] = "1" if score >= presence_threshold else ""
                texts[f"seat{seat}_occupied_score"] = f"{score:.2f}" if score > 0 else ""
                bet_text = texts.get(f"seat{seat}_bet", "").strip()
                raw_bet_values[seat] = _parse_stack_value(bet_text)

            dealer_seat = self._detect_dealer_cached(crops, occupied_seats)
            texts["dealer_seat"] = str(dealer_seat) if dealer_seat is not None else ""

            if dealer_seat is not None:
                if self._initial_dealer is None:
                    self._initial_dealer = dealer_seat
                    self._waiting_for_rotation = True
                if self._waiting_for_rotation:
                    if dealer_seat != self._initial_dealer:
                        self._waiting_for_rotation = False
                        self._snapshots_enabled = True
                        dealer_changed = True
                    else:
                        pause_for_rotation = True
                elif dealer_seat != self._initial_dealer:
                    dealer_changed = True
                self._initial_dealer = dealer_seat

            if dealer_changed:
                self._snapshots_enabled = True
                self.snapshots.reset_timer()
                self.action_detector.reset_for_new_hand()
                self.prev_action_frames.clear()
                self.action_motion_tracker = MotionTracker(self.seat_numbers)
                self.action_status_log.start_hand()
                self._hand_active_seats = set()
                self._live_boost_frames = 10
                self.total_pot_smoother.reset()
                self.street_tracker.reset()

            texts["occupied_seats"] = ",".join(str(seat) for seat in occupied_seats)

            current_occupied_set = set(occupied_seats)
            if dealer_changed or not self._hand_active_seats:
                self._hand_active_seats = set(current_occupied_set)
                if dealer_seat is not None:
                    self._hand_active_seats.add(dealer_seat)
                self._hand_active_seats.intersection_update(self.seat_numbers)

            hand_seats = sorted(self._hand_active_seats) if self._hand_active_seats else sorted(current_occupied_set)

            role_seats: List[int] = list(hand_seats)
            if dealer_seat is not None and dealer_seat not in role_seats:
                role_seats.append(dealer_seat)
                role_seats.sort()

            roles = assign_positions(role_seats, dealer_seat) if dealer_seat is not None else {}
            for seat in self.seat_numbers:
                texts[f"seat{seat}_role"] = roles.get(seat, "")

            bet_values: Dict[int, float] = {}
            for seat in self.seat_numbers:
                role = roles.get(seat, "")
                bet_value = raw_bet_values.get(seat)
                if bet_value is None:
                    bet_value = 0.0
                bet_values[seat] = bet_value

            total_pot_text = texts.get("total_pot", "").strip()
            total_pot_value_raw = _parse_stack_value(total_pot_text)
            total_pot_value = self.total_pot_smoother.update(total_pot_value_raw)
            texts["total_pot_value"] = f"{total_pot_value:.2f}" if total_pot_value is not None else ""

            self.stack_smoother.retain(hand_seats)
            players: List[HandPlayer] = []
            active_stack_seats: set[int] = set(hand_seats)
            for seat in hand_seats:
                position = roles.get(seat, "")
                if not position:
                    continue
                name = "Hero" if seat == 1 else texts.get(f"seat{seat}_name", "").strip()
                stack_text = texts.get(f"seat{seat}_stack", "").strip()
                stack_value = _parse_stack_value(stack_text)
                stack_value = self.stack_smoother.update(seat, stack_value)
                stack_values[seat] = stack_value
                # DEBUG: Log stack reading
                logging.getLogger(__name__).debug(
                    f"[ACTION_DEBUG] Seat {seat}: stack_text='{stack_text}', parsed={_parse_stack_value(stack_text)}, smoothed={stack_value}"
                )
                players.append(HandPlayer(seat=seat, position=position, name=name, stack=stack_value))

            sufficient_players = len(players) >= 2
            if dealer_seat is not None and sufficient_players:
                self.hand_tracker.update(dealer_seat, players, total_pot=total_pot_value)
            else:
                self.hand_tracker.invalidate_current()

            live_status: Dict[int, tuple[float, bool]] = {}
            target_live_seats = (
                sorted(active_stack_seats)
                if active_stack_seats
                else sorted(occupied_set)
            )
            if target_live_seats:
                live_threshold = 0.60 if self._live_boost_frames > 0 else 0.80
                live_status = detect_live_status(
                    crops,
                    target_live_seats,
                    self.live_templates,
                    threshold=live_threshold,
                )
                if self._live_boost_frames > 0:
                    self._live_boost_frames = max(0, self._live_boost_frames - 1)
            live_state_map: Dict[int, str] = {}
            full_live_status: Dict[int, tuple[float, bool]] = {}
            for seat in self.seat_numbers:
                if seat not in occupied_set:
                    texts[f"seat{seat}_live_score"] = ""
                    texts[f"seat{seat}_live"] = ""
                    live_state_map[seat] = "empty"
                    continue
                live_score, is_live = live_status.get(seat, (0.0, False))
                texts[f"seat{seat}_live_score"] = f"{live_score:.2f}" if live_score else ""
                texts[f"seat{seat}_live"] = "live" if is_live else "fold"
                live_state_map[seat] = "live" if is_live else "fold"
                full_live_status[seat] = (live_score, is_live)
            self._write_live_status(full_live_status)

            if pause_for_rotation:
                return texts

            motion_results: Dict[int, MotionResult] = {}
            acting_hint: Optional[int] = None
            action_events: List[DetectedAction] = []
            motion_active_map: Dict[int, bool] = {seat: False for seat in self.seat_numbers}

            if active_stack_seats:
                current_frames: Dict[int, np.ndarray] = {}
                for seat in active_stack_seats:
                    seat_frame = crops.get(f"seat{seat}_action")
                    if seat_frame is not None:
                        current_frames[seat] = seat_frame.copy()
                prev_frames = {seat: self.prev_action_frames.get(seat) for seat in active_stack_seats}
                active_motion_seat, motion_results = self.action_motion_tracker.update(
                    current_frames,
                    prev_frames,
                    {seat: live_state_map.get(seat, "fold") for seat in self.seat_numbers},
                )
                self.prev_action_frames = {seat: frame for seat, frame in current_frames.items()}
                selected_seat = active_motion_seat
                if selected_seat is None:
                    for seat, role in roles.items():
                        if role == "UTG" and live_state_map.get(seat, "fold") == "live":
                            selected_seat = seat
                            break
                acting_hint = selected_seat
                if selected_seat is not None:
                    motion_active_map[selected_seat] = True
            else:
                self.prev_action_frames.clear()

            if active_stack_seats:
                live_flags = {
                    seat: live_status.get(seat, (0.0, False))[1] for seat in active_stack_seats
                }
                # DEBUG: Log stack values before building snapshots
                logging.getLogger(__name__).debug(
                    f"[ACTION_DEBUG] Building snapshots - active_seats={sorted(active_stack_seats)}, "
                    f"stack_values={stack_values}, live_flags={live_flags}"
                )
                snapshots = build_snapshots(sorted(active_stack_seats), stack_values, live_flags)
                # DEBUG: Log snapshot contents
                snapshot_info = {seat: f"stack={snap.stack}, live={snap.is_live}" for seat, snap in snapshots.items()}
                logging.getLogger(__name__).debug(
                    f"[ACTION_DEBUG] Snapshots built: {snapshot_info}"
                )
                # DEBUG: Log action detector state
                logging.getLogger(__name__).debug(
                    f"[ACTION_DEBUG] Calling action_detector.update - roles={roles}, acting_hint={acting_hint}, "
                    f"motion_flags={motion_active_map}, total_pot={total_pot_value}"
                )
                action_events = self.action_detector.update(
                    snapshots,
                    roles=roles,
                    acting_hint=acting_hint,
                    motion_flags=motion_active_map,
                    total_pot=total_pot_value,
                    timestamp=frame_timestamp,
                )
                # DEBUG: Log detected actions
                logging.getLogger(__name__).debug(
                    f"[ACTION_DEBUG] Action events returned: {len(action_events)} events"
                )
                for evt in action_events:
                    logging.getLogger(__name__).debug(
                        f"[ACTION_DEBUG] Event: seat={evt.seat}, action={evt.action}, amount={evt.amount}, "
                        f"stack_change={evt.stack_change}, stack={evt.stack}"
                    )
            else:
                action_events = self.action_detector.update(
                    {},
                    roles=roles,
                    acting_hint=None,
                    motion_flags=motion_active_map,
                    total_pot=total_pot_value,
                    timestamp=frame_timestamp,
                )

            for action_event in action_events:
                poker_event = action_event.to_event()
                self.event_log.push(poker_event)
                self.timeline_log.append(action_event)

            if active_stack_seats:
                motion_lines = {}
                for seat in self.seat_numbers:
                    state = live_state_map.get(seat, "fold")
                    result = motion_results.get(seat)
                    motion_score = result.smoothed_score if result else 0.0
                    action_flag = selected_seat == seat
                    motion_lines[seat] = (
                        f"seat {seat}: {state} | action {'true' if action_flag else 'false'} | motion {motion_score:.2f}"
                    )
            else:
                motion_lines = {
                    seat: f"seat {seat}: fold | action false | motion 0.00"
                    for seat in self.seat_numbers
                }
            if motion_lines:
                self.action_status_log.update(motion_lines)
            
            # Update live state tracker with comprehensive data
            motion_scores_dict = {
                seat: result.smoothed_score if result else 0.0
                for seat, result in motion_results.items()
            }
            self.live_state_tracker.update(
                dealer_seat=dealer_seat,
                players=players,
                live_status=live_state_map,
                motion_scores=motion_scores_dict,
                acting_seat=selected_seat,
                total_pot=total_pot_value,
                street=current_street,
                bets=bet_values,
            )
            self.bet_tracker.update(bet_values, frame_timestamp)

            for seat in self.seat_numbers:
                if live_state_map.get(seat, "fold") == "fold":
                    history = self.action_motion_tracker.history.get(seat)
                    if history is not None:
                        history.clear()

        else:
            self.hand_tracker.invalidate_current()
        if self._snapshots_enabled:
            snapshot_path = self.snapshots.maybe_save(frame, layout_crops)
        if snapshot_path is not None:
            self.hand_tracker.add_snapshot(snapshot_path)
        changes = self._diff(texts)
        if changes:
            if "dealer_seat" in changes and not dealer_changed:
                self.action_detector.reset_for_new_hand()
                self.prev_action_frames.clear()
                self.action_motion_tracker = MotionTracker(self.seat_numbers)
                self.action_status_log.start_hand()
                self.total_pot_smoother.reset()
                self.street_tracker.reset()
            elif "community_cards" in changes:
                self.action_detector.start_new_round(roles)
            event = PokerEvent(
                name="table_update",
                payload=changes,
                timestamp=datetime.utcnow(),
            )
            self.event_log.push(event)
        return texts

    def stream(self, max_frames: int | None = None) -> Iterable[Dict[str, str]]:
        """Iterate over captured frames and yield parsed data."""

        for idx, frame in enumerate(frame_generator(self.capture)):
            yield self.process_frame(frame)
            if max_frames is not None and idx + 1 >= max_frames:
                break

    def flush(self) -> None:
        """Flush pending events to disk."""

        self.hand_tracker.flush()

    def _diff(self, current: Dict[str, str]) -> Dict[str, str]:
        """Return the fields that changed compared to the last frame."""

        changes: Dict[str, str] = {}
        for key, value in current.items():
            if self._last_snapshot.get(key) != value:
                changes[key] = value
        self._last_snapshot = current
        return changes

    def _apply_device_overrides(self) -> None:
        """Apply device-specific configuration overrides."""

        device_id = self.config.capture.device_id
        self.layout_source = None
        if not device_id:
            return

        layout = load_device_layout(
            device_id,
            layout_name=self.config.layout_name,
            layout_path=self.config.layout_path,
        )
        if layout:
            self.layout_source = layout.source
            if layout.reference_resolution:
                self.config.capture.reference_resolution = layout.reference_resolution
            if layout.regions:
                self.config.regions = layout.regions

        layout_key = None
        if self.config.layout_name:
            layout_key = Path(self.config.layout_name).stem
        elif self.config.layout_path:
            layout_key = Path(self.config.layout_path).stem
        elif self.layout_source:
            layout_key = self.layout_source.stem

        if layout_key and layout_key != device_id:
            self.profile_key = layout_key
        else:
            self.profile_key = device_id

    def _detect_dealer_cached(self, crops: Dict[str, np.ndarray], occupied_seats: Sequence[int]) -> int | None:
        """Use cached dealer info and fall back to full scan when needed."""

        if not self.dealer_templates:
            return detect_dealer_button(crops, self.seat_numbers, self.dealer_templates)

        candidate_set = set(seat for seat in occupied_seats if seat in self.seat_numbers)
        if not candidate_set:
            candidate_seats = self.seat_numbers
        else:
            candidate_seats = sorted(candidate_set)

        prev_seat = self._dealer_cache.get("seat")
        prev_stale = int(self._dealer_cache.get("stale", 0))

        if (
            isinstance(prev_seat, int)
            and prev_seat in candidate_seats
            and prev_stale < self._dealer_rescan_interval
        ):
            seat_scores = score_dealer_candidates(crops, [prev_seat], self.dealer_templates)
            prev_score = seat_scores.get(prev_seat, 0.0)
            if prev_score >= self._dealer_score_threshold:
                self._dealer_cache["score"] = prev_score
                self._dealer_cache["stale"] = prev_stale + 1
                return prev_seat
            self._dealer_cache["seat"] = None
            self._dealer_cache["score"] = prev_score
            self._dealer_cache["stale"] = 0

        seat_scores = score_dealer_candidates(crops, candidate_seats, self.dealer_templates)
        dealer_seat = self._select_dealer_from_scores(seat_scores)
        if dealer_seat is not None:
            self._dealer_cache["seat"] = dealer_seat
            self._dealer_cache["score"] = seat_scores.get(dealer_seat, 0.0)
            self._dealer_cache["stale"] = 0
        return dealer_seat

    def _select_dealer_from_scores(self, seat_scores: Dict[int, float]) -> int | None:
        if not seat_scores:
            return None
        dealer_seat, best_score = max(seat_scores.items(), key=lambda item: item[1])
        other_scores = [score for seat, score in seat_scores.items() if seat != dealer_seat]
        best_percent = best_score * 100.0
        margin_percent = (
            best_percent - max(other_scores) * 100.0 if other_scores else best_percent
        )
        if best_percent < 55.0 or margin_percent < 2.0:
            return None
        return dealer_seat
        self.config.snapshot.directory = self.config.snapshot.directory / self.profile_key

    @staticmethod
    def _extract_seat_numbers(regions: Dict[str, any]) -> list[int]:
        seats = set()
        for name in regions.keys():
            match = re.match(r"seat(\d+)_", name)
            if match:
                seats.add(int(match.group(1)))
        return sorted(seats)

    def _write_live_status(self, live_status: Dict[int, tuple[float, bool]]) -> None:
        payload = {
            f"seat{seat}": ("live" if is_live else "fold")
            for seat, (_, is_live) in sorted(live_status.items())
        }
        try:
            with self.live_status_path.open("w", encoding="utf8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        except OSError as exc:
            logging.getLogger(__name__).warning("Failed to write live status file: %s", exc)
