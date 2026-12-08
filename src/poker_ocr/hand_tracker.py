"""Track dealer changes and persist poker hand summaries."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from .snapshot import CROP_SUFFIX_FOLDERS, FULL_FRAME_SUBDIR


@dataclass(slots=True)
class HandPlayer:
    """Container representing a player at the table snapshot."""

    seat: int
    position: str
    name: str
    stack: float | None


class HandTracker:
    """Collect hand-level summaries and persist them as formatted JSON blocks."""

    def __init__(self, profile_key: str | None) -> None:
        key = profile_key or "default"
        self.output_path = Path("data/poker_output/stacks") / f"{key}.json"
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self.current_dealer: int | None = None
        self.current_players: List[HandPlayer] = []
        self.start_timestamp: datetime | None = None
        self.last_timestamp: datetime | None = None
        self._current_written: bool = False
        self.current_snapshot_roots: List[Tuple[Path, str]] = []
        self._retained_snapshots: List[List[Tuple[Path, str]]] = []
        self._retained_hand_count: int = 0
        self.records: List[Dict] = []
        self.current_record_index: int | None = None
        self.current_total_pot: float | None = None
        self._load_existing()

    def add_snapshot(self, path: Path) -> None:
        """Record a snapshot prefix so it can be deleted once the hand is persisted."""

        directory = path.parent
        prefix = path.stem
        root_directory = directory.parent if directory.name == FULL_FRAME_SUBDIR else directory
        key = (root_directory, prefix)
        if self.current_dealer is None:
            self._delete_prefix(root_directory, prefix)
            return
        first_for_hand = not self.current_snapshot_roots
        if key in self.current_snapshot_roots:
            return
        self.current_snapshot_roots.append(key)
        if self._current_written:
            if first_for_hand or not self._retained_snapshots:
                self._retained_snapshots.append([])
                self._prune_retained_snapshots()
            if self._retained_snapshots:
                self._retained_snapshots[-1].append(key)

    def update(
        self,
        dealer_seat: int | None,
        players: Sequence[HandPlayer],
        total_pot: float | None = None,
    ) -> None:
        """Store the snapshot for the active dealer if it has not been written yet."""

        if dealer_seat is None or not players:
            return

        now = datetime.utcnow()

        if self.current_dealer is None or dealer_seat != self.current_dealer:
            self._reset_temporal_state(preserve=False)
            self.current_dealer = dealer_seat
            self.start_timestamp = now
            self._current_written = False

        ordered = self._ordered_players(players)
        if not ordered:
            return

        self.current_players = ordered
        self.last_timestamp = now
        self.current_total_pot = total_pot

        self._write_record(now)
        self._current_written = True

    def flush(self) -> None:
        """Flush any pending hand information to disk."""

        if (
            self.current_dealer is not None
            and self.current_players
            and not self._current_written
        ):
            self._write_record(self.last_timestamp or datetime.utcnow())
        self._reset_temporal_state(preserve=True)

    def invalidate_current(self) -> None:
        """Discard the current snapshot without writing a record."""

        self._reset_temporal_state()

    @staticmethod
    def _ordered_players(players: Sequence[HandPlayer]) -> List[HandPlayer]:
        """Return players de-duplicated and sorted by seat number."""

        unique: Dict[int, HandPlayer] = {}
        for player in players:
            unique.setdefault(player.seat, player)
        return sorted(unique.values(), key=lambda p: p.seat)

    def _write_record(self, timestamp: datetime) -> None:
        """Persist the current hand snapshot to disk and prune snapshots."""

        if not self.current_players:
            return

        start_iso = (self.start_timestamp or timestamp).isoformat()
        end_iso = timestamp.isoformat()

        players_payload = self._format_players(self._ordered_players(self.current_players))

        if not self._current_written or self.current_record_index is None:
            record = {
                "start": start_iso,
                "end": end_iso,
                "players": players_payload,
                "total_pot": self._format_total_pot(),
            }
            self.records.append(record)
            self.current_record_index = len(self.records) - 1
        else:
            record = self.records[self.current_record_index]
            record["end"] = end_iso
            record["players"] = players_payload
            record["total_pot"] = self._format_total_pot()

        self._persist_records()

    def _delete_snapshots(self) -> None:
        """Remove the snapshots associated with the current hand."""

        if not self.current_snapshot_roots:
            return
        self._delete_snapshot_set(self.current_snapshot_roots)
        self.current_snapshot_roots.clear()

    def _delete_snapshot_set(self, snapshot_set: Sequence[Tuple[Path, str]]) -> None:
        for directory, prefix in snapshot_set:
            for candidate in self._matching_snapshot_files(directory, prefix):
                try:
                    candidate.unlink()
                except FileNotFoundError:
                    continue

    def _prune_retained_snapshots(self) -> None:
        while len(self._retained_snapshots) > self._retained_hand_count:
            oldest = self._retained_snapshots.pop(0)
            self._delete_snapshot_set(oldest)

    def _reset_temporal_state(self, preserve: bool = False) -> None:
        if not preserve or not self._current_written:
            self._delete_snapshots()
        else:
            self.current_snapshot_roots = []
        if not preserve and self._retained_snapshots:
            for retained in self._retained_snapshots:
                self._delete_snapshot_set(retained)
            self._retained_snapshots.clear()
        self.current_dealer = None
        self.current_players = []
        self.start_timestamp = None
        self.last_timestamp = None
        self._current_written = False
        self.current_record_index = None
        self.current_total_pot = None

    def _delete_prefix(self, directory: Path, prefix: str) -> None:
        for candidate in self._matching_snapshot_files(directory, prefix):
            try:
                candidate.unlink()
            except FileNotFoundError:
                continue

    def _matching_snapshot_files(self, directory: Path, prefix: str) -> Iterable[Path]:
        pattern = f"{prefix}*"
        yield from directory.glob(pattern)
        subdirs = set(CROP_SUFFIX_FOLDERS.values())
        subdirs.add(FULL_FRAME_SUBDIR)
        for subdir in subdirs:
            target_dir = directory / subdir
            if not target_dir.exists():
                continue
            suffix_pattern = f"{prefix}_*"
            yield from target_dir.glob(suffix_pattern)

    def _persist_records(self) -> None:
        with self.output_path.open("w", encoding="utf8") as handle:
            json.dump(self.records, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    def _load_existing(self) -> None:
        if not self.output_path.exists():
            return
        try:
            self.records = json.loads(self.output_path.read_text(encoding="utf8"))
            if not isinstance(self.records, list):
                self.records = []
        except json.JSONDecodeError:
            self.records = []

    def _format_players(self, players: Sequence[HandPlayer]) -> List[str]:
        """Return a list of horizontal seat strings."""

        formatted: List[str] = []
        for player in players:
            name = "Hero" if player.seat == 1 else (player.name or "")
            stack = "" if player.stack is None else f"{player.stack:.2f}"
            position = player.position or ""
            formatted.append(f"seat {player.seat}: {name} | stack {stack} | position {position}")
        return formatted

    def _format_total_pot(self) -> str:
        if self.current_total_pot is None:
            return ""
        return f"{self.current_total_pot:.2f}"
