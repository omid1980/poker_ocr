"""Persist bet presence snapshots in a compact JSON format."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict


class BetPresenceJSONWriter:
    """Write the latest bet presence information per seat."""

    def __init__(self, profile_key: str) -> None:
        output_dir = Path("data/poker_output/bet_presence")
        output_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = output_dir / f"{profile_key}.json"

    def write(self, snapshot: Dict[str, Any]) -> None:
        bet_presence = snapshot.get("bet_presence")
        if not bet_presence:
            return

        timestamp = snapshot.get("timestamp")
        if isinstance(timestamp, datetime):
            timestamp_str = timestamp.isoformat()
        else:
            timestamp_str = timestamp

        seats = [
            {"seat": seat, "bet_present": bool(flag)}
            for seat, flag in sorted(bet_presence.items())
        ]
        payload = {
            "timestamp": timestamp_str,
            "seats": seats,
        }
        try:
            with self.output_path.open("w", encoding="utf8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        except OSError:
            pass


__all__ = ["BetPresenceJSONWriter"]
