"""Persistence helpers for poker table events."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Iterable

from .config import StorageConfig
from .events import PokerEvent


@dataclass(slots=True)
class JSONStorage:
    """Persist events to JSON lines files, updating continuously."""

    config: StorageConfig
    _path: Path | None = None

    def __post_init__(self) -> None:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._resolve_path()
        # Start a fresh file each run so only the current session is represented.
        self._path.write_text("", encoding="utf8")

    def append(self, event: PokerEvent) -> None:
        if self._path is None:
            return
        with self._path.open("a", encoding="utf8") as handle:
            handle.write(json.dumps(asdict(event), default=str))
            handle.write("\n")

    def flush(self) -> Path:
        return self._path if self._path is not None else self.config.output_dir

    def dump_all(self, events: Iterable[PokerEvent]) -> Path:
        for event in events:
            self.append(event)
        return self.flush()

    def _resolve_path(self) -> Path:
        file_name = self.config.file_name
        if self.config.rotate_logs:
            base = Path(file_name)
            stem = base.stem or "events"
            suffix = base.suffix or ".jsonl"
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            file_name = f"{stem}_{timestamp}{suffix}"
        return self.config.output_dir / file_name
