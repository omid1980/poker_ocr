"""Domain events representing changes detected on the table."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional


@dataclass(slots=True)
class PokerEvent:
    """Base event emitted when the table state changes."""

    name: str
    payload: Dict[str, str]
    timestamp: datetime


@dataclass(slots=True)
class EventLog:
    """Simple in-memory recorder of poker events."""

    history: list[PokerEvent]

    def push(self, event: PokerEvent) -> None:
        self.history.append(event)

    def latest(self) -> Optional[PokerEvent]:
        if not self.history:
            return None
        return self.history[-1]
