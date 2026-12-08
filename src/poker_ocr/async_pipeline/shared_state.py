"""Thread-safe storage for module outputs."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import threading
from typing import Any, Dict, Mapping, MutableMapping


class SharedState:
    """Central store that workers update atomically."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {
            "seat_presence": {},
            "live": {},
            "motion": {},
            "stacks": {},
            "bet": {},
            "bet_presence": {},
            "positions": {},
            "dealer": None,
            "street": "Preflop",
            "ante": 0.0,
            "pot": None,
            "edge_occupied_count": 0,
            "timestamp": None,
        }

    def update(self, **fields: Any) -> None:
        """Atomically merge the provided fields into the shared state."""

        with self._lock:
            for key, value in fields.items():
                if key in {"seat_presence", "live", "motion", "stacks", "bet", "bet_presence", "positions"}:
                    if isinstance(value, Mapping):
                        self._state[key] = deepcopy(value)
                    else:
                        raise TypeError(f"{key} requires a mapping value; got {type(value).__name__}")
                elif key in {"pot", "timestamp", "dealer", "street", "ante", "edge_occupied_count"}:
                    self._state[key] = value
                else:
                    raise KeyError(f"Unsupported state field '{key}'")

    def snapshot(self) -> Dict[str, Any]:
        """Return a deep copy of the current state."""

        with self._lock:
            return deepcopy(self._state)

    def reset(self) -> None:
        """Clear the stored values."""

        with self._lock:
            self._state.update(
                seat_presence={},
                live={},
                motion={},
                stacks={},
                bet={},
                bet_presence={},
                positions={},
                dealer=None,
                street="Preflop",
                ante=0.0,
                pot=None,
                edge_occupied_count=0,
                timestamp=None,
            )


__all__ = ["SharedState"]
