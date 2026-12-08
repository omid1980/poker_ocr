"""Thin wrapper exposing the async pipeline through a familiar interface."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

from ..config import AppConfig, DEFAULT_REGION_LAYOUT
from ..layouts import load_device_layout
from .controller import AsyncPipelineController


class AsyncPokerPipeline:
    """Provide the same public API as the legacy pipeline but backed by async workers."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.layout_source: Path | None = None
        self.profile_key: str = "default"
        self._apply_device_overrides()
        if not self.config.regions:
            self.config.regions = DEFAULT_REGION_LAYOUT.copy()
        self.controller = AsyncPipelineController(
            self.config,
            layout_source=self.layout_source,
            profile_key=self.profile_key,
        )

    def stream(self, max_frames: int | None = None) -> Iterable[Dict[str, object]]:
        """Yield merged snapshots from the async controller."""

        count = 0
        for snapshot in self.controller.snapshot_stream():
            yield snapshot
            count += 1
            if max_frames is not None and count >= max_frames:
                break

    def flush(self) -> None:
        """Compatibility stub for the legacy pipeline."""

        self.controller.stop()

    def _apply_device_overrides(self) -> None:
        """Align configuration with device/layout overrides, matching legacy behaviour."""

        layout = None
        device_id = self.config.capture.device_id
        try:
            if device_id:
                layout = load_device_layout(
                    device_id=device_id,
                    layout_name=self.config.layout_name,
                    layout_path=self.config.layout_path,
                )
        except Exception:
            layout = None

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

        if layout_key and layout_key != (device_id or ""):
            self.profile_key = layout_key
        elif device_id:
            self.profile_key = device_id
        elif layout_key:
            self.profile_key = layout_key
        else:
            self.profile_key = "default"


__all__ = ["AsyncPokerPipeline"]
