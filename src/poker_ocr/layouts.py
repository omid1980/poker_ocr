"""Utilities for loading device-specific region layouts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict

from .config import RegionConfig


@dataclass(slots=True)
class DeviceLayout:
    """Container for regions and optional metadata loaded from disk."""

    regions: Dict[str, RegionConfig]
    reference_resolution: tuple[int, int] | None = None
    source: Path | None = None


def load_device_layout(
    device_id: str,
    base_dir: Path | None = None,
    layout_name: str | None = None,
    layout_path: Path | None = None,
) -> DeviceLayout | None:
    """Load region definitions for a specific device if a file exists.

    Expected JSON structure:
    ```
    {
      "reference_resolution": [width, height],
      "regions": {
        "hero_card1": {
          "box": [x, y, w, h],
          "kind": "card",
          "preprocessing": {"contrast": 1.4}
        },
        ...
      }
    }
    ```
    """

    base = base_dir or Path("config/layouts")
    candidates: list[Path] = []
    if layout_path:
        candidates.append(_normalize_layout_path(Path(layout_path), base, use_base=False))
    if layout_name:
        name_candidate = Path(layout_name).expanduser()
        if name_candidate.is_absolute() or name_candidate.parent != Path("."):
            candidates.append(_normalize_layout_path(name_candidate, base))
        else:
            filename = name_candidate.name
            if not name_candidate.suffix:
                filename = f"{filename}.json"
            else:
                filename = name_candidate.name
            if device_id:
                candidates.append(base / f"{device_id}__{filename}")
            candidates.append(base / filename)
    if device_id:
        candidates.append(base / f"{device_id}.json")

    seen: list[Path] = []
    for candidate in candidates:
        normalized = candidate.expanduser()
        if normalized not in seen:
            seen.append(normalized)

    for path in seen:
        if not path.exists():
            continue

        with path.open("r", encoding="utf8") as handle:
            payload = json.load(handle)

        ref_resolution = None
        if "reference_resolution" in payload:
            width, height = payload["reference_resolution"]
            ref_resolution = (int(width), int(height))

        regions_payload = payload.get("regions", {})
        regions: Dict[str, RegionConfig] = {}
        for name, item in regions_payload.items():
            box = tuple(int(v) for v in item["box"])
            kind = item.get("kind", "generic")
            preprocessing = item.get("preprocessing", {})
            regions[name] = RegionConfig(
                name=name,
                box=box,  # type: ignore[arg-type]
                kind=kind,
                preprocessing=preprocessing,
            )

        return DeviceLayout(regions=regions, reference_resolution=ref_resolution, source=path)

    return None


def save_device_layout(
    device_id: str,
    regions: Dict[str, RegionConfig],
    reference_resolution: tuple[int, int],
    layout_name: str | None = None,
    layout_path: Path | None = None,
    base_dir: Path | None = None,
) -> Path:
    """Persist a device layout to disk and return the path used."""

    base = base_dir or Path("config/layouts")
    if layout_path:
        path = _normalize_layout_path(Path(layout_path), base, use_base=False)
    elif layout_name:
        path = _path_from_layout_name(device_id, layout_name, base)
    else:
        path = base / f"{device_id}.json"

    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "device_id": device_id,
        "generated_at": datetime.utcnow().isoformat(),
        "reference_resolution": [
            reference_resolution[0],
            reference_resolution[1],
        ],
        "regions": {
            name: {
                "box": list(region.box),
                "kind": region.kind,
                "preprocessing": region.preprocessing,
            }
            for name, region in regions.items()
        },
    }

    with path.open("w", encoding="utf8") as handle:
        json.dump(payload, handle, indent=2)
    return path


def _normalize_layout_path(path: Path, base: Path, use_base: bool = True) -> Path:
    path = path.expanduser()
    if not path.suffix:
        path = path.with_suffix(".json")
    if use_base and not path.is_absolute():
        path = base / path
    return path


def _path_from_layout_name(device_id: str, layout_name: str, base: Path) -> Path:
    candidate = Path(layout_name).expanduser()
    if candidate.is_absolute() or candidate.parent != Path("."):
        return _normalize_layout_path(candidate, base)

    name = candidate.name
    if candidate.suffix:
        filename = name
    else:
        filename = f"{name}.json"

    if device_id and not filename.startswith(device_id):
        filename = f"{device_id}__{filename}"

    return base / filename
