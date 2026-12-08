"""Top-level package for the poker table OCR pipeline."""

from .config import AppConfig, RegionConfig

# The legacy synchronous pipeline depends on modules that may be absent in
# trimmed deployments. Import it lazily so the async CLI can still run even if
# those files are removed.
try:  # pragma: no cover - optional legacy path
    from .pipeline import PokerTablePipeline  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    PokerTablePipeline = None  # type: ignore

__all__ = [
    "AppConfig",
    "RegionConfig",
    "PokerTablePipeline",
]
