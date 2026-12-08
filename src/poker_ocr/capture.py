"""Frame capture utilities for reading the scrcpy window."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import platform
import subprocess
import time
from dataclasses import dataclass
from typing import Generator, Iterable, Protocol

import numpy as np

from .config import CaptureConfig

try:  # pragma: no cover - optional dependency
    import mss  # type: ignore
except ImportError:  # pragma: no cover - handled dynamically
    mss = None

IS_WINDOWS = platform.system().lower().startswith("win")

if IS_WINDOWS:
    from ctypes import wintypes  # type: ignore

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    class POINT(ctypes.Structure):
        _fields_ = [
        ("x", wintypes.LONG),
        ("y", wintypes.LONG),
    ]

    _DPI_AWARENESS_SET = False

    def _ensure_dpi_awareness() -> None:
        """Enable high-DPI awareness so captured coordinates match actual pixels."""

        global _DPI_AWARENESS_SET  # pylint: disable=global-statement
        if _DPI_AWARENESS_SET:
            return
        try:
            SetProcessDpiAwarenessContext = ctypes.windll.user32.SetProcessDpiAwarenessContext  # type: ignore[attr-defined]
            DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)  # type: ignore[attr-defined]
            if SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
                _DPI_AWARENESS_SET = True
                return
        except Exception:
            pass
        try:
            SetProcessDpiAwareness = ctypes.windll.shcore.SetProcessDpiAwareness  # type: ignore[attr-defined]
            PROCESS_PER_MONITOR_DPI_AWARE = 2
            if SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE) in (0, 0x80070005):
                _DPI_AWARENESS_SET = True
                return
        except Exception:
            pass
        try:
            ctypes.windll.user32.SetProcessDPIAware()
            _DPI_AWARENESS_SET = True
        except Exception:
            logging.warning("Unable to set process DPI awareness; coordinates may be scaled.")


class CaptureBackend(Protocol):
    """Minimal protocol a capture backend should implement."""

    def grab(self) -> np.ndarray:
        """Return a single RGB frame."""


@dataclass(slots=True)
class DummyBackend:
    """Fallback backend used while wiring the real screen capture."""

    size: tuple[int, int, int] = (1280, 720, 3)

    def grab(self) -> np.ndarray:
        return np.zeros(self.size, dtype=np.uint8)


class ScrcpyWindowBackend:
    """Capture frames directly from the scrcpy window using MSS on Windows."""

    def __init__(self, config: CaptureConfig) -> None:
        if not IS_WINDOWS:
            raise RuntimeError("ScrcpyWindowBackend currently supports only Windows.")
        if mss is None:
            raise RuntimeError("The 'mss' package is required for ScrcpyWindowBackend.")
        if IS_WINDOWS:
            _ensure_dpi_awareness()

        self.config = config
        self._process: subprocess.Popen[bytes] | None = None
        self._window_title = self._resolve_window_title()
        self._mss = mss.mss()  # type: ignore[call-arg]
        self._hwnd: int | None = None
        self._bbox: tuple[int, int, int, int] | None = None

        if self.config.auto_launch:
            self._launch_scrcpy()

        self._ensure_window()

    def grab(self) -> np.ndarray:
        """Grab the current RGB frame from the scrcpy window."""

        self._ensure_window()
        assert self._bbox is not None  # For type checkers
        left, top, width, height = self._bbox
        monitor = {"top": top, "left": left, "width": width, "height": height}
        shot = self._mss.grab(monitor)
        frame = np.array(shot, dtype=np.uint8)
        frame = frame[:, :, :3]  # Drop alpha channel (BGRA -> BGR)
        frame = frame[:, :, ::-1]  # BGR -> RGB
        return frame

    def close(self) -> None:
        """Release resources and terminate scrcpy if spawned."""

        with contextlib.suppress(Exception):
            if self._mss:
                self._mss.close()  # type: ignore[attr-defined]

        if self._process is not None and self._process.poll() is None:
            self._terminate_process()

    def _resolve_window_title(self) -> str:
        if self.config.window_title:
            return self.config.window_title
        if self.config.device_id:
            return self.config.device_id
        return "scrcpy"

    def _launch_scrcpy(self) -> None:
        """Launch scrcpy with a predictable window title."""

        args = [self.config.scrcpy_executable]
        if self.config.device_id:
            args.extend(["--serial", self.config.device_id])
        if self._window_title:
            args.extend(["--window-title", self._window_title])

        logging.info("Launching scrcpy: %s", " ".join(args))
        self._process = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _ensure_window(self) -> None:
        """Ensure that the scrcpy window handle and bounding box are up to date."""

        hwnd = self._find_window(timeout=self.config.startup_timeout)
        if hwnd is None:
            raise RuntimeError(f"Unable to locate scrcpy window titled '{self._window_title}'.")

        bbox = self._get_client_bbox(hwnd)
        if bbox is None:
            raise RuntimeError("Failed to query scrcpy window bounds.")

        self._hwnd = hwnd
        self._bbox = bbox

    def _find_window(self, timeout: float) -> int | None:
        """Poll for the window handle until timeout expires."""

        deadline = time.perf_counter() + max(timeout, 0.0)
        while True:
            hwnd = ctypes.windll.user32.FindWindowW(None, self._window_title)
            if hwnd:
                return hwnd
            if time.perf_counter() >= deadline:
                return None
            time.sleep(self.config.window_poll_interval)

    def _get_client_bbox(self, hwnd: int) -> tuple[int, int, int, int] | None:
        """Return the client-area bounding box in screen coordinates."""

        rect = RECT()
        if not ctypes.windll.user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return None

        top_left = POINT(rect.left, rect.top)
        bottom_right = POINT(rect.right, rect.bottom)
        if not ctypes.windll.user32.ClientToScreen(hwnd, ctypes.byref(top_left)):
            return None
        if not ctypes.windll.user32.ClientToScreen(hwnd, ctypes.byref(bottom_right)):
            return None

        width = bottom_right.x - top_left.x
        height = bottom_right.y - top_left.y
        if width <= 0 or height <= 0:
            return None
        return (top_left.x, top_left.y, width, height)

    def _terminate_process(self) -> None:
        assert self._process is not None
        self._process.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._process.wait(timeout=2.0)
        if self._process.poll() is None:
            with contextlib.suppress(Exception):
                self._process.kill()


class FrameCapture:
    """Controls frame acquisition based on the capture configuration."""

    def __init__(self, config: CaptureConfig, backend: CaptureBackend | None = None) -> None:
        self.config = config
        self.backend = backend or self._build_backend()

    def frames(self) -> Iterable[np.ndarray]:
        """Yield frames respecting the configured FPS budget."""

        delay = 1.0 / max(self.config.max_fps, 1)
        next_tick = time.perf_counter()
        while True:
            frame = self.backend.grab()
            frame = self._maybe_downscale(frame)
            yield frame
            next_tick += delay
            remaining = next_tick - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)

    def close(self) -> None:
        """Clean up backend resources if available."""

        with contextlib.suppress(Exception):
            close = getattr(self.backend, "close", None)
            if callable(close):
                close()

    def _build_backend(self) -> CaptureBackend:
        """Select the most appropriate backend based on configuration."""

        try:
            return ScrcpyWindowBackend(self.config)
        except Exception as exc:  # pragma: no cover - fallback path
            logging.warning("Falling back to DummyBackend due to error: %s", exc)
            return DummyBackend()

    def _maybe_downscale(self, frame: np.ndarray) -> np.ndarray:
        scale = self.config.downscale
        if scale == 1.0:
            return frame
        if scale <= 0:
            raise ValueError("downscale must be > 0")

        try:
            import cv2  # type: ignore

            interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            return cv2.resize(frame, (0, 0), fx=scale, fy=scale, interpolation=interpolation)
        except ImportError:  # pragma: no cover - optional path
            from PIL import Image  # type: ignore

            width = max(int(frame.shape[1] * scale), 1)
            height = max(int(frame.shape[0] * scale), 1)
            return np.array(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS))


def frame_generator(capture: FrameCapture) -> Generator[np.ndarray, None, None]:
    """Convenience generator function for use in pipelines."""

    yield from capture.frames()
