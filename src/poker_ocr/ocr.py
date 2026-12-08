"""OCR orchestration layer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Protocol

import numpy as np

from .config import OCRConfig, RegionConfig

try:
    import cv2  # type: ignore
    import pytesseract  # type: ignore
    from PIL import Image  # type: ignore
    import easyocr  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None
    pytesseract = None
    Image = None
    easyocr = None


class OCREngine(Protocol):
    """Interface for OCR backends."""

    def recognize(self, image: np.ndarray, config: RegionConfig) -> str:
        """Return the recognized text for a region."""


@dataclass(slots=True)
class DummyOCREngine:
    """Fallback OCR engine used during early development."""

    def recognize(self, image: np.ndarray, config: RegionConfig) -> str:
        return ""


EASYOCR_LANGUAGE_ALIASES: Dict[str, str] = {
    "eng": "en",
    "en": "en",
    "english": "en",
    "fa": "fa",
    "fas": "fa",
    "per": "fa",
    "persian": "fa",
}


def _easyocr_languages(language: str | None) -> list[str]:
    if not language:
        return ["en"]
    tokens = [
        token.strip().lower()
        for token in language.replace(",", " ").split()
        if token.strip()
    ]
    mapped = [EASYOCR_LANGUAGE_ALIASES.get(token, token) for token in tokens]
    return mapped or ["en"]


def _prepare_region_image(image: np.ndarray, config: RegionConfig) -> np.ndarray:
    if image.size == 0:
        return image

    if config.name.endswith("_stack") and cv2 is not None:
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        width = gray.shape[1]
        trim = max(int(round(width * 0.22)), 8)
        if trim >= width:
            trim = max(width - 1, 1)
        if trim > 0:
            gray[:, width - trim :] = 255

        scaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        blurred = cv2.GaussianBlur(scaled, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inverted = cv2.bitwise_not(binary)
        return inverted

    if config.name.endswith("_bet") and cv2 is not None:
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        scaled = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        blurred = cv2.GaussianBlur(scaled, (3, 3), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    if image.ndim == 3 and cv2 is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


class OCRPipeline:
    """Coordinates OCR processing for configured regions."""

    def __init__(self, config: OCRConfig, engine: OCREngine | None = None) -> None:
        self.config = config
        if engine is not None:
            self.engine = engine
        else:
            self.engine = self._create_default_engine()
        self._cache_images: Dict[str, np.ndarray] = {}
        self._cache_text: Dict[str, str] = {}
        self._change_threshold = max(float(self.config.change_threshold), 0.0)

    def run(self, crops: Dict[str, np.ndarray], regions: Dict[str, RegionConfig]) -> Dict[str, str]:
        """Perform OCR on each cropped region."""

        results: Dict[str, str] = {}
        for name, image in crops.items():
            region_config = regions[name]
            cached_text = self._cache_text.get(name)
            prev_image = self._cache_images.get(name)
            if (
                cached_text is not None
                and prev_image is not None
                and prev_image.shape == image.shape
                and image.size > 0
                and self._change_threshold > 0.0
            ):
                current = image.astype(np.int16, copy=False)
                previous = prev_image.astype(np.int16, copy=False)
                diff = float(np.mean(np.abs(current - previous)))
                if diff <= self._change_threshold:
                    results[name] = cached_text
                    continue

            text = self.engine.recognize(image, region_config)
            results[name] = text.strip()
            if image.size == 0:
                self._cache_images.pop(name, None)
                self._cache_text[name] = results[name]
            else:
                self._cache_images[name] = image.copy()
                self._cache_text[name] = results[name]
        return results

    def _create_default_engine(self) -> OCREngine:
        engine_name = (self.config.engine or "").lower()
        logger = logging.getLogger(__name__)
        if engine_name == "easyocr":
            if easyocr is None:
                logger.warning("EasyOCR requested but not installed; falling back to Tesseract.")
                engine_name = "tesseract"
            else:
                try:
                    return EasyOCREngine(self.config)
                except Exception as exc:  # pragma: no cover
                    logger.warning("Failed to initialize EasyOCR engine: %s; falling back to Tesseract.", exc)
                    engine_name = "tesseract"
        if engine_name == "tesseract" and cv2 is not None and pytesseract is not None:
            try:
                return TesseractEngine(self.config)
            except Exception as exc:  # pragma: no cover
                logger.warning("Falling back to dummy OCR engine: %s", exc)
        return DummyOCREngine()


class TesseractEngine:
    """Tesseract-based OCR backend with lightweight preprocessing."""

    def __init__(self, config: OCRConfig) -> None:
        if pytesseract is None or Image is None or cv2 is None:  # pragma: no cover
            raise RuntimeError("Tesseract engine requested but required dependencies are missing.")
        self.config = config
        if config.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd
        pytesseract.get_tesseract_version()

    def recognize(self, image: np.ndarray, config: RegionConfig) -> str:
        if image.size == 0:
            return ""
        prepared = self._prepare_image(image, config)
        pil_image = Image.fromarray(prepared)
        options = self._options_for(config)
        text = pytesseract.image_to_string(pil_image, lang=self.config.language, config=options)
        if config.name.endswith("_stack"):
            cleaned = text.strip()
            if "." in cleaned:
                cleaned = cleaned.split(".", 1)[0]
            text = cleaned
        return text

    def _prepare_image(self, image: np.ndarray, config: RegionConfig) -> np.ndarray:
        return _prepare_region_image(image, config)

    def _options_for(self, config: RegionConfig) -> str:
        options = ["--psm 7", "--oem 1", "-c tessedit_do_invert=0"]
        whitelist = self.config.whitelist
        if config.name.endswith("_stack"):
            whitelist = "0123456789."
            options.append("-c classify_bln_numeric_mode=1")
        elif config.name.endswith("_bet"):
            whitelist = "0123456789.BB"
            options.append("-c tessedit_char_whitelist=0123456789.BB")
        if whitelist:
            options.append(f"-c tessedit_char_whitelist={whitelist}")
        return " ".join(options)


class EasyOCREngine:
    """EasyOCR backend for quick experimentation."""

    def __init__(self, config: OCRConfig) -> None:
        if easyocr is None:
            raise RuntimeError("EasyOCR requested but library is not installed.")
        self.config = config
        languages = _easyocr_languages(config.language)
        self._reader = easyocr.Reader(languages, gpu=config.easyocr_gpu)

    def recognize(self, image: np.ndarray, config: RegionConfig) -> str:
        if image.size == 0:
            return ""
        prepared = _prepare_region_image(image, config)
        input_image = prepared
        if prepared.ndim == 3 and cv2 is not None:
            input_image = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)

        results = self._reader.readtext(input_image, detail=0, paragraph=False)
        if not results:
            return ""
        if config.kind == "numeric" or config.name.endswith("_stack"):
            text = "".join(results)
        else:
            text = " ".join(results)
        return text.strip()
