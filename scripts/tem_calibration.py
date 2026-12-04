# -*- coding: utf-8 -*-
"""
Updated: November 2026
@author: Karishma Begum
Description: TEM calibration module for the  Analysis Tool.
             Counterpart of metrology.py (SEMCalibrator) for TEM micrographs.

TEM micrographs from the AMT camera system contain:
  * the image itself (top),
  * a white information strip below it (file name, magnification, a Black scale
    bar and its label, e.g. "100 nm"),
  * the pixel calibration stored as hidden metadata in the TIFF header
    ("XpixCal=1.272952 YpixCal=1.272952 Unit=nm"; XpixCal = pixels per nm).

Calibration sources, in order:
  1. TIFF header      exact value written by the microscope software
  2. Scale bar + OCR  measured bar length (px) and its printed label (e.g. 100 nm);
                      used as a cross-check, and as the main value when the file
                      has no header (PNG/JPG export)
  3. Manual fallback  the values entered in the sidebar

All results are returned in nm/px, the same unit as SEM Calibrator.
"""

import re
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    import pytesseract
    _TESSERACT_AVAILABLE = True
except Exception:
    _TESSERACT_AVAILABLE = False

_UNIT_TO_NM = {"nm": 1.0, "um": 1_000.0, "µm": 1_000.0, "μm": 1_000.0,
               "mm": 1_000_000.0, "pm": 0.001}


@dataclass
class TEMCalibrationResult:
    """Everything the UI needs to show about one TEM calibration."""
    nm_per_px: float                      # final calibration used by the pipeline
    source: str                           # "header" | "scale bar" | "fallback"
    crop_row: Optional[int] = None        # image = full_image[:crop_row] (strip removed)
    header_nm_per_px: Optional[float] = None
    bar_px: Optional[int] = None          # measured scale-bar length (pixels)
    bar_label_nm: Optional[float] = None  # value read from the label, in nm
    bar_nm_per_px: Optional[float] = None
    ocr_text: str = ""
    header_vs_bar_pct: Optional[float] = None   # disagreement between the two sources
    audit_image: Optional[np.ndarray] = field(default=None, repr=False)
    message: str = ""


class TEMCalibrator:
    """Reads the pixel calibration of a TEM micrograph and removes its info strip."""

    # ------------------------------------------------------------------ header
    @staticmethod
    def read_header_nm_per_px(path: str) -> Optional[float]:
        """nm/px from the TIFF ImageDescription tag ('XpixCal=... Unit=nm'), or None."""
        try:
            with Image.open(path) as im:
                description = im.tag_v2.get(270)      # 270 = ImageDescription
        except Exception:
            return None
        if not description:
            return None
        description = str(description)

        match = re.search(r"XpixCal\s*=\s*([0-9.eE+-]+)", description)
        if not match:
            return None
        pixels_per_unit = float(match.group(1))
        if pixels_per_unit <= 0:
            return None

        unit_match = re.search(r"Unit\s*=\s*([A-Za-zµμ]+)", description)
        unit = unit_match.group(1).lower() if unit_match else "nm"
        return (1.0 / pixels_per_unit) * _UNIT_TO_NM.get(unit, 1.0)

    # ------------------------------------------------------------- info strip
    @staticmethod
    def find_info_strip_row(img_rgb: np.ndarray) -> Optional[int]:
        """First row of the white info strip (the image is img[:row]); None if absent."""
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb
        height = gray.shape[0]
        search_start = int(height * 0.60)             
        white_fraction = (gray[search_start:] > 245).mean(axis=1)
        white_rows = np.where(white_fraction > 0.90)[0]
        if len(white_rows) < 20:
            return None
        return int(search_start + white_rows.min())

    @staticmethod
    def measure_scale_bar(img_rgb: np.ndarray, strip_row: int) -> Optional[Tuple[int, int, int, int]]:
        """Black scale bar inside the strip. Returns (length_px, x_start, x_end, y) or None."""
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb
        height, width = gray.shape[:2]
        strip = gray[strip_row:min(height, strip_row + int(0.30 * (height - strip_row)) + 80), :]

        best = None
        for y in range(strip.shape[0]):
            black = np.where(strip[y] < 60)[0]
            if len(black) < 20:
                continue
            breaks = np.where(np.diff(black) > 3)[0]
            starts = np.r_[black[0], black[breaks + 1]]
            ends = np.r_[black[breaks], black[-1]]
            lengths = ends - starts + 1
            k = int(np.argmax(lengths))
            # a scale bar is a short, solid bar: ignore the full-width black footer
            # and thin text strokes
            if lengths[k] > 0.5 * width or lengths[k] < 20:
                continue
            if best is None or lengths[k] > best[0]:
                best = (int(lengths[k]), int(starts[k]), int(ends[k]), strip_row + y)
        return best

    @staticmethod
    def read_scale_bar_label(img_rgb: np.ndarray, bar: Optional[Tuple[int, int, int, int]]
                             ) -> Tuple[Optional[float], str]:
        """OCR the label under the bar (e.g. '100 nm'). Returns (value_in_nm, raw_text)."""
        if not _TESSERACT_AVAILABLE or bar is None:
            return None, ""
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb
        bar_px, x0, x1, y = bar

        y_bottom = y    # bottom edge of the bar
        while y_bottom + 1 < gray.shape[0] and gray[y_bottom + 1, (x0 + x1) // 2] < 60:
            y_bottom += 1
        pad = max(20, bar_px // 2)
        zone = gray[y_bottom + 2: y_bottom + 72, max(0, x0 - pad): min(gray.shape[1], x1 + pad)]
        if zone.size == 0:
            return None, ""

        zone = cv2.resize(zone, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        _, zone = cv2.threshold(zone, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        zone = cv2.copyMakeBorder(zone, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

        raw_text = ""
        for config in ("--psm 7 --oem 3", "--psm 6 --oem 3"):
            raw_text = pytesseract.image_to_string(zone, config=config).strip()
            cleaned = raw_text.lower().replace("μ", "u").replace("µ", "u").replace("nn", "nm")
            match = re.search(r"(\d+\.?\d*)\s*(nm|um|mm|pm)", cleaned)
            if match:
                return float(match.group(1)) * _UNIT_TO_NM[match.group(2)], raw_text
        return None, raw_text

    # ------------------------------------------------------------ main entry
    def get_calibration(self, path: str, img_rgb: np.ndarray,
                        fallback_ratio: float = 1.0) -> TEMCalibrationResult:
        """
        path           : image file on disk (needed to read the TIFF header)
        img_rgb        : full image as loaded by data_reader.load (picture + strip)
        fallback_ratio : manual nm/px from the sidebar
        """
        strip_row = self.find_info_strip_row(img_rgb)
        header_ratio = self.read_header_nm_per_px(path)

        bar = self.measure_scale_bar(img_rgb, strip_row) if strip_row else None
        label_nm, ocr_text = self.read_scale_bar_label(img_rgb, bar)
        bar_ratio = (label_nm / bar[0]) if (bar and label_nm) else None

        if header_ratio:
            nm_per_px, source = header_ratio, "header"
        elif bar_ratio:
            nm_per_px, source = bar_ratio, "scale bar"
        else:
            nm_per_px, source = fallback_ratio, "fallback"

        result = TEMCalibrationResult(
            nm_per_px=nm_per_px, source=source, crop_row=strip_row,
            header_nm_per_px=header_ratio, bar_px=bar[0] if bar else None,
            bar_label_nm=label_nm, bar_nm_per_px=bar_ratio, ocr_text=ocr_text,
        )
        if header_ratio and bar_ratio:
            result.header_vs_bar_pct = 100.0 * abs(header_ratio - bar_ratio) / header_ratio

        result.message = self._build_message(result)
        if strip_row:
            result.audit_image = self._build_audit_image(img_rgb, strip_row, bar, result)
        return result

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _build_message(r: TEMCalibrationResult) -> str:
        msg = f"{r.nm_per_px:.4f} nm/px from the {r.source}"
        if r.bar_px and r.bar_label_nm:
            msg += f" | detected bar: {r.bar_px} px = {r.bar_label_nm:g} nm"
        if r.header_vs_bar_pct is not None:
            msg += f" (header and bar agree within {r.header_vs_bar_pct:.2f}%)"
        elif r.source == "fallback":
            msg += " (no header and no readable scale bar)"
        return msg

    @staticmethod
    def _build_audit_image(img_rgb, strip_row, bar, r: TEMCalibrationResult) -> np.ndarray:
        """Info strip with the measured bar in red, and what was detected / used underneath."""
        roi = img_rgb[strip_row:, :].copy()
        if bar:
            bar_px, x0, x1, y = bar
            ly = y - strip_row
            cv2.line(roi, (x0, ly), (x1, ly), (255, 0, 0), 2)
            cv2.circle(roi, (x0, ly), 4, (255, 0, 0), -1)
            cv2.circle(roi, (x1, ly), 4, (255, 0, 0), -1)

        if bar and r.bar_label_nm:
            line1 = f"Detected: bar = {bar[0]} px, label = {r.bar_label_nm:g} nm  ->  {r.bar_nm_per_px:.4f} nm/px"
        elif bar:
            line1 = f"Detected: bar = {bar[0]} px, label not readable"
        else:
            line1 = "Detected: no scale bar found"
        header_txt = f"{r.header_nm_per_px:.4f} nm/px" if r.header_nm_per_px else "none"
        line2 = f"Header: {header_txt}   |   Used: {r.nm_per_px:.4f} nm/px ({r.source})"

        roi = cv2.copyMakeBorder(roi, 0, 100, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for text, offset in ((line1, 58), (line2, 18)):
            cv2.putText(roi, text, (10, roi.shape[0] - offset), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 0, 0), 2, cv2.LINE_AA)
        return roi


def invert_for_dark_particles(img_rgb: np.ndarray) -> np.ndarray:
    """TEM bright-field: particles are dark on a light background. The detector was
    trained on bright particles, so it is given the inverted picture."""
    return 255 - img_rgb
