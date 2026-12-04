# -*- coding: utf-8 -*-
"""
Updated: November 2026
@author: Karishma Begum
Description: Saves the result values shown on the UI (calibration, particle count,
             average size, spacing, FFT, coverage, ...) as one picture, placed
             to the right of the segmented image, so the numbers are kept in the
             output folder and do not disappear when the UI is cleared.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

_LABEL_COLOR = (51, 51, 51)       # same dark grey as the UI labels  (#333333)
_VALUE_COLOR = (13, 27, 42)       # same navy as the UI values       (#0d1b2a)
_NOTE_COLOR = (110, 110, 110)


def build_summary_rows(df, ratio, unit, count, diameter_col, is_perspective=False):
    """
    Returns a list of (label, value_text, note_text) in the same order and with the
    same wording as the metric boxes on the UI.
    """
    rows = [("Calibration", f"{ratio:.3f} {unit}/px", "")]
    rows.append(("Total Particles", f"{count}", ""))

    if df is not None and not df.empty:
        rows.append(("Avg Particle Size", f"{df[diameter_col].mean():.1f} {unit}", ""))

        if is_perspective and "Contact_Angle_deg" in df.columns:
            rows.append(("Mean Contact Angle (θ)",
                         f"{df['Contact_Angle_deg'].mean():.1f}° ± {df['Contact_Angle_deg'].std():.1f}°", ""))
            if f"Height_{unit}" in df.columns:
                rows.append(("Avg Particle Height", f"{df[f'Height_{unit}'].mean():.1f} {unit}", ""))

    nnd = df["Nearest_Neighbor_Dist"].mean() if (df is not None and not df.empty
                                                  and "Nearest_Neighbor_Dist" in df.columns) else 0.0
    rows.append(("Avg Spacing (NND)", f"{nnd:.1f} {unit}", ""))

    attrs = df.attrs if df is not None else {}
    fft_val = attrs.get("fft_spacing", 0.0)
    fft_dim = attrs.get("fft_dimension", 0)
    rows.append(("Global FFT Spacing", f"{fft_val:.1f} {unit}", f"Matrix: {fft_dim}x{fft_dim} px"))
    rows.append(("Surface Coverage", f"{attrs.get('surface_coverage', 0.0):.1f}%", ""))
    return rows


def _font(size, bold=True):
    """DejaVu Sans ships with matplotlib, so this works on any computer."""
    prop = "DejaVu Sans:bold" if bold else "DejaVu Sans"
    return ImageFont.truetype(font_manager.findfont(prop), size)


def save_summary_image(seg_image_path, out_path, rows):
    """
    seg_image_path : the segmented image (with its colour bar) already saved
    out_path       : where to write the combined picture (PNG)
    rows           : from build_summary_rows(...)
    """
    seg = cv2.imread(str(seg_image_path))
    if seg is None:
        return None
    seg = cv2.cvtColor(seg, cv2.COLOR_BGR2RGB)
    h, w = seg.shape[:2]

    # text sizes scale with the image height so the panel looks the same at any resolution
    label_f = _font(int(h * 0.0215))
    value_f = _font(int(h * 0.0265))
    note_f = _font(int(h * 0.0165), bold=False)

    pad = int(h * 0.025)
    longest = 0
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    for label, value, note in rows:
        for text, f in ((label, label_f), (value, value_f), (note, note_f)):
            longest = max(longest, int(probe.textlength(text, font=f)))
    panel_w = longest + 2 * pad

    panel = Image.new("RGB", (panel_w, h), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    row_h = (h - 2 * pad) / max(len(rows), 1)
    row_h = min(row_h, h * 0.125)
    y = pad
    for label, value, note in rows:
        draw.text((pad, y), label, font=label_f, fill=_LABEL_COLOR)
        draw.text((pad, y + int(h * 0.030)), value, font=value_f, fill=_VALUE_COLOR)
        if note:
            draw.text((pad, y + int(h * 0.064)), note, font=note_f, fill=_NOTE_COLOR)
        y += row_h

    combined = np.hstack([seg, np.array(panel)])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
    return str(out_path)
