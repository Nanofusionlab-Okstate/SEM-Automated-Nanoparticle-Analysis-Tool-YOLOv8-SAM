# -*- coding: utf-8 -*-
"""
Updated: November 2026
@author: Karishma Begum
Description: Particle segmentation for TEM bright-field micrographs
             (dark particles on a flat, lighter background).
             Counterpart of detector.py (object_detection) for TEM images.

Why a separate method: the YOLO + SAM detector in detector.py was trained on STEM
images (bright particles). On TEM it finds only the particles whose edges look
SEM-like and misses many large, low-texture dark particles. In TEM the particle
is simply darker than its surroundings, so a background-corrected threshold
finds every particle, large or small.

Steps
  1. Smooth the image slightly and remove slow background drift.
  2. Threshold the dark particles (level set from the background noise).
  3. Fill holes (textured particle interiors) and remove single-pixel noise.
  4. Split touching particles with a distance-transform watershed. Only real
     necks are split: an elongated or large particle stays in one piece.
  5. Remove noise (smaller than `min_area_px`).

Output has the same layout as detector.object_detection, so the rest of the
pipeline (particle_analysis, visualize_mask, ...) is unchanged.
"""

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import h_maxima
from skimage.segmentation import watershed


def segment_dark_particles(
    img_rgb,
    min_area_px=20,
    min_circularity=0.0,        # TEM: keep irregular / necked particles (0 = off)
    max_aspect_ratio=1e9,       # TEM: no aspect-ratio filter (large value = off)
    smooth_sigma=2.0,           # px, removes grain noise before thresholding
    background_sigma=150.0,     # px, scale of the slow background drift
    k_sigma=2.5,                # how many noise-sigmas below the background counts as particle
    split_height_px=3.5,        # watershed: neck depth (px) needed to split two particles
    dark_particles=True,        # False: bright particles on a dark background
):
    """
    Returns (masks, boxes, analysis_img, crop_row, label_found) like object_detection.
        masks : (N, H, W) uint8, one binary mask per particle
        boxes : list of [x1, y1, x2, y2]
    """
    if img_rgb is None:
        return np.array([]), [], None, None, False

    analysis_img = img_rgb[:, :, :3] if img_rgb.ndim == 3 else cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
    gray = cv2.cvtColor(analysis_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if not dark_particles:
        gray = 255.0 - gray
    h, w = gray.shape
    crop_row, label_found = h, False

    # 1) smooth + remove slow background drift
    smooth = cv2.GaussianBlur(gray, (0, 0), smooth_sigma)
    flat = smooth - cv2.GaussianBlur(smooth, (0, 0), background_sigma)

    # 2) threshold: background level and noise from robust statistics
    bg = np.median(flat)
    noise = np.median(np.abs(flat - bg)) * 1.4826
    first_cut = bg - k_sigma * noise
    dark = flat[flat < first_cut]
    thr = first_cut if dark.size < 100 else min(first_cut, 0.5 * (bg + np.median(dark)))
    mask = (flat < thr).astype(np.uint8)

    # 3) fill textured interiors, remove isolated noise
    mask = ndi.binary_fill_holes(mask).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # 4) split touching particles only where there is a real neck
    dist = cv2.GaussianBlur(ndi.distance_transform_edt(mask).astype(np.float32), (0, 0), 2.0)
    peaks = h_maxima(dist, split_height_px) & (mask > 0)
    markers, _ = ndi.label(peaks)
    labels = watershed(-dist, markers, mask=mask > 0)

    # 5) noise + optional shape filters, then package
    masks, boxes = [], []
    for p in regionprops(labels):
        if p.area < min_area_px:
            continue
        m = (labels == p.label).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        perim = cv2.arcLength(cnt, True)
        circ = 4.0 * np.pi * p.area / (perim * perim + 1e-6)
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if circ < min_circularity or aspect >= max_aspect_ratio:
            continue
        masks.append(m)
        boxes.append([float(x), float(y), float(x + bw), float(y + bh)])

    if not masks:
        return np.array([]), [], analysis_img, crop_row, label_found
    return np.stack(masks), boxes, analysis_img, crop_row, label_found
