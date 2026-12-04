# -*- coding: utf-8 -*-
"""
Updated: April 2026
@author: Karishma 
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def visualize_yolo_boxes(img, bboxes, save_path, linewidth=1.6):
    """
    Draw YOLO xyxy boxes on image and save for refrence.

    img: np.ndarray (H,W,3) RGB or BGR (we'll display as-is)
    bboxes: list of [x1,y1,x2,y2]
    save_path: output file path
    """
    if img is None:
        return

    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
    ax.imshow(img)

    if bboxes is not None and len(bboxes) > 0:
        for b in bboxes:
            try:
                x1, y1, x2, y2 = [float(v) for v in b]
            except Exception:
                continue

            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)

            rect = plt.Rectangle(
                (x1, y1), w, h,
                fill=False,
                linewidth=linewidth
            )
            ax.add_patch(rect)

    ax.axis("off")
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
