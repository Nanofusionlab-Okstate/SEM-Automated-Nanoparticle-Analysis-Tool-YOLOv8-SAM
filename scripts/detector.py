# -*- coding: utf-8 -*-
"""
Hybrid particle detector: YOLO finds candidate boxes, SAM turns them into masks,
and an adaptive-threshold pass rescues particles YOLO missed. Touching particles are
split with a watershed, then masks are filtered by size and shape.

Updated: Oct 2026
@author: Karishma Begum
"""
import os
import numpy as np
import cv2
import torch
from pathlib import Path
from segment_anything import sam_model_registry, SamPredictor

# ---------------------------
# Paths
# ---------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
YOLO_CKPT = PROJECT_ROOT / "best12x.pt"
VIT_H_CKPT = PROJECT_ROOT / "sam_vit_h_4b8939.pth"
MOBILE_SAM_CKPT = PROJECT_ROOT / "mobile_sam.pt"

def _pick_torch_device():
    """Use the GPU when CUDA is available, otherwise the CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"

# Models are loaded once and reused for every image
_YOLO_MODEL = None
_SAM_PREDICTOR = None

def _get_yolo():
    """Return the YOLO model, loading it on first use."""
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        from ultralytics import YOLO
        _YOLO_MODEL = YOLO(str(YOLO_CKPT))
    return _YOLO_MODEL

def _get_sam_predictor(device):
    """Return the SAM ViT-H predictor, loading it on first use."""
    global _SAM_PREDICTOR
    if _SAM_PREDICTOR is None:
        sam = sam_model_registry["vit_h"](checkpoint=str(VIT_H_CKPT))
        sam.to(device=device)
        _SAM_PREDICTOR = SamPredictor(sam)
    return _SAM_PREDICTOR

def find_label_crop_row(img_rgb, scan_bottom_frac=0.12, dark_thresh=35, min_dark_ratio=0.90, min_label_rows_frac=0.15):
    """
    Find the row where the black SEM footer bar starts, so it can be cropped off.

    Only the bottom `scan_bottom_frac` of the image is scanned. A row counts as footer
    when more than `min_dark_ratio` of its pixels are darker than `dark_thresh`.

    Returns:
        (crop_row, label_found). If no footer is found, crop_row is the image height.
    """
    if img_rgb is None: return None, False
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb.copy()
    h, w = gray.shape[:2]
    y0 = int(h * (1.0 - scan_bottom_frac))
    bottom = gray[y0:, :]
    dark_ratio_per_row = (bottom < dark_thresh).mean(axis=1)
    label_found = (dark_ratio_per_row > min_dark_ratio).mean() > min_label_rows_frac

    if not label_found: return h, False

    # Footer starts at the first long run of dark rows
    run = 0
    run_needed = max(12, int(0.02 * h))
    for i, r in enumerate(dark_ratio_per_row):
        if r > min_dark_ratio:
            run += 1
            if run >= run_needed:
                return int(np.clip(y0 + i - run_needed + 1, 0, h)), True
        else: run = 0
    return y0, True

def apply_watershed_split(mask_binary):
    """
    Split touching particles in one binary mask with a distance-transform watershed
    (similar to ImageJ's Process > Binary > Watershed).

    Returns:
        List of binary masks; the input mask alone if no split is found.
    """
    mask_8u = (mask_binary * 255).astype(np.uint8)

    # 1. Distance of every pixel to the particle edge
    dist_transform = cv2.distanceTransform(mask_8u, cv2.DIST_L2, 5)

    # 2. Markers: pixels above 40% of the maximum distance (one blob per particle core)
    _, markers_img = cv2.threshold(dist_transform, 0.4 * dist_transform.max(), 255, 0)
    markers_img = np.uint8(markers_img)

    # 3. Number the markers
    num_labels, markers = cv2.connectedComponents(markers_img)

    if num_labels <= 2: # Background + 1 marker: nothing to split
        return [mask_binary]

    # 4. Grow the markers back to the mask outline
    rgb_mask = cv2.cvtColor(mask_8u, cv2.COLOR_GRAY2RGB)
    markers = cv2.watershed(rgb_mask, markers)

    # Marker labels run from 1 to num_labels - 1 (0 is background). The watershed also
    # floods the empty area around the particle, so each piece is cut back to the original mask.
    split_results = []
    for label in range(1, num_labels):
        m = np.zeros_like(mask_binary)
        m[(markers == label) & (mask_binary > 0)] = 1
        if np.sum(m) > 0:
            split_results.append(m)

    return split_results

# ---------------------------
#  HYBRID DETECTION
# ---------------------------
def object_detection(
    img_x,
    img_meta=None,
    path_to_image=None,
    img_size=1024,
    pred_score=0.25,
    overlap_thr=0.25,
    save=False,
    s_txt=False,
    min_area_px=20,
    min_circularity=0.80,
    max_aspect_ratio=9,
    out_dir=None,
    skip_label_crop=False,
):
    """
    Detect and segment particles in one micrograph.

    Steps: crop the footer, find boxes with YOLO (two scales), segment them with SAM,
    rescue missed particles by adaptive threshold, split touching particles, then keep
    masks that pass the size and shape filters.

    Args:
        img_x: RGB or grayscale image.
        path_to_image: Source file path; used to name and place the YOLO-boxes picture.
        img_size: YOLO input size for the first pass (a second pass runs at 640).
        pred_score: YOLO confidence threshold.
        overlap_thr: YOLO NMS IoU threshold.
        min_area_px: Minimum particle area in pixels.
        min_circularity: Keep particles with circularity above this value.
        max_aspect_ratio: Keep particles with aspect ratio below this value.
        out_dir: Folder for the YOLO-boxes picture; defaults to outputs/<image name>.
        skip_label_crop: Skip footer detection (TEM strip is already removed).
        img_meta, save, s_txt: Not used; kept so existing calls still work.

    Returns:
        (masks (N, H, W) uint8 stack, boxes as [x1, y1, x2, y2] lists,
        analysis image, crop row, footer-found flag). Empty masks if nothing passes.
    """
    device = _pick_torch_device()

    if img_x is None:
        return np.array([]), [], None, None, False

    # --- 1) PRE-PROCESSING & CROPPING ---
    if skip_label_crop:
        crop_row, label_found = img_x.shape[0], False
    else:
        crop_row, label_found = find_label_crop_row(img_x)
    analysis_img = img_x[:crop_row, :] if label_found else img_x
    h_adj, w_adj = analysis_img.shape[:2]

    # Make sure the image is 3-channel RGB
    if analysis_img.ndim == 2:
        analysis_img = cv2.cvtColor(analysis_img, cv2.COLOR_GRAY2RGB)
    elif analysis_img.shape[2] == 4:
        analysis_img = analysis_img[:, :, :3]

    gray_for_rescue = cv2.cvtColor(analysis_img, cv2.COLOR_RGB2GRAY)
    all_raw_masks = []
    all_raw_bboxes = []

    # Canvas for the picture of all detected boxes
    bbox_panel = cv2.cvtColor(analysis_img.copy(), cv2.COLOR_RGB2BGR)

    # --- 2) PRIMARY YOLO + SAM DETECTION ---
    model = _get_yolo()

    scales = [img_size, 640] if img_size > 640 else [img_size]
    all_yolo_bboxes = []

    # Predict at each scale; rect=True keeps the aspect ratio
    for sz in scales:
        results = model.predict(
            source=analysis_img,
            imgsz=sz,
            conf=pred_score,
            iou=overlap_thr,
            rect=True,
            agnostic_nms=True,
            device=device,
            verbose=False
        )
        if results[0].boxes:
            all_yolo_bboxes.extend(results[0].boxes.xyxy.tolist())

    # Remove boxes found twice across scales (NMS with equal scores)
    if len(all_yolo_bboxes) > 0:
        boxes_tensor = torch.tensor(all_yolo_bboxes, device=device)
        scores = torch.ones(len(boxes_tensor), device=device)
        keep_indices = torch.ops.torchvision.nms(boxes_tensor, scores, iou_threshold=0.35)
        yolo_bboxes = boxes_tensor[keep_indices].cpu().numpy().tolist()
    else:
        yolo_bboxes = []

    if len(yolo_bboxes) > 0:
        for box in yolo_bboxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(bbox_panel, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # SAM turns every YOLO box into a particle mask
        predictor = _get_sam_predictor(device)
        predictor.set_image(analysis_img)

        input_boxes = torch.tensor(yolo_bboxes, device=device, dtype=torch.float32)
        transformed_boxes = predictor.transform.apply_boxes_torch(input_boxes, (h_adj, w_adj))

        masks_torch, _, _ = predictor.predict_torch(None, None, boxes=transformed_boxes, multimask_output=False)
        masks_yolo = masks_torch.detach().cpu().numpy().squeeze()

        if masks_yolo.ndim == 2:  # a single box gives a 2D array
            masks_yolo = np.expand_dims(masks_yolo, axis=0)

        for i, m in enumerate(masks_yolo):
            all_raw_masks.append((m > 0).astype("uint8"))
            all_raw_bboxes.append(yolo_bboxes[i])

    # --- 3) ADAPTIVE THRESHOLD (RESCUE) ---
    # Block size scales with image width so large particles do not fragment
    dynamic_block = max(35, int(w_adj / 20) | 1)

    thresh = cv2.adaptiveThreshold(
        gray_for_rescue,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        dynamic_block,
        5
    )
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)  # remove specks

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area_px <= area < 0.05 * h_adj * w_adj:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])

                # Skip contours whose centre lies inside a YOLO box (already detected)
                is_duplicate = False
                for bx in yolo_bboxes:
                    if bx[0] <= cx <= bx[2] and bx[1] <= cy <= bx[3]:
                        is_duplicate = True
                        break

                if not is_duplicate:
                    m_res = np.zeros((h_adj, w_adj), dtype=np.uint8)
                    cv2.drawContours(m_res, [cnt], -1, 1, -1)
                    all_raw_masks.append(m_res)
                    x, y, w, h = cv2.boundingRect(cnt)
                    all_raw_bboxes.append([float(x), float(y), float(x+w), float(y+h)])

                    cv2.rectangle(bbox_panel, (x, y), (x + w, y + h), (0, 255, 0), 1)

    # Save the boxes picture once, after all boxes are drawn
    if path_to_image:
        if out_dir:
            save_dir = Path(out_dir)
            orig_name = save_dir.name
        else:
            orig_name = Path(path_to_image).stem
            save_dir = PROJECT_ROOT / "outputs" / orig_name
        save_dir.mkdir(exist_ok=True, parents=True)
        cv2.imwrite(str(save_dir / f"{orig_name}_yolo_boxes.png"), bbox_panel)

    # --- 4) WATERSHED SPLIT & FILTERING ---
    filtered_masks = []
    filtered_bboxes = []

    for mask_binary in all_raw_masks:
        # Split merged particles
        potential_splits = apply_watershed_split(mask_binary)

        for sm in potential_splits:
            area = int(np.sum(sm))

            # Filter 1: size
            if area < min_area_px:
                continue

            cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts: continue
            cnt = max(cnts, key=cv2.contourArea)

            perim = cv2.arcLength(cnt, True)
            circularity = (4.0 * np.pi * area) / (perim * perim + 1e-6)
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect_ratio = max(bw, bh) / max(1, min(bw, bh))

            # Filter 2: shape
            if circularity > min_circularity and aspect_ratio < max_aspect_ratio:
                filtered_masks.append(sm)
                filtered_bboxes.append([float(x), float(y), float(x+bw), float(y+bh)])

    # --- 5) OUTPUT ---
    if not filtered_masks:
        return np.array([]), [], analysis_img, crop_row, label_found

    final_masks_stack = np.stack(filtered_masks)

    return final_masks_stack, filtered_bboxes, analysis_img, crop_row, label_found
