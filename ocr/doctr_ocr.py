"""DocTR word-level bounding box detection - Production Version."""

import time
import numpy as np
from typing import List, Dict, Tuple, Optional
from PIL import Image

# ---------------------------------------------------------------------------
# Core Helpers
# ---------------------------------------------------------------------------

def _rotate_image(image: Image.Image, angle: int) -> Image.Image:
    if angle == 0: return image
    elif angle == 90: return image.transpose(Image.ROTATE_90)
    elif angle == 180: return image.transpose(Image.ROTATE_180)
    elif angle == 270: return image.transpose(Image.ROTATE_270)
    return image

def _unproject_bbox(bbox: list, angle: int, orig_w: int, orig_h: int) -> list:
    x1, y1, x2, y2 = bbox
    if angle == 0: return [x1, y1, x2, y2]
    elif angle == 90: return [orig_w - 1 - y2, x1, orig_w - 1 - y1, x2]
    elif angle == 180: return [orig_w - 1 - x2, orig_h - 1 - y2, orig_w - 1 - x1, orig_h - 1 - y1]
    elif angle == 270: return [y1, orig_h - 1 - x2, y2, orig_h - 1 - x1]
    return bbox

def _compute_iou(a: list, b: list) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0: return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)

def _nms_words(words: list, iou_threshold: float = 0.3) -> list:
    if not words: return []
    words = sorted(words, key=lambda w: w["confidence"], reverse=True)
    suppressed = [False] * len(words)
    kept = []
    for i, w in enumerate(words):
        if suppressed[i]: continue
        kept.append(w)
        for j in range(i + 1, len(words)):
            if not suppressed[j] and _compute_iou(w["bbox"], words[j]["bbox"]) > iou_threshold:
                suppressed[j] = True
    return kept

# ---------------------------------------------------------------------------
# API Functions
# ---------------------------------------------------------------------------

def load_doctr_model(det_arch: str = "db_resnet50", reco_arch: str = "crnn_vgg16_bn", device: str = "auto"):
    import torch
    from doctr.models import ocr_predictor
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    
    predictor = ocr_predictor(det_arch=det_arch, reco_arch=reco_arch, pretrained=True)
    if device in ["cuda", "mps"]:
        predictor = predictor.to(torch.device(device))
    return predictor, device

def run_doctr(predictor, images: List[Image.Image], batch_size: int = 8) -> Tuple[list, float]:
    """
    Wrapper function to maintain compatibility with run.py.
    Calls the multi-orientation logic.
    """
    return run_doctr_multi_orientation(predictor, images, batch_size=batch_size)

def run_doctr_multi_orientation(
    predictor,
    images: List[Image.Image],
    iou_threshold: float = 0.3,
    batch_size: int = 8, 
) -> Tuple[list, float]:
    angles = [0, 90, 180, 270]
    angle_results = {a: [[] for _ in images] for a in angles}
    start_time = time.perf_counter()

    for angle in angles:
        for b_start in range(0, len(images), batch_size):
            b_imgs = images[b_start : b_start + batch_size]
            rot_imgs = [_rotate_image(img, angle) for img in b_imgs]
            np_imgs = [np.array(img.convert("RGB")) for img in rot_imgs]
            result = predictor(np_imgs)
            #print(result) To check the DOCTR result
            for p_idx, page in enumerate(result.pages):
                g_idx = b_start + p_idx
                orig_w, orig_h = images[g_idx].size
                rot_w, rot_h = rot_imgs[p_idx].size
                for block in page.blocks:
                    for line in block.lines:
                        for word in line.words:
                            (x_min, y_min), (x_max, y_max) = word.geometry
                            orig_bbox = _unproject_bbox(
                                [int(x_min*rot_w), int(y_min*rot_h), int(x_max*rot_w), int(y_max*rot_h)],
                                angle, orig_w, orig_h
                            )
                            angle_results[angle][g_idx].append({
                                "text": word.value,
                                "confidence": round(word.confidence, 4),
                                "bbox": orig_bbox,
                                "angle": angle
                            })
        print(f"    Orientation {angle}° check complete.")

    all_pages = []
    for g_idx, img in enumerate(images):
        best_a, max_s = 0, -1
        for a in angles:
            words = angle_results[a][g_idx]
            if not words: continue
            score = len(words) * (sum(w['confidence'] for w in words)/len(words))
            if score > max_s: max_s, best_a = score, a
        
        candidates = []
        for a in angles:
            for w in angle_results[a][g_idx]:
                if a == best_a: w["confidence"] += 5.0
                candidates.append(w)
        
        merged = _nms_words(candidates, iou_threshold=iou_threshold)
        for w in merged: 
            if w["confidence"] > 1.0: w["confidence"] -= 5.0
            
        all_pages.append({
            "image_width": img.size[0],
            "image_height": img.size[1],
            "words": merged
        })

    return all_pages, time.perf_counter() - start_time