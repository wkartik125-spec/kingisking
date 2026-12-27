"""Pure-Python/NumPy evaluation helpers (IoU, matching, precision/recall/F1)."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

Box = Sequence[float]  # (x1, y1, x2, y2)


def iou(a: Box, b: Box) -> float:
    """Intersection-over-Union of two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return float(inter / union) if union > 0 else 0.0


def precision_recall_f1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def match_detections(preds: List[Tuple[Box, float, int]], gts: List[Tuple[Box, int]],
                     iou_thr: float = 0.5) -> Tuple[List[float], int, int, int]:
    """Greedy one-to-one matching (highest confidence first), same class only.

    preds: [(box, confidence, class_id)], gts: [(box, class_id)].
    Returns (ious_of_true_positives, tp, fp, fn).
    """
    order = sorted(range(len(preds)), key=lambda i: -preds[i][1])
    used = set()
    ious: List[float] = []
    for i in order:
        pbox, _, pcls = preds[i]
        best, best_j = 0.0, -1
        for j, (gbox, gcls) in enumerate(gts):
            if j in used or gcls != pcls:
                continue
            v = iou(pbox, gbox)
            if v > best:
                best, best_j = v, j
        if best_j >= 0 and best >= iou_thr:
            used.add(best_j)
            ious.append(best)
    tp = len(ious)
    return ious, tp, len(preds) - tp, len(gts) - tp


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    """Convert a normalised YOLO box to pixel xyxy."""
    return ((cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h)


def safe_mean(values: Sequence[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    return float(arr.mean()) if arr.size else 0.0
