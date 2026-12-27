"""Evaluate a trained model on a local dataset split and save CSV + JSON reports.

Example:
    python training/evaluate.py --weights models/best.pt --data training/dataset.yaml --split val

Reported (all computed from real runs, never invented):
  precision, recall, F1, mAP@0.50, mAP@0.50:0.95, per-class metrics, confusion matrix,
  and mean IoU of matched detections (IoU>=0.5, computed by this script from predictions vs labels).
Tracking metrics (IDF1, HOTA, ID switches) need tracking ground truth that this project does not
have, so they are written as "not_computed".
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import cv2  # noqa: E402
import yaml  # noqa: E402

from config.settings import DEFAULT_CLASS_NAMES  # noqa: E402
from core.dataset_manager import label_path_for, list_images  # noqa: E402
from core.detector import validate_class_names  # noqa: E402
from core.model_manager import resolve_device  # noqa: E402
from utils.metrics import match_detections, safe_mean, yolo_to_xyxy  # noqa: E402


def mean_matched_iou(model, dataset_root: Path, split: str, conf: float, imgsz: int, device: str):
    """Run the model on every image of a split and average IoU of matched (TP) boxes per class."""
    split_root = dataset_root / "images" / split
    images = [p for p in list_images(dataset_root) if split_root in p.parents]
    per_class_ious = {i: [] for i in DEFAULT_CLASS_NAMES}
    for img in images:
        frame = cv2.imread(str(img))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        gts = []
        lbl = label_path_for(img, dataset_root)
        if lbl.is_file():
            for line in lbl.read_text().splitlines():
                p = line.split()
                if len(p) == 5:
                    gts.append((yolo_to_xyxy(*[float(v) for v in p[1:]], w, h), int(float(p[0]))))
        res = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes):
            for b, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                               res.boxes.cls.cpu().numpy().astype(int)):
                preds.append((tuple(float(v) for v in b), float(c), int(k)))
        for cid in DEFAULT_CLASS_NAMES:
            ious, *_ = match_detections([p for p in preds if p[2] == cid], [g for g in gts if g[1] == cid], 0.5)
            per_class_ious[cid] += ious
    return {DEFAULT_CLASS_NAMES[c]: (safe_mean(v) if v else None) for c, v in per_class_ious.items()}, len(images)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate the three-class model (offline).")
    ap.add_argument("--weights", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--data", default=str(ROOT / "training" / "dataset.yaml"))
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001, help="Low confidence is standard for mAP.")
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "reports"))
    args = ap.parse_args(argv)

    weights, data = Path(args.weights), Path(args.data)
    if not weights.is_file():
        raise SystemExit(f"[ERROR] Weights not found: {weights}. Train a model first or place it at models/best.pt.")
    if not data.is_file():
        raise SystemExit(f"[ERROR] Dataset YAML not found: {data}")
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("[ERROR] 'ultralytics' is not installed. Run: pip install -r requirements.txt")

    device = resolve_device(args.device)
    model = YOLO(str(weights))
    ok, msg = validate_class_names(model.names)
    if not ok:
        raise SystemExit(f"[ERROR] {msg}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    m = model.val(data=str(data), split=args.split, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=device,
                  plots=True, project=str(out / "ultralytics_val"), name=f"val_{stamp}", exist_ok=False)
    box = m.box
    per_class = []
    for pos, cid in enumerate(box.ap_class_index):
        per_class.append({"class_id": int(cid), "class_name": DEFAULT_CLASS_NAMES.get(int(cid), str(cid)),
                          "precision": float(box.p[pos]), "recall": float(box.r[pos]), "f1": float(box.f1[pos]),
                          "mAP50": float(box.ap50[pos]), "mAP50_95": float(box.ap[pos])})
    cfg = yaml.safe_load(data.read_text(encoding="utf-8")) or {}
    dataset_root = Path(cfg.get("path", data.parent))
    dataset_root = dataset_root if dataset_root.is_absolute() else (data.parent / dataset_root).resolve()
    iou_by_class, n_images = mean_matched_iou(model, dataset_root, args.split, 0.25, args.imgsz, device)
    for row in per_class:
        row["mean_iou_matched@0.5"] = iou_by_class.get(row["class_name"])

    overall = {"precision": float(box.mp), "recall": float(box.mr), "mAP50": float(box.map50),
               "mAP50_95": float(box.map),
               "f1": float(box.f1.mean()) if len(box.f1) else 0.0}
    report = {"created_at": datetime.now().isoformat(timespec="seconds"), "weights": str(weights),
              "dataset_yaml": str(data), "split": args.split, "device": device, "imgsz": args.imgsz,
              "images_evaluated": n_images, "overall": overall, "per_class": per_class,
              "tracking_metrics": {"IDF1": "not_computed", "HOTA": "not_computed", "id_switches": "not_computed",
                                   "reason": "No tracking ground-truth annotations are available."},
              "ultralytics_run_dir": str(m.save_dir),
              "note": "Values come from this evaluation run only."}
    cm = getattr(m, "confusion_matrix", None)
    if cm is not None and getattr(cm, "matrix", None) is not None:
        report["confusion_matrix"] = {"labels": list(DEFAULT_CLASS_NAMES.values()) + ["background"],
                                      "matrix": cm.matrix.tolist()}
    (out / f"evaluation_{stamp}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(out / f"evaluation_{stamp}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "class", "precision", "recall", "f1", "mAP50", "mAP50_95", "mean_iou_matched@0.5"])
        w.writerow(["overall", "all", overall["precision"], overall["recall"], overall["f1"], overall["mAP50"],
                    overall["mAP50_95"], ""])
        for r in per_class:
            w.writerow(["class", r["class_name"], r["precision"], r["recall"], r["f1"], r["mAP50"], r["mAP50_95"],
                        r["mean_iou_matched@0.5"]])
    print(json.dumps(report["overall"], indent=2))
    print(f"[DONE] Saved evaluation_{stamp}.json/.csv in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
