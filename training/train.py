"""Train the three-class YOLO model locally.

Example:
    python training/train.py --data training/dataset.yaml --weights models/base/yolo11n.pt \
        --epochs 50 --imgsz 640 --batch 16 --lr0 0.01 --device auto

Rules enforced here:
* --weights must be a LOCAL .pt file. A bare model name like "yolo11n.pt" that does not
  exist on disk would make Ultralytics download it, so the script stops instead.
* The dataset YAML must declare exactly {0: Drone, 1: Bird, 2: Helicopter}.
* Nothing is downloaded and no result is invented. Metrics come from Ultralytics' own run files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import yaml  # noqa: E402

from config.settings import DEFAULT_CLASS_NAMES  # noqa: E402
from core.model_manager import available_devices, resolve_device  # noqa: E402


def check_inputs(data_yaml: Path, weights: Path) -> dict:
    if not weights.is_file() or weights.suffix.lower() != ".pt":
        raise SystemExit(f"[ERROR] Base weights not found: {weights}\n"
                         "Copy a pretrained .pt file to your computer first (one-time download), then pass its path "
                         "with --weights. This script never downloads models.")
    if not data_yaml.is_file():
        raise SystemExit(f"[ERROR] Dataset YAML not found: {data_yaml}\n"
                         "Create it on the Dataset Management page or with scripts/validate_dataset.py --write-yaml.")
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = {int(k): str(v) for k, v in (cfg.get("names") or {}).items()}
    if {k: v.lower() for k, v in names.items()} != {k: v.lower() for k, v in DEFAULT_CLASS_NAMES.items()}:
        raise SystemExit("[ERROR] Dataset YAML 'names' must be exactly {0: Drone, 1: Bird, 2: Helicopter}. "
                         f"Found: {names}")
    base = Path(cfg.get("path", data_yaml.parent))
    base = base if base.is_absolute() else (data_yaml.parent / base).resolve()
    for key in ("train", "val"):
        p = base / cfg.get(key, "")
        if not p.exists():
            raise SystemExit(f"[ERROR] '{key}' folder from the YAML does not exist: {p}")
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train EYES OF THE DEVIL three-class YOLO model (offline).")
    ap.add_argument("--data", default=str(ROOT / "training" / "dataset.yaml"))
    ap.add_argument("--weights", required=True, help="LOCAL base .pt weights (no download).")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="Lower this if you run out of memory; -1 = auto on GPU.")
    ap.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate (documented, not tuned).")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda:0 ...")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="Use only this fraction of the training images (0.1-1.0). Good for quick test runs.")
    ap.add_argument("--project", default=str(ROOT / "outputs" / "training"))
    ap.add_argument("--name", default=datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--resume", default="", help="Path to a last.pt of an interrupted run to resume.")
    ap.add_argument("--copy-best-to-models", action="store_true",
                    help="After training copy best.pt to models/best.pt (a backup of any old file is kept).")
    args = ap.parse_args(argv)

    try:
        from ultralytics import YOLO  # noqa: WPS433
    except ImportError:
        raise SystemExit("[ERROR] 'ultralytics' is not installed. Run: pip install -r requirements.txt")

    device = resolve_device(args.device)
    print(f"[INFO] Device: {device} (available: {available_devices()})")

    if args.resume:
        last = Path(args.resume)
        if not last.is_file():
            raise SystemExit(f"[ERROR] Resume checkpoint not found: {last}")
        model = YOLO(str(last))
        results = model.train(resume=True)
    else:
        data_yaml, weights = Path(args.data).resolve(), Path(args.weights).resolve()
        check_inputs(data_yaml, weights)
        model = YOLO(str(weights))
        results = model.train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                              lr0=args.lr0, device=device, workers=args.workers, project=args.project,
                              name=args.name, exist_ok=False, plots=True, val=True,
                              fraction=min(max(args.fraction, 0.01), 1.0))
    save_dir = Path(getattr(results, "save_dir", None) or getattr(model.trainer, "save_dir", args.project))
    summary = {"finished_at": datetime.now().isoformat(timespec="seconds"), "run_dir": str(save_dir),
               "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch, "lr0": args.lr0, "fraction": args.fraction, "device": device,
               "note": "Metrics are in results.csv inside run_dir (written by Ultralytics)."}
    (save_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    best = save_dir / "weights" / "best.pt"
    print(f"[DONE] Run folder: {save_dir}\n[DONE] Best weights: {best}")
    if args.copy_best_to_models and best.is_file():
        dst = ROOT / "models" / "best.pt"
        if dst.exists():
            dst.rename(dst.with_name(f"best_backup_{datetime.now():%Y%m%d_%H%M%S}.pt"))
        dst.write_bytes(best.read_bytes())
        print(f"[DONE] Copied to {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
