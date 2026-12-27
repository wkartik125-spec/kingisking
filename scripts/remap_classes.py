"""Convert a DOWNLOADED YOLO dataset (e.g. a Roboflow 'YOLOv8' export) to this project's classes.

Target classes: 0 Drone, 1 Bird, 2 Helicopter. Other classes (e.g. airplane) cause the image to be skipped.

Example:
  python scripts/remap_classes.py --source "C:\\Users\\HP\\Downloads\\drone-detection.v3" --tag rf1 --dest data/dataset
Custom names:  --map "uav=Drone" --map "plane=none"
Then:  python scripts/validate_dataset.py --dataset data/dataset --write-yaml
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.dataset_manager import remap_dataset  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Convert a downloaded YOLO dataset to Drone/Bird/Helicopter.")
    ap.add_argument("--source", required=True, help="Unzipped dataset folder that contains data.yaml")
    ap.add_argument("--dest", default="data/dataset")
    ap.add_argument("--tag", required=True, help="Short name for this dataset, e.g. rf1 (added to file names)")
    ap.add_argument("--map", action="append", default=[], help='Extra mapping "source_name=Drone|Bird|Helicopter|none"')
    ap.add_argument("--unmapped", choices=["skip-image", "drop-box"], default="skip-image")
    args = ap.parse_args(argv)
    extra = dict(m.split("=", 1) for m in args.map if "=" in m)
    try:
        res = remap_dataset(args.source, args.dest, args.tag, extra, args.unmapped)
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    print(json.dumps(res, indent=2))
    if res["images_copied"] == 0:
        print("[WARNING] Nothing was copied. Check the class names above and use --map.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
