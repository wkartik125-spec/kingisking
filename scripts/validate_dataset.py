"""Validate a YOLO-format dataset and write reports (and optionally the dataset YAML).
Example: python scripts/validate_dataset.py --dataset data/dataset --write-yaml
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.dataset_manager import create_dataset_yaml, save_report, validate_dataset  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate a local YOLO dataset.")
    ap.add_argument("--dataset", default="data/dataset")
    ap.add_argument("--reports", default="outputs/reports")
    ap.add_argument("--skip-image-check", action="store_true", help="Faster: do not open every image.")
    ap.add_argument("--write-yaml", action="store_true", help="Write training/dataset.yaml for this dataset.")
    args = ap.parse_args(argv)
    rep = validate_dataset(args.dataset, check_images=not args.skip_image_check)
    jp, cp = save_report(rep, args.reports)
    print(json.dumps({k: v for k, v in rep.to_dict().items()
                      if k not in ("missing_labels", "orphan_labels", "invalid_class_ids", "invalid_boxes",
                                   "unreadable_images")}, indent=2))
    print(f"Reports: {jp} , {cp}")
    if args.write_yaml:
        print("YAML written:", create_dataset_yaml(args.dataset, "training/dataset.yaml"))
    return 0 if rep.issues_count == 0 and rep.image_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
