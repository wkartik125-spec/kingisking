"""Split unsplit images+labels into train/val/test BY RECORDING (avoids frame leakage).
Frames named '<video>__f000123.jpg' (from extract_frames.py) are kept together.
Example: python scripts/split_dataset.py --source data/annotated --dataset data/dataset
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.dataset_manager import apply_split, group_key, list_images, split_by_group  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Split a labelled image folder by recording.")
    ap.add_argument("--source", required=True, help="Folder with images and matching .txt labels.")
    ap.add_argument("--dataset", default="data/dataset")
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--move", action="store_true", help="Move instead of copy.")
    args = ap.parse_args(argv)
    images = list_images(args.source)
    if not images:
        print("[ERROR] No images found in", args.source)
        return 1
    groups = {group_key(p.name) for p in images}
    if len(groups) == len(images):
        print("[WARNING] No recording information in file names: every image is treated as its own group, "
              "so frames of one video may land in different splits. Use scripts/extract_frames.py names.")
    if len(groups) < 3:
        print(f"[WARNING] Only {len(groups)} recording(s) found. Splitting by recording needs at least 3 different "
              "videos to fill train/val/test; otherwise some splits will be empty. Collect more recordings.")
    split = split_by_group(images, (args.train, args.val, args.test), args.seed)
    print(apply_split(split, args.source, args.dataset, move=args.move))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
