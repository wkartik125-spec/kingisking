"""Extract frames from a local video for labelling.
Example: python scripts/extract_frames.py --video data/raw/clip.mp4 --every 30 --out data/extracted_frames
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.dataset_manager import extract_frames  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Extract every Nth frame of a video as JPG.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="data/extracted_frames")
    ap.add_argument("--every", type=int, default=30, help="Save one frame every N frames.")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = no limit.")
    args = ap.parse_args(argv)
    try:
        print(extract_frames(args.video, args.out, args.every, args.max_frames))
    except (ValueError, OSError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
