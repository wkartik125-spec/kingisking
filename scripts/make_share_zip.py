"""Build a small zip of this project to send to a friend.

Run from the project folder (the one that contains app.py):
    python scripts\\make_share_zip.py
Result: EYES-OF-THE-DEVIL-share.zip on your Desktop (or the current folder if there is no Desktop).

Included : source code, docs, the 3 friend files, models/best.pt (if present).
Left out : .venv, your dataset, outputs/training runs, the detection database (your sessions),
           update_backup folders, caches, and your personal dataset path (training/dataset.yaml is replaced
           by a clean template).
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOP = "eyes-of-the-devil"
DIRS = ["config", "core", "database", "pages", "scripts", "training", "utils", "docs", ".streamlit", "tests"]
FILES = ["app.py", "requirements.txt", "README.md", "HOW_TO_RUN.txt", "SETUP_FIRST_TIME.bat", "START_APP.bat",
         "run_app.bat", "run_app.sh", ".gitignore", ".env.example", "conftest.py", "VERIFICATION_REPORT.md"]
NEED = ["app.py", "HOW_TO_RUN.txt", "SETUP_FIRST_TIME.bat", "START_APP.bat", "requirements.txt"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".venv", "venv", "update_backup"}
SKIP_SUFFIX = {".pyc", ".pyo", ".db", ".pt"}
EMPTY_DIRS = ["data/raw", "data/dataset", "data/extracted_frames", "data/processed", "data/annotated",
              "data/tmp", "outputs/videos", "outputs/reports", "outputs/exports", "outputs/logs",
              "outputs/training", "models/base"]
YAML_TEMPLATE = """# Template dataset file (needed only if you train a new model).
# Class IDs must stay: 0 Drone, 1 Bird, 2 Helicopter.
path: ../data/dataset
train: images/train
val: images/val
names:
  0: Drone
  1: Bird
  2: Helicopter
"""


def wanted(p: Path) -> bool:
    return not (set(p.parts) & SKIP_PARTS) and p.suffix.lower() not in SKIP_SUFFIX


def main() -> int:
    missing = [n for n in NEED if not (ROOT / n).is_file()]
    if missing:
        print("[ERROR] These files are missing in the project folder:", ", ".join(missing))
        print("Run the kit installer (make_friend_kit.py) from the project folder first.")
        return 1
    desktop = Path.home() / "Desktop"
    out = (desktop if desktop.is_dir() else Path.cwd()) / "EYES-OF-THE-DEVIL-share.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            f = ROOT / name
            if f.is_file():
                z.write(f, f"{TOP}/{name}")
                n += 1
        for d in DIRS:
            base = ROOT / d
            if not base.is_dir():
                continue
            for f in sorted(base.rglob("*")):
                if f.is_file() and wanted(f.relative_to(ROOT)):
                    rel = f.relative_to(ROOT).as_posix()
                    if rel == "training/dataset.yaml":
                        z.writestr(f"{TOP}/{rel}", YAML_TEMPLATE)
                    else:
                        z.write(f, f"{TOP}/{rel}")
                    n += 1
        if (ROOT / "models" / "README.md").is_file():
            z.write(ROOT / "models" / "README.md", f"{TOP}/models/README.md")
            n += 1
        best = ROOT / "models" / "best.pt"
        if best.is_file():
            z.write(best, f"{TOP}/models/best.pt")
            n += 1
            print(f"[OK] Included models/best.pt ({best.stat().st_size / 1e6:.1f} MB)")
        else:
            print("[WARNING] models/best.pt was NOT found, so it is NOT in the zip. Your friend will need it.")
        for d in EMPTY_DIRS:
            z.writestr(f"{TOP}/{d}/.gitkeep", "")
    print(f"[DONE] {n} files -> {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    print("Send this zip to your friend together with nothing else. They follow HOW_TO_RUN.txt inside it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
