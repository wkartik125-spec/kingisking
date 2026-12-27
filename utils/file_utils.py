"""Local file helpers: validation, safe names, uploads, cleanup."""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path
from typing import Iterable, Optional, Tuple

from config.settings import SUPPORTED_VIDEO_EXTENSIONS


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_filename(name: str) -> str:
    """Strip folders and unsafe characters from a user-provided file name.

    The suffix is sanitised separately. Cleaning the whole name at once destroys the
    extension when the stem has no ASCII alphanumerics at all - a Hindi or CJK filename
    such as 'video.mp4' in Devanagari collapsed to 'mp4', and the upload was then
    rejected as an unsupported video type.
    """
    p = Path(name)
    suffix = re.sub(r"[^A-Za-z0-9.]+", "", p.suffix)
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", p.stem).strip("._")
    return (base or "file") + suffix


def unique_path(directory: Path | str, filename: str) -> Path:
    """Return a path inside `directory` that does not exist yet."""
    directory = ensure_dir(directory)
    stem, suffix = Path(filename).stem, Path(filename).suffix
    candidate = directory / filename
    n = 1
    while candidate.exists():
        candidate = directory / f"{stem}_{n}{suffix}"
        n += 1
    return candidate


def validate_video_file(path: Path | str) -> Tuple[bool, str]:
    """Cheap checks before OpenCV opens the file (extension, exists, not empty)."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return False, f"File not found: {p}"
    if p.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        return False, (f"Unsupported video type '{p.suffix}'. "
                       f"Supported: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}")
    if p.stat().st_size == 0:
        return False, "The file is empty (0 bytes)."
    return True, "OK"


def validate_local_file(path: Path | str, allowed_suffixes: Optional[Iterable[str]] = None) -> Tuple[bool, str]:
    p = Path(path)
    if not p.exists():
        return False, f"File not found: {p}"
    if not p.is_file():
        return False, f"Not a file: {p}"
    if allowed_suffixes and p.suffix.lower() not in {s.lower() for s in allowed_suffixes}:
        return False, f"Unexpected file type '{p.suffix}'. Expected one of: {', '.join(allowed_suffixes)}"
    return True, "OK"


def save_uploaded_bytes(data: bytes, directory: Path | str, filename: str) -> Path:
    """Write uploaded bytes to a local folder under a safe, unique name."""
    target = unique_path(directory, safe_filename(filename))
    target.write_bytes(data)
    return target


def delete_directory_contents(directory: Path | str, keep: Iterable[str] = (".gitkeep",)) -> int:
    """Delete everything inside a folder (not the folder itself). Returns items removed."""
    d = Path(directory)
    if not d.exists():
        return 0
    removed = 0
    for child in d.iterdir():
        if child.name in keep:
            continue
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)
        removed += 1
    return removed


def cleanup_old_files(directory: Path | str, max_age_days: float) -> int:
    """Delete files older than max_age_days (used for temporary files)."""
    d = Path(directory)
    if not d.exists() or max_age_days <= 0:
        return 0
    cutoff = time.time() - max_age_days * 86400
    removed = 0
    for child in d.rglob("*"):
        if child.is_file() and child.name != ".gitkeep" and child.stat().st_mtime < cutoff:
            child.unlink(missing_ok=True)
            removed += 1
    return removed


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{int(num_bytes)} B"
        num_bytes /= 1024
    return f"{num_bytes:.1f} GB"
