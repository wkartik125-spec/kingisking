"""Tracking support.

PRIMARY tracker: ByteTrack, run by Ultralytics through `model.track(...)` with the
local file config/bytetrack.yaml (see core/detector.py).

FALLBACK tracker: `IoUTracker`, a very small greedy IoU tracker used only when the
user selects "iou_fallback" in Settings (or in unit tests). It is NOT ByteTrack and
should not be reported as such.

Honesty rule: when a track disappears for longer than `max_age` frames its ID is
retired. If the same object comes back it receives a NEW ID; the system never
claims identity continuity across a lost track.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from utils.metrics import iou


@dataclass
class _Track:
    track_id: int
    class_id: int
    box: Tuple[float, float, float, float]
    missed: int = 0
    hits: int = 1


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 15):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._tracks: Dict[int, _Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        """Forget all tracks (called when a NEW session starts)."""
        self._tracks.clear()
        self._next_id = 1

    @property
    def active_track_ids(self) -> List[int]:
        return sorted(self._tracks)

    def update(self, boxes: List[Tuple[float, float, float, float]], class_ids: List[int]) -> List[Optional[int]]:
        """Assign a track ID to each detection of the current frame."""
        assigned: List[Optional[int]] = [None] * len(boxes)
        # candidate pairs sorted by IoU (greedy matching)
        pairs = []
        for di, (box, cid) in enumerate(zip(boxes, class_ids)):
            for tid, tr in self._tracks.items():
                if tr.class_id != cid:
                    continue
                v = iou(box, tr.box)
                if v >= self.iou_threshold:
                    pairs.append((v, di, tid))
        pairs.sort(reverse=True)
        used_det, used_trk = set(), set()
        for _, di, tid in pairs:
            if di in used_det or tid in used_trk:
                continue
            used_det.add(di)
            used_trk.add(tid)
            tr = self._tracks[tid]
            tr.box, tr.missed, tr.hits = tuple(boxes[di]), 0, tr.hits + 1
            assigned[di] = tid
        # unmatched tracks age; very old ones are removed (temporary loss tolerated)
        for tid in list(self._tracks):
            if tid not in used_trk:
                self._tracks[tid].missed += 1
                if self._tracks[tid].missed > self.max_age:
                    del self._tracks[tid]
        # unmatched detections start new tracks
        for di, box in enumerate(boxes):
            if di not in used_det:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _Track(tid, class_ids[di], tuple(box))
                assigned[di] = tid
        return assigned
