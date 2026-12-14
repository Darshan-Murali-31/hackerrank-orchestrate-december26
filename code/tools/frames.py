from __future__ import annotations

import re
from pathlib import Path

import cv2

_TS_RANGE_RE = re.compile(r"(\d{1,2}):(\d{2})\s*[–-]\s*(\d{1,2}):(\d{2})")


def extract_frames_for_timestamps(
    media_rel_path: str,
    timestamp_str: str,
    out_prefix: str,
    dataset_dir: str | Path = "dataset",
    out_dir: str | Path = "code/evaluation/frames",
) -> list[str]:
    """Extract start, midpoint, and end JPEG frames for a cited MM:SS-MM:SS range."""
    full_path = Path(dataset_dir) / media_rel_path
    if not full_path.exists() or full_path.suffix.lower() not in (".mp4", ".mov", ".avi", ".mkv"):
        return []
    m = _TS_RANGE_RE.search(timestamp_str)
    if not m:
        return []
    start_ms = (int(m.group(1)) * 60 + int(m.group(2))) * 1000
    end_ms = (int(m.group(3)) * 60 + int(m.group(4))) * 1000
    mid_ms = (start_ms + end_ms) // 2

    cap = cv2.VideoCapture(str(full_path))
    if not cap.isOpened():
        return []

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for label, ms in [("start", start_ms), ("mid", mid_ms), ("end", end_ms)]:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ms))
        ok, frame = cap.read()
        if ok and frame is not None:
            fname = out_path / f"{out_prefix}_{label}_{ms}ms.jpg"
            cv2.imwrite(str(fname), frame)
            saved.append(str(fname).replace("\\", "/"))
    cap.release()
    return saved
