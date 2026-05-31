#!/usr/bin/env python3
"""
End-to-end reel builder.

Given two game videos (first half, second half), this script:
  1. Stages them under input/firsthalf/ and input/secondhalf/
  2. Runs interactive calibration (3 box draws per video)
  3. Scans each video for makes and builds the reel
  4. Writes the reel to output/<YYYY-MM-DD>/reel.mp4

Usage:
    python make_reel.py                                        # auto-detect
    python make_reel.py <first_half_video> <second_half_video> # explicit
    python make_reel.py                                        # prompts if nothing found

Auto-detect (no args): looks for videos named first_half.{mov,mp4,MOV,MP4}
(or second_half.*) in, in priority order:
  1. input/firsthalf/  (and input/secondhalf/)
  2. input/
  3. project root (this bball-highlights/ folder)

If a single video file exists under input/firsthalf/ (any name), that is
used as the first half; same for secondhalf.
"""
import argparse
import os
import shutil
import sys
from datetime import date
from pathlib import Path

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "pipeline"))
sys.path.insert(0, os.path.join(_ROOT, "ui"))

import cv2

from calibrate import calibrate
from scan_makes import find_input_videos
from build_reel import (
    collect_makes, budget_select, export_reel,
    TARGET_SEC, CLIP_LEN, fmt,
)


ROOT = _ROOT  # project root = the directory containing this file (was hardcoded)
INPUT_DIR = os.path.join(ROOT, "input")
OUTPUT_ROOT = os.path.join(ROOT, "output")

VIDEO_EXTS = (".mov", ".mp4")

SLOTS = [
    ("firsthalf",  "first_half"),
    ("secondhalf", "second_half"),
]

STAGES = ["STAGE", "CALIBRATE", "SCAN", "SELECT", "EXPORT"]


def banner(idx, label, detail=""):
    total = len(STAGES)
    bar_w = 20
    filled = int(bar_w * idx / total)
    bar = "#" * filled + "-" * (bar_w - filled)
    tail = f" — {detail}" if detail else ""
    print(f"\n[{bar}] step {idx}/{total}  {label}{tail}")


def _clean_path(s):
    s = s.strip()
    # Handle shell drag-and-drop style quotes / escapes.
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1]
    s = s.replace("\\ ", " ")
    return os.path.expanduser(s)


def _is_video(name):
    return name.lower().endswith(VIDEO_EXTS)


def auto_find(slot_name, expected_basename):
    """Search known locations for the slot's video.

    Returns the first match among:
      1. input/<slot_name>/<expected_basename>.{mov,mp4}  (any case)
      2. input/<slot_name>/*.{mov,mp4}                    (whatever is in the slot)
      3. input/<expected_basename>.{mov,mp4}
      4. ROOT/<expected_basename>.{mov,mp4}
    """
    slot_dir = os.path.join(INPUT_DIR, slot_name)

    # 1. expected name inside the slot
    if os.path.isdir(slot_dir):
        for f in sorted(os.listdir(slot_dir)):
            name_lc = f.lower()
            if not _is_video(name_lc):
                continue
            stem = os.path.splitext(name_lc)[0]
            if stem == expected_basename:
                return os.path.join(slot_dir, f)
        # 2. any video in the slot
        for f in sorted(os.listdir(slot_dir)):
            if _is_video(f):
                return os.path.join(slot_dir, f)

    # 3/4. expected name in input/ then project root
    for base in (INPUT_DIR, ROOT):
        if not os.path.isdir(base):
            continue
        for f in sorted(os.listdir(base)):
            if not _is_video(f):
                continue
            stem = os.path.splitext(f.lower())[0]
            if stem == expected_basename:
                return os.path.join(base, f)

    return None


def stage_video(src_path, slot_name):
    """Make sure input/<slot_name>/ contains exactly src_path.

    If src is already inside the slot dir, leave it in place. Otherwise
    wipe the slot and symlink src into it. Returns the staged path.
    """
    src = _clean_path(src_path)
    if not os.path.isfile(src):
        raise SystemExit(f"video not found: {src}")

    slot_dir = os.path.join(INPUT_DIR, slot_name)
    src_abs = os.path.abspath(src)
    slot_abs = os.path.abspath(slot_dir)

    # Already in the slot? Use in-place, no destructive action.
    if src_abs.startswith(slot_abs + os.sep):
        print(f"  in-place  {src_abs}")
        return src_abs

    if os.path.isdir(slot_dir):
        shutil.rmtree(slot_dir)
    os.makedirs(slot_dir, exist_ok=True)
    dst = os.path.join(slot_dir, os.path.basename(src_abs))
    os.symlink(src_abs, dst)
    print(f"  staged    {src_abs}\n         -> {dst}")
    return dst


def tidy_input():
    """Remove any input/ subdirs that aren't one of the known slots so the
    scanner doesn't pick up stale/unrelated videos."""
    os.makedirs(INPUT_DIR, exist_ok=True)
    known = {slot for slot, _ in SLOTS}
    for name in os.listdir(INPUT_DIR):
        if name in known:
            continue
        p = os.path.join(INPUT_DIR, name)
        if os.path.isdir(p):
            shutil.rmtree(p)
        else:
            os.remove(p)


def resolve_source(cli_val, slot_name, expected_basename, label, required=True):
    """Return the source video path for a slot, using (in order):
    explicit CLI arg, auto-detection, interactive prompt.

    If required=False and nothing is found, returns None (skip the slot)
    instead of prompting — used for optional halves (e.g. only first half
    filmed today).
    """
    if cli_val:
        return cli_val
    found = auto_find(slot_name, expected_basename)
    if found:
        print(f"  auto-detected {label}: {found}")
        return found
    if not required:
        print(f"  skipping {label}: no video found (leave blank to skip)")
        return None
    resp = input(f"{label} video path (blank to skip): ").strip()
    return resp or None


def calibrate_if_needed(video_path, label, force=False):
    """Call calibrate() only if there's no calib.json next to the video.
    Pass force=True to re-calibrate regardless."""
    calib_path = os.path.join(os.path.dirname(video_path), "calib.json")
    if os.path.exists(calib_path) and not force:
        print(f"  {label}: reusing existing calibration ({calib_path})")
        return
    calibrate(video_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first", nargs="?", help="first half video path (optional)")
    ap.add_argument("second", nargs="?", help="second half video path (optional)")
    ap.add_argument("--recalibrate", action="store_true",
                    help="force re-drawing calibration boxes even if calib.json exists")
    ap.add_argument("--force", action="store_true",
                    help="ignore scan cache and rescan from scratch")
    ap.add_argument("--detector", choices=["yolo", "color"], default="yolo",
                    help="make detector: 'yolo' (ball + rim-plane crossing, default) "
                         "or 'color' (legacy HSV/motion heuristic)")
    args = ap.parse_args()

    banner(1, "STAGE", "finding + placing inputs into input/firsthalf and input/secondhalf")
    tidy_input()

    first_src = resolve_source(args.first, "firsthalf", "first_half", "First half")
    second_src = resolve_source(args.second, "secondhalf", "second_half", "Second half",
                                required=False)

    if not first_src:
        raise SystemExit("first half is required — nothing to build from.")

    v1 = stage_video(first_src, "firsthalf")
    v2 = stage_video(second_src, "secondhalf") if second_src else None

    # Wipe the unused slot so the scanner doesn't pick up yesterday's video.
    if v2 is None:
        slot_dir = os.path.join(INPUT_DIR, "secondhalf")
        if os.path.isdir(slot_dir):
            shutil.rmtree(slot_dir)

    staged = [(v1, "video 1")] + ([(v2, "video 2")] if v2 else [])
    banner(2, "CALIBRATE", f"draw 3 boxes per video (skipped if calib.json exists) — {len(staged)} video(s)")
    for i, (vp, _) in enumerate(staged, 1):
        calibrate_if_needed(vp, f"video {i}/{len(staged)}", force=args.recalibrate)

    banner(3, "SCAN", f"detecting made baskets via '{args.detector}' detector (the slow part)")
    makes = collect_makes(force=args.force, detector=args.detector)
    if not makes:
        print("No makes detected.")
        return

    banner(4, "SELECT", "budgeting clips across both halves")
    videos = find_input_videos()
    durations = {}
    for vi, vp in enumerate(videos):
        c = cv2.VideoCapture(vp)
        fps = c.get(cv2.CAP_PROP_FPS) or 30.0
        frames = int(c.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        durations[vi] = frames / fps
        c.release()

    kept = budget_select(makes, durations=durations)
    print(f"  selected {len(kept)} / {len(makes)} makes "
          f"(budget {TARGET_SEC}s @ {CLIP_LEN}s/clip)")
    for m in kept:
        print(f"    v{m['video_idx']} t={fmt(m['t'])} "
              f"lower={m['peak_lower']:>4d} full={m['peak_full']:>4d}")

    banner(5, "EXPORT", f"rendering {len(kept)} clips via ffmpeg")
    out_dir = os.path.join(OUTPUT_ROOT, date.today().isoformat())
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "reel.mp4")
    export_reel(kept, out_path)

    print(f"\n[####################] DONE  -> {out_path}")


if __name__ == "__main__":
    main()
