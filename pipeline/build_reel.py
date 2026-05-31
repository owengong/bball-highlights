#!/usr/bin/env python3
"""
Build the highlight reel from detected makes.

Pipeline:
  1. For each input video under input/<name>/<video>.{mov,mp4}, run scan_video
     + find_makes (scan_makes.py) to get a timestamped list of made shots.
  2. Budget clips across videos proportional to video duration so both halves
     appear. Each clip: PRE seconds before the peak + POST seconds after.
  3. Export each clip via ffmpeg (1080p, consistent params), then concat.

No detector. No classifier window. Just: wherever the ball was measured
passing through the net, that's a make → clip it.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scan_makes import (scan_video, find_makes, find_input_videos, load_calibs,
                        _video_frame_h,
                        MAKE_LOWER_THRESHOLD, MAKE_FULL_THRESHOLD)


PRE = 5.0            # seconds of context before the made shot
POST = 1.5           # seconds after (ball through + reaction)
CLIP_LEN = PRE + POST
TARGET_SEC = 330     # 5.5 min target reel length


def fmt(s):
    m, sec = divmod(int(s), 60)
    return f"{m}:{sec:02d}"


def collect_makes(force=False, detector="yolo"):
    """Returns list of {video_idx, video_path, t, peak_lower, peak_full, ...}.

    detector:
      'yolo'  -> YOLO ball-detection + rim-plane crossing (recommended).
      'color' -> legacy HSV-orange + motion pixel-count heuristic.
    """
    if detector == "yolo":
        from detect_makes_yolo import collect_makes_yolo
        return collect_makes_yolo(force=force)

    videos = find_input_videos()
    calibs = load_calibs(videos)
    out = []
    for vi, (vp, calib) in enumerate(zip(videos, calibs)):
        print(f"\n=== {Path(vp).name} ===")
        scan = scan_video(vp, calib, force=force)
        makes = find_makes(scan, calib=calib, frame_h=_video_frame_h(vp))
        print(f"  {len(makes)} makes")
        for m in makes:
            m["video_idx"] = vi
            m["video_path"] = vp
            out.append(m)
    return out


def budget_select(makes, target_sec=TARGET_SEC, durations=None):
    """
    Split target duration across videos proportionally to their length.
    Inside each video we take makes in chronological order (every detected
    make is a real make — no scoring/filtering needed beyond the threshold).
    """
    by_video = {}
    for m in makes:
        by_video.setdefault(m["video_idx"], []).append(m)

    if durations is None:
        budget_per = {vi: target_sec / max(1, len(by_video)) for vi in by_video}
    else:
        total = sum(durations.values())
        budget_per = {vi: target_sec * (durations[vi] / total) for vi in by_video}

    kept = []
    for vi, ms in by_video.items():
        ms = sorted(ms, key=lambda m: m["t"])
        used = 0.0
        budget = budget_per[vi]
        for m in ms:
            if used + CLIP_LEN > budget:
                break
            kept.append(m)
            used += CLIP_LEN
    kept.sort(key=lambda m: (m["video_idx"], m["t"]))
    return kept


def merge_clips(kept):
    """Fuse overlapping [t-PRE, t+POST] windows within each video into one
    continuous slice. Without this, two makes within PRE+POST seconds of
    each other replay the shared footage — e.g. clips [x,y] and [a,b] with
    x < a < y < b play [x,y] then jump back to a, which is a backwards cut.
    Merging produces a single forward slice [x, b]."""
    by_video = {}
    for m in kept:
        by_video.setdefault(m["video_idx"], []).append(m)

    intervals = []
    for vi in sorted(by_video):
        ms = sorted(by_video[vi], key=lambda m: m["t"])
        cur = None
        for m in ms:
            start = max(0.0, m["t"] - PRE)
            end = m["t"] + POST
            if cur is not None and start <= cur["end"]:
                cur["end"] = max(cur["end"], end)
                cur["makes"].append(m)
            else:
                if cur is not None:
                    intervals.append(cur)
                cur = {
                    "video_idx": vi,
                    "video_path": m["video_path"],
                    "start": start,
                    "end": end,
                    "makes": [m],
                }
        if cur is not None:
            intervals.append(cur)
    return intervals


def _video_specs(path):
    """Returns (width, height, fps) of the source."""
    c = cv2.VideoCapture(path)
    w = int(c.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = c.get(cv2.CAP_PROP_FPS) or 30.0
    c.release()
    return w, h, fps


def _pick_target_specs(paths, max_height=1080):
    """Pick a unified (width, height, fps) target for all clips in the reel
    that never upscales any source. The reel inherits the smallest input
    dimensions (capped at 1080p), so a 360p source stays 360p instead of
    being interpolated up to 1080p (which looks much worse than the
    original since the upscale just blurs every pixel).
    """
    specs = [_video_specs(p) for p in paths]
    min_h = min(h for _, h, _ in specs)
    target_h = min(min_h, max_height)
    target_h -= target_h % 2  # libx264 requires even dimensions
    # Use the smallest source's aspect ratio so we don't introduce letterbox
    # bars when all sources share the same aspect.
    src_w, src_h, _ = min(specs, key=lambda s: s[1])
    target_w = int(round(target_h * src_w / src_h))
    target_w -= target_w % 2
    target_fps = min(fps for _, _, fps in specs)
    return target_w, target_h, target_fps


def export_reel(kept, out_path):
    intervals = merge_clips(kept)
    n_merged = len(kept) - len(intervals)
    if n_merged:
        print(f"\n=== merged {n_merged} overlapping clip(s) "
              f"-> {len(intervals)} forward-only slices ===")

    src_paths = sorted({iv["video_path"] for iv in intervals})
    tw, th, tfps = _pick_target_specs(src_paths)
    print(f"\n=== reel target: {tw}x{th} @ {tfps:.1f}fps "
          f"(downscale-only, never upscales source) ===")

    tmpdir = tempfile.mkdtemp(prefix="reel_")
    clip_paths = []
    print(f"\n=== exporting {len(intervals)} slices to {tmpdir} ===")
    for i, iv in enumerate(intervals):
        vp = iv["video_path"]
        clip_start = iv["start"]
        clip_end = iv["end"]
        dur = clip_end - clip_start
        clip = os.path.join(tmpdir, f"clip_{i:03d}.mp4")
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{clip_start:.2f}",
            "-i", vp,
            "-t", f"{dur:.2f}",
            "-vf",
            f"scale={tw}:{th}:force_original_aspect_ratio=decrease,"
            f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2,fps={tfps:.3f},setsar=1",
            # CRF 18 is visually lossless; preset medium gives ~30% smaller
            # files than 'fast' at the same quality for a 2-min reel that
            # encodes in seconds anyway.
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-g", "60", "-keyint_min", "60",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-loglevel", "error",
            clip,
        ]
        peaks = ", ".join(fmt(m["t"]) for m in iv["makes"])
        print(f"  [{i+1:2d}/{len(intervals)}] v{iv['video_idx']} "
              f"{fmt(clip_start)}–{fmt(clip_end)} ({dur:.1f}s)  peaks: {peaks}")
        subprocess.run(cmd, check=True)
        clip_paths.append(clip)

    listfile = os.path.join(tmpdir, "list.txt")
    with open(listfile, "w") as f:
        for p in clip_paths:
            f.write(f"file '{p}'\n")
    # Concat with stream copy — every clip already shares the same codec,
    # size, fps, and pix_fmt from the encoder pass above, so no re-encode is
    # needed (and re-encoding would lose another generation of quality).
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", listfile,
        "-c", "copy",
        "-movflags", "+faststart",
        "-loglevel", "error",
        out_path,
    ]
    subprocess.run(cmd, check=True)
    total = sum(iv["end"] - iv["start"] for iv in intervals)
    print(f"\n=== reel -> {out_path} ===")
    print(f"reel length: {fmt(total)} ({len(intervals)} slices, {len(kept)} makes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="force rescan (ignore cache)")
    _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out", default=os.path.join(_proj_root, "output", "reel.mp4"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    makes = collect_makes(force=args.force)
    if not makes:
        print("No makes detected.")
        return

    # Use scan durations (approx) for proportional budgeting.
    videos = find_input_videos()
    durations = {}
    for vi, vp in enumerate(videos):
        c = cv2.VideoCapture(vp)
        fps = c.get(cv2.CAP_PROP_FPS) or 30.0
        frames = int(c.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        durations[vi] = frames / fps
        c.release()

    kept = budget_select(makes, durations=durations)
    print(f"\n=== selected {len(kept)} / {len(makes)} makes "
          f"(budget {TARGET_SEC}s @ {CLIP_LEN}s/clip) ===")
    for m in kept:
        print(f"  v{m['video_idx']} t={fmt(m['t'])} "
              f"lower={m['peak_lower']:>4d} full={m['peak_full']:>4d}")

    export_reel(kept, args.out)


if __name__ == "__main__":
    main()
