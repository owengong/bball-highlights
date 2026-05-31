#!/usr/bin/env python3
"""
Interactive per-video rim/net calibration.

Scans input/*/ for videos. For each video:
  1. Extracts a median reference frame (moving players/balls averaged out).
  2. Opens three OpenCV ROI-select windows:
       - RIM: draw a box around the orange rim ring.
       - NET (full): draw a box around the hanging net mesh as a whole.
       - NET BOTTOM: draw a tight box around just the narrow bottom of the net.
  3. Derives calibration geometry relative to the rim center, writes
     `calib.json` next to the video.
  4. Saves `calib_preview.jpg` — an overlay of the derived regions — so you
     can eyeball the result.

Re-run this if you add a new video to input/ or want to re-calibrate an existing
one. Existing calib.json files are preserved unless you answer "y" to redo.

Usage:
  python calibrate.py                          # calibrate all uncalibrated videos
  python calibrate.py --redo                   # re-calibrate everything
  python calibrate.py path/to/video.mov        # calibrate a single video
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))


def median_frame(video_path, n_samples=60):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = total_frames / fps if fps > 0 else 0
    frames = []
    for i in range(n_samples):
        t = 10 + i * max(0.0, dur - 20) / n_samples
        cap.set(cv2.CAP_PROP_POS_MSEC, int(t * 1000))
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"could not read any frames from {video_path}")
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def select_box(image, prompt, downscale=2):
    """Open an OpenCV selectROI window. Returns (x, y, w, h) in full-res coords."""
    h, w = image.shape[:2]
    if max(h, w) > 1200:
        ds = max(2, int(np.ceil(max(h, w) / 1200)))
    else:
        ds = 1
    disp = cv2.resize(image, (w // ds, h // ds))
    cv2.namedWindow(prompt, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(prompt, disp.shape[1], disp.shape[0])
    box = cv2.selectROI(prompt, disp, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(prompt)
    x, y, bw, bh = [int(v * ds) for v in box]
    if bw == 0 or bh == 0:
        raise RuntimeError(f"empty box selected for '{prompt}' — aborting")
    return x, y, bw, bh


def calibrate(video_path):
    stem = Path(video_path).stem
    vdir = os.path.dirname(video_path)
    print(f"\n=== Calibrating {stem} ===")
    print("  extracting median frame (60 samples, background isolated)...")
    frame = median_frame(video_path)
    frame_path = os.path.join(vdir, "frame.jpg")
    cv2.imwrite(frame_path, frame)
    print(f"  saved {frame_path}")

    print("\n  STEP 1/3 — Draw a box around the ORANGE RIM RING.")
    print("  Click-drag to define the box, press ENTER to confirm (c to cancel).")
    rx0, ry0, rw, rh = select_box(frame, "1/3 — RIM ring (ENTER to confirm)")

    print("\n  STEP 2/3 — Draw a box around the FULL NET MESH (widest at top, narrowing down).")
    nx0, ny0, nw, nh = select_box(frame, "2/3 — NET mesh (ENTER to confirm)")

    print("\n  STEP 3/3 — Draw a tight box around just the NARROW BOTTOM of the net.")
    bx0, by0, bw, bh = select_box(frame, "3/3 — NET BOTTOM (ENTER to confirm)")

    rx = rx0 + rw // 2
    ry = ry0 + rh // 2
    rim_half_w = rw // 2
    rim_half_h = rh // 2

    net_top_off = ny0 - ry
    net_bot_off = (ny0 + nh) - ry
    net_top_half_w = nw // 2
    net_bot_half_w = bw // 2

    net_h = net_bot_off - net_top_off
    calib = {
        "rim_center": [rx, ry],
        "rim_half_w": rim_half_w,
        "rim_half_h": rim_half_h,
        "net_top_off": net_top_off,
        "net_bot_off": net_bot_off,
        "net_top_half_w": net_top_half_w,
        "net_bot_half_w": net_bot_half_w,
        "approach_top_off": -max(net_h, 60),
        "approach_bot_off": net_top_off,
        "approach_half_w": max(rim_half_w * 2, 80),
        "below_top_off": net_bot_off,
        "below_bot_off": net_bot_off + net_h,
        "below_half_w": max(net_bot_half_w + 20, 30),
    }

    calib_path = os.path.join(vdir, "calib.json")
    with open(calib_path, "w") as f:
        json.dump(calib, f, indent=2)
    print(f"\n  wrote {calib_path}")

    # Overlay preview so user can eyeball the derived regions.
    from classify_events import draw_regions
    overlay = draw_regions(frame, calib)
    preview_path = os.path.join(vdir, "calib_preview.jpg")
    cv2.imwrite(preview_path, overlay)
    print(f"  preview -> {preview_path}")
    print(f"\n  OPEN {preview_path} AND VERIFY the colored regions cover the rim and net correctly.")
    print("  If something is off, re-run this script with --redo.")


def find_videos():
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "input")
    videos = []
    if not os.path.isdir(root):
        print(f"no input/ dir at {root}")
        return videos
    for d in sorted(os.listdir(root)):
        dp = os.path.join(root, d)
        if not os.path.isdir(dp):
            continue
        for f in sorted(os.listdir(dp)):
            if f.lower().endswith((".mov", ".mp4")):
                videos.append(os.path.join(dp, f))
    return videos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", help="single video path to calibrate")
    ap.add_argument("--redo", action="store_true", help="re-calibrate even if calib.json exists")
    args = ap.parse_args()

    if args.video:
        videos = [args.video]
    else:
        videos = find_videos()

    if not videos:
        print("No videos found. Put videos under input/<name>/<video>.mov.")
        return

    print(f"Found {len(videos)} video(s):")
    for v in videos:
        cal = os.path.join(os.path.dirname(v), "calib.json")
        tag = "already calibrated" if os.path.exists(cal) else "needs calibration"
        print(f"  - {v}  [{tag}]")

    for vp in videos:
        calib_path = os.path.join(os.path.dirname(vp), "calib.json")
        if os.path.exists(calib_path) and not args.redo:
            print(f"\nskipping {Path(vp).name} — calib.json exists. Use --redo to overwrite.")
            continue
        calibrate(vp)

    print("\nAll done. Review *_calib_preview.jpg in each input subdir.")


if __name__ == "__main__":
    main()
