#!/usr/bin/env python3
"""
Dead-simple rim calibration for the YOLO detector — ONE box per video.

The YOLO make-detector only needs to know where the near hoop's rim is. Run
this once per game/video, drag a box tightly around the orange rim ring, press
ENTER. It writes calib.json next to the video and a calib_preview.jpg so you
can eyeball it.

Usage:
    python ui/calibrate_rim.py input/firsthalf/first_half.mp4
    python ui/calibrate_rim.py input/secondhalf/second_half.mp4

Tip: a clean "median" frame (players blurred out, static rim sharp) is shown,
sampled from the middle of the video so a wonky start (e.g. a zoomed-in first
few minutes) doesn't matter.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


def clean_frame(video, n=40):
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = total / fps if fps else 0
    frames = []
    # sample across the middle 40%-90% of the video (avoids a bad start)
    for i in range(n):
        t = dur * 0.40 + i * (dur * 0.50) / max(1, n)
        cap.set(cv2.CAP_PROP_POS_MSEC, int(t * 1000))
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    if not frames:
        raise SystemExit(f"could not read frames from {video}")
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def select_rim(image):
    h, w = image.shape[:2]
    ds = max(1, int(np.ceil(max(h, w) / 1400)))   # shrink for display only
    disp = cv2.resize(image, (w // ds, h // ds)) if ds > 1 else image
    cv2.namedWindow("Drag a box around the RIM, then ENTER", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Drag a box around the RIM, then ENTER", disp.shape[1], disp.shape[0])
    box = cv2.selectROI("Drag a box around the RIM, then ENTER", disp,
                        showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    x, y, bw, bh = [int(v * ds) for v in box]
    if bw == 0 or bh == 0:
        raise SystemExit("empty box — nothing selected, aborting.")
    return x, y, bw, bh


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python ui/calibrate_rim.py <video.mp4>")
    video = sys.argv[1]
    if not os.path.isfile(video):
        sys.exit(f"not found: {video}")

    print(f"Extracting a clean reference frame from {Path(video).name} ...")
    frame = clean_frame(video)
    print("\n  Drag a box tightly around the ORANGE RIM RING (the hoop the game")
    print("  is played on — the one nearest the camera). Press ENTER to confirm.\n")
    rx, ry, rw, rh = select_rim(frame)

    cx, cy = rx + rw // 2, ry + rh // 2
    hw, hh = max(8, rw // 2), max(4, rh // 2)
    calib = {
        "rim_center": [cx, cy],
        "rim_half_w": hw,
        "rim_half_h": hh,
        # derived zones (used by the legacy color detector; harmless for YOLO)
        "net_top_off": hh,
        "net_bot_off": hh + 4 * hh,
        "net_top_half_w": hw,
        "net_bot_half_w": max(6, hw // 2),
        "approach_top_off": -5 * hh,
        "approach_bot_off": hh,
        "approach_half_w": 2 * hw,
        "below_top_off": hh + 4 * hh,
        "below_bot_off": hh + 9 * hh,
        "below_half_w": hw,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(video)), "calib.json")
    with open(out, "w") as f:
        json.dump(calib, f, indent=2)
    print(f"\n  wrote {out}")
    print(f"  rim_center=({cx},{cy})  rim_half_w={hw}  rim_half_h={hh}")

    prev = frame.copy()
    cv2.rectangle(prev, (cx - hw, cy - hh), (cx + hw, cy + hh), (0, 0, 255), 2)
    cv2.circle(prev, (cx, cy), 3, (255, 0, 255), -1)
    pp = os.path.join(os.path.dirname(os.path.abspath(video)), "calib_preview.jpg")
    cv2.imwrite(pp, prev)
    print(f"  preview -> {pp}  (open it and check the red box hugs the rim)")


if __name__ == "__main__":
    main()
