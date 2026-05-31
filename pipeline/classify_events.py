#!/usr/bin/env python3
"""
Visually classify each candidate event by checking orange (ball) pixels in
calibrated regions around the rim:

  - "upper_net": the TOP half of the hanging net — ball entering.
  - "lower_net": the TIGHT BOTTOM half of the net — a ball that actually
    went THROUGH the hoop passes through this narrow region. A miss that
    bounces off the side of the rim/net does NOT pass through the bottom
    of the net cone.
  - "below_net":  the region just under the net — ball dropping out.
  - "rim":        around the rim itself — ball at rim level.
  - "approach":   above the rim — ball approaching from above.

All geometry is derived from a per-video calibration JSON containing:
  rim_center, rim_half_w, rim_half_h,
  net_top_off, net_bot_off, net_top_half_w, net_bot_half_w,
  approach_top_off, approach_bot_off, approach_half_w,
  below_top_off, below_bot_off, below_half_w
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


BALL_HSV_LO = np.array([0, 55, 45])
BALL_HSV_HI = np.array([22, 255, 255])

# Below region is widened beyond the user-drawn calibration: real makes can
# drop slightly off-center because the rim deflects the ball sideways. The
# narrow user-drawn region (~ball-width) misses these. 1.4× left/right adds
# ~40% margin without growing vertically (ball falls down, not sideways).
# Filters that depend on below (bel_post drop, bel_pre sustained-blob,
# bel_dominant) all scale their thresholds to below_area so FP rates stay
# consistent as the region grows.
BELOW_WIDEN_FACTOR = 1.4


def load_calib(video_path):
    """Load calib.json from the same directory as the video."""
    calib_path = os.path.join(os.path.dirname(video_path), "calib.json")
    with open(calib_path, "r") as f:
        return json.load(f)


def build_region_masks(calib, frame_w, frame_h):
    """
    Build boolean masks (H x W) for each region of interest based on the
    calibration. Net is a trapezoid narrowing from top to bottom; we split
    it vertically into upper and lower halves.

    Returns a dict of named (y0, y1, mask) tuples where mask is a cropped
    boolean 2D array of size (y1-y0, frame_w) — for efficient summing.
    Actually: simpler — return full-frame masks.
    """
    rx, ry = calib["rim_center"]
    rhw = calib["rim_half_w"]
    rhh = calib["rim_half_h"]
    nto = calib["net_top_off"]
    nbo = calib["net_bot_off"]
    ntw = calib["net_top_half_w"]
    nbw = calib["net_bot_half_w"]
    ato = calib["approach_top_off"]
    abo = calib["approach_bot_off"]
    aw = calib["approach_half_w"]
    bto = calib["below_top_off"]
    bbo = calib["below_bot_off"]
    bhw = int(round(calib["below_half_w"] * BELOW_WIDEN_FACTOR))

    masks = {}

    # Rim: rectangle around rim.
    m = np.zeros((frame_h, frame_w), dtype=bool)
    m[max(0, ry - rhh):ry + rhh, max(0, rx - rhw):rx + rhw] = True
    masks["rim"] = m

    # Net trapezoid (full): narrows from top to bottom.
    net_full = np.zeros((frame_h, frame_w), dtype=bool)
    for y in range(ry + nto, ry + nbo):
        if y < 0 or y >= frame_h:
            continue
        # Linear interpolation of half-width between top and bottom.
        f = (y - (ry + nto)) / max(1, (nbo - nto))
        hw = int(round(ntw * (1 - f) + nbw * f))
        x0 = max(0, rx - hw)
        x1 = min(frame_w, rx + hw)
        net_full[y, x0:x1] = True
    masks["net_full"] = net_full

    # Upper net: top half of trapezoid.
    net_upper = np.zeros_like(net_full)
    mid = (ry + nto + ry + nbo) // 2
    net_upper[ry + nto:mid, :] = net_full[ry + nto:mid, :]
    masks["net_upper"] = net_upper

    # Lower net: bottom half of trapezoid — the "actually went through" region.
    net_lower = np.zeros_like(net_full)
    net_lower[mid:ry + nbo, :] = net_full[mid:ry + nbo, :]
    masks["net_lower"] = net_lower

    # Approach: box above rim.
    m = np.zeros((frame_h, frame_w), dtype=bool)
    y0 = max(0, ry + ato); y1 = max(0, ry + abo)
    x0 = max(0, rx - aw); x1 = min(frame_w, rx + aw)
    m[y0:y1, x0:x1] = True
    masks["approach"] = m

    # Below: region under the net.
    m = np.zeros((frame_h, frame_w), dtype=bool)
    y0 = max(0, ry + bto); y1 = min(frame_h, ry + bbo)
    x0 = max(0, rx - bhw); x1 = min(frame_w, rx + bhw)
    m[y0:y1, x0:x1] = True
    masks["below"] = m

    return masks


def classify_event(cap, calib, event_time, fps=20.0, window_pre=1.5, window_post=2.5,
                   frame_w=None, frame_h=None):
    """
    Analyze frames around event_time. `calib` is the per-video calibration dict.

    Returns dict with:
        max_net_full       : peak moving-orange in entire net trapezoid
        max_net_upper      : peak in upper half of net
        max_net_lower      : peak in lower half of net (the "inside" region)
        max_rim            : peak at rim
        max_approach       : peak above rim
        max_below          : peak below net
        net_peak_time      : time of peak net-full activity (for clip recenter)
        n_frames           : frames analyzed
    """
    if frame_w is None:
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    if frame_h is None:
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    rx, ry = calib["rim_center"]
    # Crop bounds — include approach above and below region.
    ato = calib["approach_top_off"]
    bbo = calib["below_bot_off"]
    aw = calib["approach_half_w"]
    crop_x0 = max(0, rx - aw - 20)
    crop_x1 = min(frame_w, rx + aw + 20)
    crop_y0 = max(0, ry + ato - 20)
    crop_y1 = min(frame_h, ry + bbo + 20)

    # Build region masks in full-frame coords, then crop.
    full_masks = build_region_masks(calib, frame_w, frame_h)
    masks = {k: v[crop_y0:crop_y1, crop_x0:crop_x1] for k, v in full_masks.items()}

    # Sample frames — seek once, read sequentially.
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(native_fps / fps)))
    t0 = max(0.0, event_time - window_pre)
    cap.set(cv2.CAP_PROP_POS_MSEC, int(t0 * 1000))
    n_samples = int((window_pre + window_post) * fps)
    frames = []
    frame_times = []
    for i in range(n_samples):
        for _ in range(stride - 1):
            cap.grab()
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr[crop_y0:crop_y1, crop_x0:crop_x1])
        frame_times.append(t0 + (i * stride) / native_fps)
    times = np.array(frame_times)

    if len(frames) < 10:
        return dict(max_net_full=0, max_net_upper=0, max_net_lower=0,
                    max_rim=0, max_approach=0, max_below=0,
                    net_peak_time=float(event_time), n_frames=len(frames))

    bg_window = int(fps * 1.0)
    history = []
    hists = {k: [] for k in ["rim", "approach", "below",
                              "net_full", "net_upper", "net_lower"]}

    for fr in frames:
        history.append(fr)
        if len(history) > bg_window:
            history.pop(0)
        if len(history) < 5:
            for k in hists:
                hists[k].append(0)
            continue

        bg = np.median(np.stack(history, axis=0), axis=0).astype(np.uint8)
        diff = cv2.absdiff(fr, bg)
        motion = np.max(diff, axis=2) > 25

        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(hsv, BALL_HSV_LO, BALL_HSV_HI) > 0

        mo = motion & orange

        for k, mask in masks.items():
            hists[k].append(int((mo & mask).sum()))

    hists = {k: np.array(v) for k, v in hists.items()}

    # Re-centered event time based on peak of full-net activity.
    net_peak_idx = int(hists["net_full"].argmax())
    net_peak_time = float(times[net_peak_idx]) if net_peak_idx < len(times) else float(event_time)

    return dict(
        max_net_full=int(hists["net_full"].max()),
        max_net_upper=int(hists["net_upper"].max()),
        max_net_lower=int(hists["net_lower"].max()),
        max_rim=int(hists["rim"].max()),
        max_approach=int(hists["approach"].max()),
        max_below=int(hists["below"].max()),
        net_peak_time=net_peak_time,
        n_frames=len(frames),
    )


def draw_regions(img, calib, alpha=0.4):
    """Overlay region masks on an image for visualization."""
    out = img.copy()
    H, W = out.shape[:2]
    masks = build_region_masks(calib, W, H)
    colors = {
        "rim":       (0, 128, 255),   # orange
        "net_upper": (0, 255, 255),   # yellow
        "net_lower": (0, 255, 0),     # green
        "below":     (255, 255, 0),   # cyan
        "approach":  (200, 100, 200), # purple
    }
    for k, col in colors.items():
        m = masks[k]
        overlay = out.copy()
        overlay[m] = col
        out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    rx, ry = calib["rim_center"]
    cv2.circle(out, (rx, ry), 5, (0, 0, 255), 2)
    return out
