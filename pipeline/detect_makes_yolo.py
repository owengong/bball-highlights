#!/usr/bin/env python3
"""
YOLO-based make detector (single near hoop).

This replaces the color/motion pixel-count heuristic (scan_makes.py) with an
actual object detector + a geometric rim-plane crossing test:

  1. Detect the basketball (COCO 'sports ball', class 32) in each sampled
     frame, inside a fixed ROI around the calibrated rim.
  2. Per frame, keep the ball detection nearest the rim centre -> a sparse
     ball trajectory (x, y, conf) over time.
  3. A MAKE is when the ball descends THROUGH the rim line, within the rim's
     horizontal extent, and continues down into the net/below region without
     immediately bouncing back up.

Why this is better than counting orange pixels:
  - It tracks the actual ball, so jerseys / skin / wood floor don't register.
  - It brackets the moment the ball is hidden by the net (detected ABOVE the
    rim, then BELOW it) instead of relying on seeing orange pixels THROUGH the
    net -- the exact signal the net occludes.
  - The make test is one physically meaningful condition (crossed the rim
    plane, descending, within the rim) instead of ~10 hand-tuned filters.

Assumes a STATIC camera for the video (per-game calibration). Reuses the
per-video calib.json (only rim_center / rim_half_w / rim_half_h are needed).
Caches per-frame detections so re-runs are instant.

Standalone:
    python detect_makes_yolo.py            # scan all input videos, print makes
    python detect_makes_yolo.py --force    # ignore detection cache
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scan_makes import CACHE_DIR, PROJECT_ROOT, find_input_videos, load_calibs

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
YOLO_VERSION = "y1"          # bump to invalidate detection caches
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "yolo11m.pt")
SPORTS_BALL_CLS = 32         # COCO class id for 'sports ball'

SAMPLE_FPS = 15.0            # frames/sec sampled from the video
CONF = 0.15                  # YOLO confidence floor (low; trajectory filters the rest)
IMGSZ = 640                  # YOLO inference size; upscales the small ROI crop -> bigger ball
BATCH = 16                   # frames per inference call

# ROI around the rim (pixels, relative to rim centre). The ball approaches
# from above; we need headroom above the rim and room below for the net/drop.
ROI_UP = 200
ROI_DOWN = 160
ROI_LEFT = 220               # more room on the approach side
ROI_RIGHT = 220

SKIP_HEAD_SEC = 10.0
SKIP_TAIL_SEC = 5.0

# ----------------------------------------------------------------------------
# Make-detection thresholds (operate on real ball geometry, few magic numbers)
# ----------------------------------------------------------------------------
X_GATE_MARGIN = 0.45         # horizontal gate = rim_half_w * (1 + this) each side
UP_MARGIN_FRAC = 1.0         # "above" = ball_y < rim_y - rim_half_h*this
DOWN_MARGIN_FRAC = 1.5       # "below" = ball_y > rim_y + rim_half_h*this (clearly through)
MAX_CROSS_GAP_SEC = 0.6      # above->below must happen within this many seconds
MIN_DESCENT_PX_S = 60.0      # ball must be moving DOWN at least this fast (px/s) across the cross
BOUNCE_UP_WINDOW_SEC = 0.5   # after crossing, ball must NOT pop back above the rim
NET_DEPTH_FRAC = 4.0         # net/below zone extends rim_half_h*this below the rim
MIN_SPACING_SEC = 3.0        # dedup: makes closer than this are the same shot


def load_model():
    """Load the YOLO model. Uses the local weight if present, else lets
    ultralytics download 'yolo11m.pt' on first use (so a fresh clone works)."""
    from ultralytics import YOLO
    return YOLO(MODEL_PATH if os.path.exists(MODEL_PATH) else "yolo11m.pt")


def _device():
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _roi(calib, W, H):
    cx, cy = calib["rim_center"]
    x0 = max(0, int(cx - ROI_LEFT)); x1 = min(W, int(cx + ROI_RIGHT))
    y0 = max(0, int(cy - ROI_UP));   y1 = min(H, int(cy + ROI_DOWN))
    return x0, y0, x1, y1


def scan_ball(video_path, calib, model=None, force=False, sample_fps=SAMPLE_FPS,
              t_lo=None, t_hi=None):
    """
    Detect the basketball near the rim each sampled frame.

    t_lo/t_hi (seconds) optionally restrict the scan to a window (skips the
    cache — used for quick tests and partial scans).

    Returns dict {
      'times': (N,), 'bx','by','bconf': (N,) ball pos near rim (NaN if none),
      'rim': (cx,cy), 'rim_hw','rim_hh', 'roi': (x0,y0,x1,y1), 'W','H','fps'
    }
    """
    windowed = t_lo is not None or t_hi is not None
    os.makedirs(CACHE_DIR, exist_ok=True)
    stem = Path(video_path).stem
    cache = os.path.join(CACHE_DIR, f"{stem}_yolo_{YOLO_VERSION}.npz")
    if os.path.exists(cache) and not force and not windowed:
        cache_mt = os.path.getmtime(cache)
        calib_path = os.path.join(os.path.dirname(video_path), "calib.json")
        calib_mt = os.path.getmtime(calib_path) if os.path.exists(calib_path) else 0.0
        if cache_mt >= os.path.getmtime(video_path) and cache_mt >= calib_mt:
            d = np.load(cache, allow_pickle=True)
            print(f"  [yolo cache hit] {cache}")
            return {k: d[k] for k in d.files}
        print(f"  [yolo cache stale, rescanning] {cache}")

    if model is None:
        model = load_model()
    device = _device()

    cap = cv2.VideoCapture(video_path)
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(round(native_fps / sample_fps)))
    n_samples = total // stride

    cx, cy = calib["rim_center"]
    rim_hw = float(calib.get("rim_half_w", 30)); rim_hh = float(calib.get("rim_half_h", 12))
    x0, y0, x1, y1 = _roi(calib, W, H)
    print(f"  scanning {stem}: {total} frames @ {native_fps:.1f}fps, stride={stride} "
          f"-> ~{n_samples} samples | device={device} | ROI=({x0},{y0})-({x1},{y1})", flush=True)

    times, bx, by, bconf = [], [], [], []

    def flush_batch(crops, ts):
        if not crops:
            return
        results = model.predict(crops, device=device, verbose=False, conf=CONF,
                                 classes=[SPORTS_BALL_CLS], imgsz=IMGSZ)
        for r, t in zip(results, ts):
            best = None  # (dist_to_rim, fx, fy, conf)
            for b in r.boxes:
                conf = float(b.conf[0])
                bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                fx = x0 + (bx1 + bx2) / 2.0          # full-frame coords
                fy = y0 + (by1 + by2) / 2.0
                dist = (fx - cx) ** 2 + (fy - cy) ** 2
                if best is None or dist < best[0]:
                    best = (dist, fx, fy, conf)
            times.append(t)
            if best is None:
                bx.append(np.nan); by.append(np.nan); bconf.append(0.0)
            else:
                bx.append(best[1]); by.append(best[2]); bconf.append(best[3])

    t_start = time.time()
    frame_idx = 0
    if t_lo is not None:
        frame_idx = int(t_lo * native_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    crops, ts = [], []
    while True:
        for _ in range(stride - 1):
            if not cap.grab():
                break
            frame_idx += 1
        ok, fr = cap.read()
        if not ok:
            break
        frame_idx += 1
        t = frame_idx / native_fps
        if t_hi is not None and t > t_hi:
            break
        crops.append(fr[y0:y1, x0:x1].copy())
        ts.append(t)
        if len(crops) >= BATCH:
            flush_batch(crops, ts)
            crops, ts = [], []
            done = len(times)
            frac = min(1.0, done / max(1, n_samples))
            el = time.time() - t_start
            eta = (el / frac - el) if frac > 0 else 0.0
            bar = "#" * int(28 * frac) + "-" * (28 - int(28 * frac))
            sys.stdout.write(f"\r    [{bar}] {frac*100:5.1f}%  {done}/{n_samples}  "
                             f"t={t:6.1f}s  eta={eta:5.0f}s  "); sys.stdout.flush()
    flush_batch(crops, ts)
    sys.stdout.write("\n"); cap.release()

    result = {
        "times": np.array(times, dtype=np.float64),
        "bx": np.array(bx, dtype=np.float64),
        "by": np.array(by, dtype=np.float64),
        "bconf": np.array(bconf, dtype=np.float64),
        "rim": np.array([cx, cy], dtype=np.float64),
        "rim_hw": np.array(rim_hw), "rim_hh": np.array(rim_hh),
        "roi": np.array([x0, y0, x1, y1], dtype=np.int32),
        "W": np.array(W), "H": np.array(H), "fps": np.array(native_fps),
    }
    det = int(np.isfinite(result["by"]).sum())
    if not windowed:
        np.savez(cache, **result)
        print(f"  [yolo done] {det}/{len(times)} sampled frames had a ball near the rim -> {cache}")
    else:
        print(f"  [yolo window {t_lo}-{t_hi}s] {det}/{len(times)} frames had a ball near the rim")
    return result


def find_makes_yolo(scan, min_spacing_sec=MIN_SPACING_SEC,
                    skip_head_sec=SKIP_HEAD_SEC, skip_tail_sec=SKIP_TAIL_SEC):
    """Geometric rim-plane crossing detector. Returns make dicts sorted by time."""
    t = scan["times"]; bx = scan["bx"]; by = scan["by"]; bc = scan["bconf"]
    cx, cy = [float(v) for v in scan["rim"]]
    hw = float(scan["rim_hw"]); hh = float(scan["rim_hh"])
    n = len(t)
    if n == 0:
        return []
    video_end = float(t[-1])

    x_lo = cx - hw * (1 + X_GATE_MARGIN)
    x_hi = cx + hw * (1 + X_GATE_MARGIN)
    y_above = cy - hh * UP_MARGIN_FRAC
    y_below = cy + hh * DOWN_MARGIN_FRAC
    y_net_bot = cy + hh * NET_DEPTH_FRAC

    def in_gate(i):
        return np.isfinite(bx[i]) and x_lo <= bx[i] <= x_hi

    # indices of valid detections that are ABOVE the rim and in the x-gate
    raw = []
    for i in range(n):
        if not np.isfinite(by[i]):
            continue
        if not (x_lo <= bx[i] <= x_hi):
            continue
        raw.append(i)

    makes = []
    for a in raw:
        if by[a] >= y_above:           # require ball clearly above the rim
            continue
        ta = float(t[a])
        if ta < skip_head_sec or ta > video_end - skip_tail_sec:
            continue
        # find the next in-gate detection that is clearly BELOW the rim,
        # within MAX_CROSS_GAP_SEC, descending fast enough.
        cross = None
        for b in raw:
            if b <= a:
                continue
            tb = float(t[b])
            if tb - ta > MAX_CROSS_GAP_SEC:
                break
            if by[b] <= y_below:
                continue
            descent = (by[b] - by[a]) / max(1e-3, (tb - ta))
            if descent < MIN_DESCENT_PX_S:
                continue
            cross = b
            break
        if cross is None:
            continue
        tb = float(t[cross])
        # reject bounce-out: ball must NOT reappear above the rim (in gate)
        # shortly after the crossing.
        bounced = False
        for j in raw:
            if t[j] <= tb:
                continue
            if t[j] - tb > BOUNCE_UP_WINDOW_SEC:
                break
            if by[j] < y_above:
                bounced = True
                break
        if bounced:
            continue
        # NOTE: we deliberately do NOT require a detection inside a narrow
        # net band — a fast ball is often missed in the exact rim row (jumps
        # from above the rim to well below it in one sample). The crossing
        # (clearly above -> clearly below, in the x-gate, descending) plus the
        # no-bounce-back-up check above is the make evidence. A miss off the
        # front/back rim either bounces back above the rim (rejected above) or
        # leaves the x-gate.

        t_make = (ta + tb) / 2.0
        score = float(min(1.0, (bc[a] + bc[cross]) / 2.0 + 0.1))
        makes.append({
            "t": t_make,
            "score": score,
            "t_above": ta, "t_below": tb,
            "y_above_px": float(by[a]), "y_below_px": float(by[cross]),
            "conf_above": float(bc[a]), "conf_below": float(bc[cross]),
            # legacy fields so build_reel's prints keep working
            "peak_lower": int(round(score * 100)),
            "peak_full": int(round(score * 100)),
            "peak_below": int(round(bc[cross] * 100)),
        })

    # dedup within min_spacing — keep the highest-scoring crossing per cluster
    makes.sort(key=lambda m: m["t"])
    deduped = []
    for m in makes:
        if deduped and m["t"] - deduped[-1]["t"] < min_spacing_sec:
            if m["score"] > deduped[-1]["score"]:
                deduped[-1] = m
        else:
            deduped.append(m)
    return deduped


def collect_makes_yolo(force=False):
    """Mirror of build_reel.collect_makes but using the YOLO detector."""
    videos = find_input_videos()
    calibs = load_calibs(videos)
    model = load_model()
    out = []
    for vi, (vp, calib) in enumerate(zip(videos, calibs)):
        print(f"\n=== {Path(vp).name} ===")
        scan = scan_ball(vp, calib, model=model, force=force)
        makes = find_makes_yolo(scan)
        print(f"  {len(makes)} makes")
        for m in makes:
            m["video_idx"] = vi
            m["video_path"] = vp
            out.append(m)
    return out


def _fmt(s):
    m, sec = divmod(int(s), 60)
    return f"{m}:{sec:02d}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="ignore detection cache")
    args = ap.parse_args()
    makes = collect_makes_yolo(force=args.force)
    print("\n=== Makes ===")
    for m in makes:
        print(f"  v{m['video_idx']} {_fmt(m['t'])}  score={m['score']:.2f}  "
              f"(above y={m['y_above_px']:.0f}@{m['conf_above']:.2f} -> "
              f"below y={m['y_below_px']:.0f}@{m['conf_below']:.2f})")
