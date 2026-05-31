#!/usr/bin/env python3
"""
Single-pass make detector.

For each video:
  - Stream frames at ~15fps.
  - At each sampled frame: motion-orange mask (HSV filter & rolling-median
    background subtraction), tally pixels inside each calibrated region.
  - Cache the per-frame signal arrays so re-runs are instant.
  - Find makes: peaks in the net_lower signal above MAKE_LOWER_THRESHOLD,
    deduplicated by MIN_SPACING_SEC.

A "make" is a moment where the ball's orange pixels are detected moving
through the NARROW BOTTOM of the net cone — i.e., the ball passed through
the rim rather than glancing off the side.

Usage:
    from scan_makes import scan_video, find_makes
    sig = scan_video(video_path, calib)
    makes = find_makes(sig, threshold=MAKE_LOWER_THRESHOLD)
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from classify_events import BALL_HSV_LO, BALL_HSV_HI, build_region_masks


# Project root = the directory that contains pipeline/, ui/, input/, output/.
# Derived from this file's location so the pipeline runs wherever it lives
# (previously hardcoded to ~/Desktop/basketball-highlights, which broke when
# the project was moved/copied to a new machine).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(PROJECT_ROOT, ".cache")
SCAN_VERSION = "v5"  # bump when scan logic changes — invalidates cache

# --- LEGACY absolute thresholds (backward compat for caches without area) ---
# A ball passing through the net produces ~1000–4000 moving-orange pixels
# inside the lower-net trapezoid. Side-of-rim bounces stay < 200.
# Values are measured at DOWNSCALE=2 (so 1/4 of the full-res pixel count
# measured previously — old threshold 1000 → new ~250).
MAKE_LOWER_THRESHOLD = 250
# Sanity check — the full trapezoid should also show activity.
MAKE_FULL_THRESHOLD = 80

# --- CALIBRATION-AWARE thresholds (used when the cache records region area) ---
# Pixel counts scale with the camera-to-rim distance and video resolution, so
# absolute thresholds don't generalize across games. New scans record the
# downscaled mask area of each region; we convert those into thresholds by
# requiring the signal to be >= N% of the region's area.
# Tuned to catch far-distance rim makes where the ball registers as only a
# handful of pixels after HSV+motion masking. Confirmed v1 makes at 22:06
# showed net_lower=11 / area=485 = 2.3%, so fraction must be <= 0.023.
MAKE_LOWER_FRACTION = 0.02
# Far-distance makes register as a tiny full (~14 pixels) because the ball is
# mostly contained within the lower-net trapezoid with minimal upper bleed.
# Observed v1 make 22:06 had full=14 against second-half full_area=1056, so
# fraction must be <= 0.0133.
MAKE_FULL_FRACTION = 0.012
# Floors stay at 1px: at 360p the net_lower region is only ~13 downscaled
# pixels, so a real make can register as just 2 pixels (observed v1 4:28
# real make: peak_lower=2). The noise floor on these signals is essentially
# zero (p95=0, only ~0.1% of samples nonzero), so the trajectory filters
# (upstream propagation, below-post drop, persistence) do the rejection
# work — the entry threshold just needs to admit a candidate at all.
MAKE_LOWER_FLOOR = 1
MAKE_FULL_FLOOR = 1
# Dedup: two peaks closer than this are the same shot. A real basketball
# possession rarely produces two makes within 2s, and the dedup now runs
# BEFORE filters so we don't want the window wide enough to swallow a real
# make that happens to be followed by an unrelated FP (observed v0 make
# 14:57 was 2.5s before an orange-blob FP at 15:00 — keeping spacing at
# 2.0s lets them be evaluated independently so only the FP dies).
MIN_SPACING_SEC = 2.0
# Scan frame rate (subsample the video).
SCAN_FPS = 15.0
# Spatial downscale factor applied to the cropped ROI before HSV/motion —
# huge speedup, minimal signal loss (basketball is ~40px on full-res).
DOWNSCALE = 2
# A ball passes through the lower-net region for ~0.15-0.40s. Anything
# much longer is camera pan / exposure drift / standing orange object
# (empirically 0.67-0.80s for observed false positives). No lower bound:
# a fast make can register in a single scan frame (0.07s at 15fps).
MAX_PEAK_PERSISTENCE_SEC = 0.55
# Persistence is measured as the contiguous run of samples where the
# signal is at least PERSISTENCE_FRAC of the peak value.
PERSISTENCE_FRAC = 0.5
# A real make must deposit the ball BELOW the net after passing through.
# This cleanly kills single-frame noise peaks where nothing was ever there.
# Checked over a short window AFTER the lower-net peak.
# Legacy absolute floor (used when cache lacks region areas).
MIN_BELOW_POST = 50
# Area-scaled floor used when the cache records region areas. Far-distance
# rims can deposit only a few pixels below the net: observed v1 make at 22:36
# had bel_post=12 (~0.7% of below_area). Keep the fraction very low with a
# modest floor to stay above pixel-level noise.
MIN_BELOW_POST_FRACTION = 0.005
MIN_BELOW_POST_FLOOR = 1
BELOW_POST_WINDOW_SEC = 1.5

# A real make must ALSO show ball propagation through rim/approach/upper
# BEFORE the net_lower peak. Isolated lower-net spikes with no upstream
# activity are false positives (orange-colored motion, glare, players
# walking through, etc). We require one of rim/approach/upper to have
# shown moving-orange activity within the 1.5s window leading into the peak.
# Legacy absolute floor (used when cache lacks region areas). Validated at 40
# on the old 4K smoke set (observed mins: pre_rim=14, pre_app=154, pre_upr=60).
MIN_UPSTREAM_ACTIVITY = 40
# Area-scaled floor used when the cache records region areas. Far-distance
# rims produce single-digit upstream counts for real makes (observed:
# second-half 1:13 make had max upstream=8 across rim/upper). Scale as 1% of
# the largest upstream region area, floor at 5 to stay above pixel-level
# noise (p99 of each signal on second-half scan was 0-1).
# Scaled fraction is low because far-distance makes can produce only a
# handful of orange pixels in rim/upper even at peak (observed v1 22:06
# make: max rim/upper across the peak window = 3 pixels on an area of
# 571). Scale tightly and trust the bel_post + persistence filters to
# catch noise spikes that lack a real ball transit.
MIN_UPSTREAM_FRACTION = 0.005
MIN_UPSTREAM_FLOOR = 3
UPSTREAM_WINDOW_SEC = 1.5
# Include the peak frame and a small post-peak window in the upstream
# check. For very-fast far-rim shots the ball can appear in upper/rim
# only during the peak and immediately after — never in the pre-peak
# frames. Keeping this small keeps the gate still meaningful as a
# "propagation" check.
UPSTREAM_POST_SEC = 0.3
# If the calibrated approach box is mostly off-frame (rim near top edge of
# the video), its signal is unreliable and should be dropped from the
# upstream gate. Otherwise real makes on that rim get killed because the
# ball enters from above the frame and never lights up the approach region.
APPROACH_ON_SCREEN_MIN = 0.6

# Camera-pan / large-motion filter. If >= SAT_MIN_REGIONS regions
# simultaneously show activity at >= SAT_PCT of their downscaled mask area
# (within a small window around the peak), the signal is almost certainly
# a whole-view motion event (camera whip-pan, exposure shift, someone
# walking between camera and rim), not a ball passing through the net.
# A real make excites lower-net, maybe upper/below sequentially — it
# should NOT light up rim + approach + upper + lower + below all at once.
SAT_PCT = 0.50
SAT_MIN_REGIONS = 4
SAT_WINDOW_SAMPLES = 2

# Rim-dominance filter. A ball that HITS the rim or approach region hard
# but doesn't actually pass through the net produces rim/approach signals
# much larger than the net_lower signal. Real makes always have lower
# comparable to or larger than rim/approach at peak (ball is transiting
# net, not stuck on rim).
LOWER_VS_RIM_MIN_RATIO = 0.60

# Isolation filter: a lwr peak that is dramatically higher than its nearest
# neighbors (within ±3 samples) is a single-frame spike — almost always
# sensor/compression noise or a momentary glare. Real makes transit the
# lower-net over 2-4 sampled frames so the second-highest nearby value is
# usually at least 10% of the peak. Reject if the peak is >= 12x the
# second-highest neighbor. Observed FP at v0 19:45 had peak=61 with all
# neighbors =0 (isolation=61), while real makes stayed <= 8.3 (v1 7:06).
ISOLATION_MAX_RATIO = 12.0

# Sustained-below-blob filter: if something orange was present in the
# "below" region for hundreds of milliseconds BEFORE the lwr peak, the
# signal is a standing object (player, jersey, court marking in motion)
# rather than a ball arriving through the net. Observed v0 FPs 9:11 (bel
# pre-mean=122), 9:47 (339), 12:58 (414) all had sustained pre-peak below
# signal with weak upstream. Real makes stay <= ~40 unless a large shot
# also lit up upstream regions (e.g. v0 15:21 had bel_pre_mean=133 but
# upr_pre=418 and rim_pre=443 — exempt via strong upstream).
# Fractions are pixel counts as % of below_area, derived from the original
# 720p tuning: BEL_PRE_MEAN_MAX=80 / below_area=720 ≈ 0.11; ABSOLUTE_MAX=250
# / 720 ≈ 0.35. These fractions reproduce the same kill behavior at any
# resolution because below_area scales with the calibration.
BEL_PRE_MEAN_FRAC = 0.11
BEL_PRE_MEAN_ABSOLUTE_FRAC = 0.35
BEL_PRE_WINDOW_SEC = 1.5
# Strong upstream exempts the bel_pre filter: the ball DID propagate
# through rim/approach/upper before the peak, so high pre-peak below is
# plausibly the prior shot's dropped ball still in frame. Fraction is of
# the largest upstream region area (approach typically) — a real make's
# upstream signal needs to reach ~30% of that area to count as "strong".
UPSTREAM_EXEMPT_FRAC = 0.30

# Below-dominant filter: bel >= lwr*ratio at peak with NO coincident upstream
# activity means the "ball" was visible primarily in the below region at
# peak time — a camera pan, exposure artifact, or orange object in "below".
# Real makes either show clear upstream activity at peak or have lwr >=
# bel at peak (ball transiting net). Observed FPs:
#   v0 2:00  (bel=149, lwr=65,  ratio 2.29, max_up_at_peak=7)
#   v0 9:16  (bel=221, lwr=64,  ratio 3.45, max_up_at_peak=29)
#   v0 12:58 (bel=608, lwr=186, ratio 3.27, max_up_at_peak=0)
#   v0 25:05 (bel=501, lwr=324, ratio 1.55, max_up_at_peak=3)
# Real make with highest bel/lwr ratio: v0 15:14 (bel=642, lwr=358,
# ratio 1.79) but max_up_at_peak=409 (massive) — safely above threshold.
# Fraction is of max(rim_area, net_upper_area): 40/215 (720p upr_area) ≈ 0.19.
BEL_DOMINANT_RATIO = 1.5
BEL_DOMINANT_MAX_UPSTREAM_FRAC = 0.19
# Approach-to-net continuity filter. A real shot's ball trajectory shows
# continuous orange signal as it descends: approach -> rim -> upper -> lower.
# An FP where a prior-possession ball was hovering above the rim and then a
# DIFFERENT orange object (player jersey, rebounder's hand) later registered
# in the net leaves a telltale gap: strong approach pixels at t-0.5s, total
# silence for a frame, then the net signal appears out of nowhere — a physical
# impossibility for a single continuous trajectory.
# Observed FP v0 17:43 had app=130 at -0.53s, then the frame at -0.40s was
# ALL ZEROS (no rim, no approach, no net, no below), then upr=21/lwr=12
# appeared at -0.33s. Every real make with a strong approach (>= 50) in
# either game (new 720p + old 4K, 26 cases) had zero such gap frames.
# Fraction is of approach_area: 50/2400 ≈ 0.02.
APPROACH_GAP_PRE_START_SEC = 0.7
APPROACH_GAP_PRE_END_SEC = 0.2
APPROACH_GAP_MIN_APP_FRAC = 0.02

# --- Legacy absolute fallbacks (used only when cache lacks area metadata) ---
BEL_PRE_MEAN_MAX = 80
BEL_PRE_MEAN_ABSOLUTE_MAX = 250
UPSTREAM_EXEMPT_MIN = 200
BEL_DOMINANT_MAX_UPSTREAM = 40
APPROACH_GAP_MIN_APP = 50
# Skip the first and last N seconds of each video: camera startup
# (exposure adjusting, everything reads as "motion") and post-game
# celebration / shutdown noise. Both are not real game play.
SKIP_HEAD_SEC = 10.0
SKIP_TAIL_SEC = 10.0


def scan_video(video_path, calib, force=False):
    """
    Stream the video; compute per-frame moving-orange counts in each region.

    Returns dict {
        'times': np.array (N,),
        'rim', 'net_full', 'net_upper', 'net_lower', 'approach', 'below':
            np.array (N,) — pixel counts per sampled frame,
    }
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    stem = Path(video_path).stem
    cache = os.path.join(CACHE_DIR, f"{stem}_scan_{SCAN_VERSION}.npz")
    if os.path.exists(cache) and not force:
        cache_mt = os.path.getmtime(cache)
        video_mt = os.path.getmtime(video_path)
        calib_path = os.path.join(os.path.dirname(video_path), "calib.json")
        calib_mt = os.path.getmtime(calib_path) if os.path.exists(calib_path) else 0.0
        if cache_mt >= video_mt and cache_mt >= calib_mt:
            d = np.load(cache)
            print(f"  [scan cache hit] {cache}")
            return {k: d[k] for k in d.files}
        reason = "video newer" if video_mt > cache_mt else "calib newer"
        print(f"  [scan cache stale — {reason} than cache, rescanning] {cache}")

    cap = cv2.VideoCapture(video_path)
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(round(native_fps / SCAN_FPS)))
    n_samples = total_frames // stride

    rx, ry = calib["rim_center"]
    ato = calib["approach_top_off"]
    bbo = calib["below_bot_off"]
    aw = calib["approach_half_w"]
    crop_x0 = max(0, rx - aw - 20)
    crop_x1 = min(W, rx + aw + 20)
    crop_y0 = max(0, ry + ato - 20)
    crop_y1 = min(H, ry + bbo + 20)

    full_masks = build_region_masks(calib, W, H)
    region_names = ["rim", "net_full", "net_upper", "net_lower", "approach", "below"]
    # Crop to ROI, then downscale for speed. Masks get the same treatment.
    masks = {}
    for k in region_names:
        m = full_masks[k][crop_y0:crop_y1, crop_x0:crop_x1].astype(np.uint8)
        if DOWNSCALE > 1:
            m = cv2.resize(m, (m.shape[1] // DOWNSCALE, m.shape[0] // DOWNSCALE),
                           interpolation=cv2.INTER_NEAREST)
        masks[k] = m.astype(bool)

    # Rolling MEAN background — cheap O(HW) add/subtract per frame vs median's sort.
    bg_window = int(SCAN_FPS * 1.0)  # 1s
    history = []          # list of uint8 downscaled frames
    running_sum = None    # int32 sum of current history

    times = []
    sig = {k: [] for k in region_names}

    print(f"  scanning {stem}: {total_frames} frames @ {native_fps:.1f}fps, "
          f"stride={stride} -> ~{n_samples} samples, downscale={DOWNSCALE}",
          flush=True)

    t_start = time.time()
    frame_idx = 0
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

        crop = fr[crop_y0:crop_y1, crop_x0:crop_x1]
        if DOWNSCALE > 1:
            crop = cv2.resize(crop, (crop.shape[1] // DOWNSCALE, crop.shape[0] // DOWNSCALE),
                              interpolation=cv2.INTER_AREA)

        if running_sum is None:
            running_sum = crop.astype(np.int32)
            history.append(crop)
        else:
            running_sum += crop
            history.append(crop)
            if len(history) > bg_window:
                running_sum -= history.pop(0)

        if len(history) < 5:
            for k in region_names:
                sig[k].append(0)
            times.append(t)
            continue

        bg = (running_sum // len(history)).astype(np.uint8)
        diff = cv2.absdiff(crop, bg)
        motion = diff.max(axis=2) > 25

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(hsv, BALL_HSV_LO, BALL_HSV_HI) > 0

        mo = motion & orange

        for k in region_names:
            sig[k].append(int((mo & masks[k]).sum()))
        times.append(t)

        if len(times) % 100 == 0:
            done = len(times)
            frac = min(1.0, done / max(1, n_samples))
            bar_w = 32
            filled = int(bar_w * frac)
            bar = "#" * filled + "-" * (bar_w - filled)
            elapsed = time.time() - t_start
            eta = (elapsed / frac - elapsed) if frac > 0 else 0.0
            sys.stdout.write(
                f"\r    [{bar}] {frac*100:5.1f}%  {done}/{n_samples}  "
                f"t={t:6.1f}s  eta={eta:5.0f}s  "
            )
            sys.stdout.flush()

    sys.stdout.write("\n")
    sys.stdout.flush()
    cap.release()

    result = {"times": np.array(times, dtype=np.float64)}
    for k in region_names:
        result[k] = np.array(sig[k], dtype=np.int32)

    # Record the downscaled mask area of each region so find_makes can scale
    # thresholds to the calibration. Old caches lack these keys and fall back
    # to the legacy absolute thresholds.
    for k in region_names:
        result[f"{k}_area"] = np.array(int(masks[k].sum()), dtype=np.int32)

    np.savez(cache, **result)
    print(f"  [scan done] saved {cache}")
    return result


def _peak_persistence_sec(signal, peak_idx, frac=PERSISTENCE_FRAC, fps=SCAN_FPS):
    """Return how long (in seconds) the signal stays at or above frac*peak
    around peak_idx — the width of the spike at half-peak. Narrow for real
    makes (transient ball-through-net); wide for camera pans or exposure
    drift; near-zero for single-frame noise."""
    peak_val = signal[peak_idx]
    threshold = peak_val * frac
    n = len(signal)
    L = peak_idx
    while L > 0 and signal[L - 1] >= threshold:
        L -= 1
    R = peak_idx
    while R < n - 1 and signal[R + 1] >= threshold:
        R += 1
    return (R - L + 1) / fps


def _approach_on_screen_frac(calib, frame_h):
    """Fraction of the calibrated approach box that is within the video frame.
    Returns 1.0 if we can't determine it."""
    if calib is None or frame_h is None:
        return 1.0
    ry = calib["rim_center"][1]
    top = ry + calib["approach_top_off"]
    bot = ry + calib["approach_bot_off"]
    total = max(1, bot - top)
    on = max(0, min(frame_h, bot) - max(0, top))
    return on / total


def find_makes(scan_result,
               calib=None,
               frame_h=None,
               threshold=MAKE_LOWER_THRESHOLD,
               full_threshold=MAKE_FULL_THRESHOLD,
               min_spacing_sec=MIN_SPACING_SEC,
               max_persistence_sec=MAX_PEAK_PERSISTENCE_SEC,
               min_below_post=MIN_BELOW_POST,
               skip_head_sec=SKIP_HEAD_SEC,
               skip_tail_sec=SKIP_TAIL_SEC,
               min_upstream_activity=MIN_UPSTREAM_ACTIVITY,
               upstream_window_sec=UPSTREAM_WINDOW_SEC):
    """
    Identify make moments from per-frame signals.

    A make candidate is a contiguous above-threshold run in net_lower. To
    be accepted it must also:
      - fall outside the head/tail trim windows (camera startup / shutdown)
      - have a transient peak shape (persistence <= max_persistence_sec)
      - show ball-drop activity in the `below` region within 1.5s post-peak

    Returns list of dicts sorted by time with per-peak diagnostic fields.
    """
    times = scan_result["times"]
    lower = scan_result["net_lower"]
    full = scan_result["net_full"]
    below = scan_result["below"]

    # Calibration-aware thresholds when the scan recorded mask areas.
    # Old caches (pre-area) fall through to the legacy absolute thresholds.
    if "net_lower_area" in scan_result and "net_full_area" in scan_result:
        nl_area = int(np.asarray(scan_result["net_lower_area"]).flatten()[0])
        nf_area = int(np.asarray(scan_result["net_full_area"]).flatten()[0])
        threshold = max(MAKE_LOWER_FLOOR, int(round(MAKE_LOWER_FRACTION * nl_area)))
        full_threshold = max(MAKE_FULL_FLOOR, int(round(MAKE_FULL_FRACTION * nf_area)))
        print(f"  [find_makes] area-scaled thresholds: "
              f"lower>={threshold} (area={nl_area}), full>={full_threshold} (area={nf_area})")

    approach_frac = _approach_on_screen_frac(calib, frame_h)
    use_approach_in_gate = approach_frac >= APPROACH_ON_SCREEN_MIN
    if not use_approach_in_gate:
        print(f"  [find_makes] approach box only {approach_frac*100:.0f}% on-screen — "
              f"dropping it from upstream gate (using rim + net_upper only)")

    # Scale the upstream-activity floor to region area when available.
    # Far-distance rims produce single-digit pre-peak counts for real makes;
    # the legacy absolute floor of 40 incorrectly rejects them.
    if "rim_area" in scan_result and "net_upper_area" in scan_result:
        # Approach area is intentionally excluded from the reference: it can
        # be ~100x larger than rim/upr (approach_half_w is set wide to catch
        # the ball's arc, not its ball-pixel count). Including it inflates
        # the floor far above the actual ball-pixel signal — observed 6:48
        # make had clear rim/upr/lwr/below propagation but max upstream
        # signal of only 11, killed by a 12-pixel floor derived from
        # approach_area=2400.
        up_areas = [
            int(np.asarray(scan_result["rim_area"]).flatten()[0]),
            int(np.asarray(scan_result["net_upper_area"]).flatten()[0]),
        ]
        ref_area = max(up_areas)
        min_upstream_activity = max(MIN_UPSTREAM_FLOOR,
                                    int(round(MIN_UPSTREAM_FRACTION * ref_area)))
        print(f"  [find_makes] upstream floor: {min_upstream_activity} "
              f"(area-scaled from {ref_area})")

    # Scale the below-post floor to region area when available. Very
    # far-distance rims can drop a ball that registers only ~10 pixels
    # below the net — the legacy absolute floor of 50 is too aggressive.
    bel_area = None
    if "below_area" in scan_result:
        bel_area = int(np.asarray(scan_result["below_area"]).flatten()[0])
        min_below_post = max(MIN_BELOW_POST_FLOOR,
                             int(round(MIN_BELOW_POST_FRACTION * bel_area)))
        print(f"  [find_makes] below_post floor: {min_below_post} "
              f"(area-scaled from {bel_area})")

    # Scale every remaining absolute pixel threshold to its natural reference
    # region's area, so detection works identically at 360p, 720p, 1080p, 4K.
    # Floors prevent absurdly small thresholds on tiny calibrations while
    # still letting low-res videos detect makes that register as 1-2 pixels.
    bel_pre_mean_max = BEL_PRE_MEAN_MAX
    bel_pre_mean_abs_max = BEL_PRE_MEAN_ABSOLUTE_MAX
    upstream_exempt_min = UPSTREAM_EXEMPT_MIN
    bel_dominant_max_upstream = BEL_DOMINANT_MAX_UPSTREAM
    approach_gap_min_app = APPROACH_GAP_MIN_APP
    if bel_area is not None:
        bel_pre_mean_max = max(2, int(round(BEL_PRE_MEAN_FRAC * bel_area)))
        bel_pre_mean_abs_max = max(3, int(round(BEL_PRE_MEAN_ABSOLUTE_FRAC * bel_area)))
    if "rim_area" in scan_result and "net_upper_area" in scan_result:
        rim_a = int(np.asarray(scan_result["rim_area"]).flatten()[0])
        upr_a = int(np.asarray(scan_result["net_upper_area"]).flatten()[0])
        bel_dominant_max_upstream = max(
            2, int(round(BEL_DOMINANT_MAX_UPSTREAM_FRAC * max(rim_a, upr_a)))
        )
        # For the strong-upstream exemption, ANY upstream region's signal can
        # rescue the candidate — pick the largest available area so a fully
        # saturated approach (typical for close-camera makes) clears the bar.
        exempt_refs = [rim_a, upr_a]
        if "approach_area" in scan_result:
            exempt_refs.append(int(np.asarray(scan_result["approach_area"]).flatten()[0]))
        upstream_exempt_min = max(5, int(round(UPSTREAM_EXEMPT_FRAC * max(exempt_refs))))
    if "approach_area" in scan_result:
        app_a = int(np.asarray(scan_result["approach_area"]).flatten()[0])
        approach_gap_min_app = max(2, int(round(APPROACH_GAP_MIN_APP_FRAC * app_a)))
    print(f"  [find_makes] kill/exempt thresholds: "
          f"bel_pre_mean_max={bel_pre_mean_max} "
          f"bel_pre_mean_abs_max={bel_pre_mean_abs_max} "
          f"upstream_exempt_min={upstream_exempt_min} "
          f"bel_dominant_max_upstream={bel_dominant_max_upstream} "
          f"approach_gap_min_app={approach_gap_min_app}")

    n = len(times)
    video_end = float(times[-1]) if n > 0 else 0.0
    # Candidate gate uses net_full only — see comment below the dedup block.
    # The lwr-required gate is too strict at low resolutions where the lower
    # half of the net trapezoid is a handful of pixels: real makes register
    # entirely in upper-net (full > 0, lwr = 0).
    above = full >= full_threshold

    # Collect argmax of every contiguous above-threshold run, then dedup
    # within min_spacing BEFORE applying filters. This way each shot is
    # represented by its single strongest peak; if that peak is an FP, the
    # whole cluster dies. Previously dedup ran AFTER filters, so a stronger
    # peak that got killed by a filter left a weaker neighbor to survive
    # — observed with v0 9:11 FP, where the 552.0s peak (lwr=109) was
    # killed by the bel_pre filter but a secondary peak at 553.6s (lwr=92)
    # leaked through.
    # Primary candidate signal is `net_full` (the whole net trapezoid), not
    # `net_lower`. At low resolutions the lower-net region can be only
    # ~10-20 px wide, so a real make often registers entirely in net_upper
    # with lwr=0. Using net_full catches those cases; the trajectory filters
    # below (bel_post drop, upstream propagation, persistence, rim-dom)
    # do the FP rejection. Verified on 360p test footage: this captures
    # ~5 additional real makes per half and kills 12:15 FP via isolation.
    candidate_idx = []
    i = 0
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < n and above[j]:
            j += 1
        seg = full[i:j]
        candidate_idx.append(i + int(np.argmax(seg)))
        i = j

    candidate_idx.sort(key=lambda idx: float(times[idx]))
    deduped_idx = []
    for cidx in candidate_idx:
        if (deduped_idx and
                float(times[cidx]) - float(times[deduped_idx[-1]]) < min_spacing_sec):
            if int(full[cidx]) > int(full[deduped_idx[-1]]):
                deduped_idx[-1] = cidx
        else:
            deduped_idx.append(cidx)

    peaks = []
    for peak_idx in deduped_idx:
        t_peak = float(times[peak_idx])

        # 1) trim head/tail of video
        if t_peak < skip_head_sec or t_peak > video_end - skip_tail_sec:
            continue

        # 2) peak shape — sustained signal = camera artifact, not a shot
        persistence = _peak_persistence_sec(full, peak_idx)
        if persistence > max_persistence_sec:
            continue

        # 3) ball must actually drop out of the net
        post_mask = (times > t_peak) & (times <= t_peak + BELOW_POST_WINDOW_SEC)
        post_idx = np.where(post_mask)[0]
        below_post_max = int(below[post_idx].max()) if len(post_idx) else 0
        if below_post_max < min_below_post:
            continue

        # 4) ball must have propagated through rim/approach/upper around
        #    the lower-net peak. Rejects isolated orange spikes (players
        #    moving, court glare) that never touched the upper regions.
        #    Window includes the peak frame + UPSTREAM_POST_SEC after:
        #    very-fast far-rim makes can register upper/rim activity only
        #    during or just after the peak frame itself.
        up_mask = ((times >= t_peak - upstream_window_sec) &
                   (times <= t_peak + UPSTREAM_POST_SEC))
        up_idx = np.where(up_mask)[0]
        if len(up_idx):
            components = [
                int(scan_result["rim"][up_idx].max()),
                int(scan_result["net_upper"][up_idx].max()),
            ]
            if use_approach_in_gate:
                components.append(int(scan_result["approach"][up_idx].max()))
            upstream_max = max(components)
        else:
            upstream_max = 0
        if upstream_max < min_upstream_activity:
            continue

        # 5) camera-pan / saturation filter — whole view lit at once, not a
        #    ball transiting the net
        if all(f"{k}_area" in scan_result for k in
               ("rim", "approach", "net_upper", "net_lower", "below")):
            wl = max(0, peak_idx - SAT_WINDOW_SAMPLES)
            wh = min(n, peak_idx + SAT_WINDOW_SAMPLES + 1)
            n_sat = 0
            for rname in ("net_lower", "net_upper", "rim", "approach", "below"):
                area = int(np.asarray(scan_result[f"{rname}_area"]).flatten()[0])
                if area <= 0:
                    continue
                peak_local = int(scan_result[rname][wl:wh].max())
                if peak_local >= SAT_PCT * area:
                    n_sat += 1
            if n_sat >= SAT_MIN_REGIONS:
                continue

        # 6) rim-dominance filter — ball hit rim/approach but didn't pass
        #    through. Real makes have full >= ~0.6 * max(rim, approach).
        #    SKIPPED when bel_post is convincingly strong: a clear below-net
        #    drop is direct proof the ball went through, regardless of how
        #    much it rattled the rim on the way. Without this skip, real
        #    far-rim makes that touch the rim hard (low-res case 11:24:
        #    full=4, rim=7, bel_post=8) get incorrectly killed.
        rim_peak = int(scan_result["rim"][peak_idx])
        app_peak = int(scan_result["approach"][peak_idx])
        rim_or_app = max(rim_peak, app_peak)
        strong_drop = below_post_max >= 2 * min_below_post
        if rim_or_app > 0 and not strong_drop:
            if int(full[peak_idx]) < LOWER_VS_RIM_MIN_RATIO * rim_or_app:
                continue

        # 7) isolation filter — a peak with essentially zero neighbors is
        #    a single-frame artifact, not a ball transit. Real makes leave
        #    measurable signal in adjacent samples.
        lo = max(0, peak_idx - 3)
        hi = min(n, peak_idx + 4)
        neighbors = full[lo:hi].copy()
        neighbors[peak_idx - lo] = 0
        full_2nd = int(neighbors.max())
        if full[peak_idx] / (full_2nd + 1) >= ISOLATION_MAX_RATIO:
            continue

        # 8) sustained-below-blob filter — orange was already in the below
        #    region for a sizeable fraction of the 1.5s leading up to the
        #    peak. Exempt if strong upstream activity indicates the ball
        #    really did propagate through the net, unless bel_pre_mean is
        #    so absurdly large that even strong upstream can't save it
        #    (e.g. the prior shot's aftermath is still filling the below
        #    region when this peak starts).
        bel_pre_idx = np.where((times >= t_peak - BEL_PRE_WINDOW_SEC) &
                               (times < t_peak))[0]
        bel_pre_mean = (float(below[bel_pre_idx].mean())
                        if len(bel_pre_idx) else 0.0)
        pre_rim_max = int(scan_result["rim"][bel_pre_idx].max()) if len(bel_pre_idx) else 0
        pre_upr_max = int(scan_result["net_upper"][bel_pre_idx].max()) if len(bel_pre_idx) else 0
        pre_app_max = int(scan_result["approach"][bel_pre_idx].max()) if len(bel_pre_idx) else 0
        strong_upstream = max(pre_rim_max, pre_upr_max, pre_app_max) >= upstream_exempt_min
        if bel_pre_mean >= bel_pre_mean_abs_max:
            continue
        if bel_pre_mean >= bel_pre_mean_max and not strong_upstream:
            continue

        # 9) below-dominant filter — bel dominant at peak with no coincident
        #    upstream activity means the "ball" was really a flash in the
        #    below region (camera pan, exposure, orange object below net).
        #    Compares bel to full (the whole-net signal), so a make where
        #    the ball registers entirely in upper-net still gets credit.
        bel_peak = int(below[peak_idx])
        full_peak_val = int(full[peak_idx])
        upr_at_peak = int(scan_result["net_upper"][peak_idx])
        max_up_at_peak = max(rim_peak, upr_at_peak, app_peak)
        bel_dominant = (bel_peak >= BEL_DOMINANT_RATIO * full_peak_val
                        and max_up_at_peak < bel_dominant_max_upstream)
        if bel_dominant:
            continue

        # 10) approach-to-net continuity — a strong pre-peak approach blob
        #     followed by a completely empty frame before the net entry is
        #     physically impossible for a single shot. Kills v0 17:43 FP.
        gap_idx = np.where(
            (times >= t_peak - APPROACH_GAP_PRE_START_SEC) &
            (times <= t_peak - APPROACH_GAP_PRE_END_SEC)
        )[0]
        if len(gap_idx):
            app_segment = scan_result["approach"][gap_idx]
            if int(app_segment.max()) >= approach_gap_min_app:
                app_peak_local = gap_idx[int(np.argmax(app_segment))]
                mid_idx = np.where(
                    (times > times[app_peak_local]) & (times < t_peak)
                )[0]
                has_zero_gap = any(
                    (int(scan_result["rim"][b]) +
                     int(scan_result["approach"][b]) +
                     int(scan_result["net_upper"][b]) +
                     int(lower[b]) +
                     int(below[b])) == 0
                    for b in mid_idx
                )
                if has_zero_gap:
                    continue

        peaks.append({
            "t": t_peak,
            "peak_lower": int(lower[peak_idx]),
            "peak_full": int(full[peak_idx]),
            "peak_rim": int(scan_result["rim"][peak_idx]),
            "peak_below": int(below[peak_idx]),
            "peak_approach": int(scan_result["approach"][peak_idx]),
            "persistence_sec": float(persistence),
            "below_post_max": below_post_max,
            "upstream_max": upstream_max,
        })

    peaks.sort(key=lambda p: p["t"])
    return peaks


def find_input_videos():
    root = os.path.join(PROJECT_ROOT, "input")
    videos = []
    for d in sorted(os.listdir(root)):
        dp = os.path.join(root, d)
        if not os.path.isdir(dp):
            continue
        for f in sorted(os.listdir(dp)):
            if f.lower().endswith((".mov", ".mp4")):
                videos.append(os.path.join(dp, f))
                break
    return videos


def load_calibs(videos):
    calibs = []
    for vp in videos:
        cp = os.path.join(os.path.dirname(vp), "calib.json")
        with open(cp) as f:
            calibs.append(json.load(f))
    return calibs


def _video_frame_h(video_path):
    cap = cv2.VideoCapture(video_path)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return h


def scan_all(force=False):
    videos = find_input_videos()
    calibs = load_calibs(videos)
    results = []
    for vp, calib in zip(videos, calibs):
        print(f"\n=== {Path(vp).name} ===")
        scan = scan_video(vp, calib, force=force)
        makes = find_makes(scan, calib=calib, frame_h=_video_frame_h(vp))
        print(f"  found {len(makes)} make peaks "
              f"(threshold lower>={MAKE_LOWER_THRESHOLD}, full>={MAKE_FULL_THRESHOLD})")
        results.append({"video": vp, "calib": calib, "scan": scan, "makes": makes})
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="ignore scan cache")
    args = ap.parse_args()
    results = scan_all(force=args.force)
    print("\n=== Makes by video ===")
    for r in results:
        print(f"\n{Path(r['video']).name}: {len(r['makes'])} makes")
        for m in r["makes"]:
            mm, ss = divmod(int(m["t"]), 60)
            print(f"  {mm:>2}:{ss:02d}  lower={m['peak_lower']:>4d} "
                  f"full={m['peak_full']:>4d}  below={m['peak_below']:>4d}")
