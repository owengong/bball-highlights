#!/usr/bin/env python3
"""
Measure detector accuracy against a hand-labeled set of known makes.

This is how you "tune to precision/recall instead of single timestamps":
  1. Watch a game and jot the mm:ss of every made basket at the near hoop
     into a CSV (see validation/EXAMPLE_truth.csv).
  2. Run:  python validate.py --truth validation/lobcity_truth.csv
  3. It runs the detector, matches detections to your labels within a few
     seconds, and prints precision / recall / F1 plus exactly which makes were
     MISSED (false negatives) and which detections were SPURIOUS (false
     positives) — so you know what to fix, instead of guessing.

Compare detectors:
    python validate.py --truth ... --detector yolo
    python validate.py --truth ... --detector color

Truth file format (one make per line, '#' comments allowed):
    # video , timestamp(mm:ss or seconds)
    firsthalf, 8:37
    firsthalf, 11:02
    secondhalf, 1:14
"video" can be: 1/first/firsthalf  or  2/second/secondhalf  (or any substring
of the video's path).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline"))

from scan_makes import find_input_videos
from build_reel import collect_makes


def parse_time(s):
    s = s.strip()
    if ":" in s:
        mm, ss = s.split(":", 1)
        return int(mm) * 60 + float(ss)
    return float(s)


def fmt(t):
    m, s = divmod(int(round(t)), 60)
    return f"{m}:{s:02d}"


def _norm(s):
    return s.lower().replace("_", "").replace(" ", "").replace("-", "")


def match_video(token, videos):
    aliases = {"1": "firsthalf", "first": "firsthalf", "firsthalf": "firsthalf", "h1": "firsthalf",
               "2": "secondhalf", "second": "secondhalf", "secondhalf": "secondhalf", "h2": "secondhalf"}
    tk = _norm(token)
    target = aliases.get(tk, tk)
    for v in videos:
        if target in _norm(v):
            return v
    return None


def load_truth(path, videos):
    truth = {}
    with open(path) as f:
        for ln, raw in enumerate(f, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if "," in line:
                tok, t = line.split(",", 1)
            else:
                # bare timestamp -> default to first video
                tok, t = "1", line
            v = match_video(tok, videos)
            if v is None:
                print(f"  [warn] line {ln}: no video matches '{tok.strip()}' — skipped")
                continue
            truth.setdefault(v, []).append(parse_time(t))
    for v in truth:
        truth[v].sort()
    return truth


def match(truth_times, det_times, tol):
    """Greedy nearest matching within tol. Returns (tp, fn_list, fp_list)."""
    det = sorted(det_times)
    used = [False] * len(det)
    tp = 0
    fn = []
    for gt in truth_times:
        best, bi = tol + 1e9, -1
        for i, d in enumerate(det):
            if used[i]:
                continue
            if abs(d - gt) < best:
                best, bi = abs(d - gt), i
        if bi >= 0 and best <= tol:
            used[bi] = True
            tp += 1
        else:
            fn.append(gt)
    fp = [det[i] for i in range(len(det)) if not used[i]]
    return tp, fn, fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True, help="CSV of known make timestamps")
    ap.add_argument("--detector", choices=["yolo", "color"], default="yolo")
    ap.add_argument("--tol", type=float, default=4.0, help="match window seconds (default 4)")
    ap.add_argument("--force", action="store_true", help="ignore detection cache")
    args = ap.parse_args()

    videos = find_input_videos()
    if not videos:
        sys.exit("No input videos found under input/. Stage them first.")
    truth = load_truth(args.truth, videos)
    if not truth:
        sys.exit("No usable truth rows parsed.")

    print(f"\nRunning '{args.detector}' detector...")
    makes = collect_makes(force=args.force, detector=args.detector)
    det_by_video = {}
    for m in makes:
        det_by_video.setdefault(m["video_path"], []).append(m["t"])

    TP = FP = FN = 0
    print(f"\n{'='*64}\nResults (match tolerance = +/-{args.tol:.0f}s)\n{'='*64}")
    for v in videos:
        gts = truth.get(v, [])
        dts = det_by_video.get(v, [])
        if not gts and not dts:
            continue
        tp, fn, fp = match(gts, dts, args.tol)
        TP += tp; FN += len(fn); FP += len(fp)
        name = os.path.basename(os.path.dirname(v)) or os.path.basename(v)
        prec = tp / (tp + len(fp)) if (tp + len(fp)) else 0.0
        rec = tp / (tp + len(fn)) if (tp + len(fn)) else 0.0
        print(f"\n[{name}]  labeled={len(gts)}  detected={len(dts)}  "
              f"TP={tp} FP={len(fp)} FN={len(fn)}  precision={prec:.0%} recall={rec:.0%}")
        if fn:
            print("   MISSED makes (raise recall): " + ", ".join(fmt(t) for t in fn))
        if fp:
            print("   SPURIOUS detections (raise precision): " + ", ".join(fmt(t) for t in fp))

    prec = TP / (TP + FP) if (TP + FP) else 0.0
    rec = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    print(f"\n{'='*64}\nOVERALL  TP={TP} FP={FP} FN={FN}\n"
          f"  precision={prec:.0%}  recall={rec:.0%}  F1={f1:.0%}\n{'='*64}")


if __name__ == "__main__":
    main()
