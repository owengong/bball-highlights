# Quickstart — basketball highlight reel

Everything runs through the virtualenv in `./venv` (Python 3.11, with OpenCV +
the YOLO detector). Always call Python as `./venv/bin/python`.

## 1. Add your two videos

Either drop/symlink them into the input slots:

```
input/firsthalf/first_half.mp4      # first half (any filename ok)
input/secondhalf/second_half.mp4    # second half
```

…or just pass the paths and let the script stage them for you (step 3).

## 2. Mark the rim (once per game, ~10 seconds each)

The detector needs to know where the near hoop's rim is. A window opens showing
a clean frame — **drag a box tightly around the orange rim, press ENTER**:

```
./venv/bin/python ui/calibrate_rim.py input/firsthalf/first_half.mp4
./venv/bin/python ui/calibrate_rim.py input/secondhalf/second_half.mp4
```

It writes `calib.json` next to each video and a `calib_preview.jpg` — open the
preview and check the red box hugs the rim. Re-run if it's off.

(The first half of *SRM vs Lob City* already has a `calib.json` I set by hand —
verify its preview; redraw if the box isn't on the rim.)

## 3. Build the reel

```
./venv/bin/python make_reel.py --detector yolo
```

or stage + build in one go:

```
./venv/bin/python make_reel.py ~/Downloads/game_h1.mp4 ~/Downloads/game_h2.mp4 --detector yolo
```

Output lands in `output/<today>/reel.mp4`.

Notes:
- The scan uses your Mac's GPU (MPS). Expect **~1 minute of scan per ~1.5 min of
  video** the first time; results are cached (`.cache/*_yolo_*.npz`), so
  re-running or re-tuning is instant.
- `--detector color` falls back to the old HSV/motion method (not recommended).
- Add `--force` to ignore the cache and re-scan.

## 4. Measure accuracy (precision / recall)

This is how you stop guessing and actually know if a change helped.

1. Watch a game, jot the **mm:ss of every made basket** at the near hoop into a
   CSV (copy `validation/EXAMPLE_truth.csv`):

   ```
   firsthalf,  8:37
   firsthalf,  11:02
   secondhalf, 1:14
   ```

2. Run:

   ```
   ./venv/bin/python validate.py --truth validation/lobcity_truth.csv
   ```

   It prints precision / recall / F1 and lists exactly which makes were **missed**
   and which detections were **spurious** — so you know what to fix.

3. Tune. The detector's knobs live at the top of
   `pipeline/detect_makes_yolo.py` (e.g. `CONF`, `MAX_CROSS_GAP_SEC`,
   `X_GATE_MARGIN`, `MIN_DESCENT_PX_S`). Change one, re-run `validate.py`
   (instant — it reuses the cached detections unless you pass `--force`).

## How it works (1 paragraph)

For each sampled frame, YOLO detects the basketball inside a box around the
calibrated rim. A **make** is when the ball is seen clearly *above* the rim and
then clearly *below* it (within the rim's width, descending) without bouncing
back up — which brackets the instant the net hides the ball, instead of trying
to see orange pixels through the net. This replaces the old ~10 hand-tuned
color/pixel filters with one geometric test on the actual ball.
