# Project notes — design, decisions, status

A running record so the context isn't lost. Last updated 2026-05-31.

## Background

Generates a made-shots highlight reel from two half-length videos of a pickup
game. The original version (by a friend) detected makes purely from color +
motion: it AND-ed an HSV "orange" mask with frame-differencing motion, counted
the surviving pixels inside hand-drawn rim/net boxes, and declared a make when
that count crossed a threshold and survived ~10 stacked filters.

### Why the original struggled

- **No ball, just pixels.** It never detected *a ball* — any moving orange-ish
  region (red/tan jerseys, skin, the wood floor during a pan) counted the same
  as a ball, while a clean swish hidden by the white net produced almost no
  orange pixels exactly when it mattered. Hence both missed makes and false
  includes.
- **Pixel-starved signal.** At realistic camera distance the through-the-net
  ball was ~1–3 surviving pixels after masking; the code's own comments admit
  makes registered as "just 2 pixels" and set 1-pixel floors. Decisions were
  being made on the difference between ~1 and ~3 pixels against a near-zero
  noise floor.
- **Overfit filters.** ~10 sequential reject filters with constants tuned to
  specific clip timestamps (e.g. "kills the 17:43 false positive") — brittle
  across gyms/lighting/cameras.
- **Wouldn't even run as-shipped.** Paths were hardcoded to the author's home
  directory; the bundled venv was built on another machine (Python 3.13) and
  was non-functional here.

## What changed (2026-05-31)

1. **Runs anywhere.** Hardcoded `~/Desktop/basketball-highlights` paths replaced
   with a project-relative `PROJECT_ROOT`. Environment rebuilt on Python 3.11
   with opencv + numpy + ultralytics/torch (Apple MPS GPU).
2. **New detector — `pipeline/detect_makes_yolo.py`** (default, `--detector yolo`):
   - Per sampled frame, YOLO (`yolo11m.pt`, COCO "sports ball") detects the ball
     in a ROI around the calibrated rim; keep the detection nearest the rim →
     a sparse ball trajectory.
   - **Make = ball clearly above the rim → clearly below it, within the rim's
     x-width, descending fast enough, and not bouncing back above** within a
     short window. This *brackets* the net-occlusion gap instead of fighting it,
     and is robust to jerseys/skin/floor because it tracks the actual ball.
   - One geometric test replaces the 10-filter stack. Knobs (CONF,
     MAX_CROSS_GAP_SEC, X_GATE_MARGIN, MIN_DESCENT_PX_S, etc.) are at the top of
     the file. Per-video detections cache to `.cache/*_yolo_*.npz`, so re-tuning
     `find_makes_yolo` is instant.
3. **Simple calibration — `ui/calibrate_rim.py`**: one box around the rim per
   game (camera differs slightly each game, so calibrate per game).
4. **Validation — `validate.py`**: compares detections to a hand-labeled CSV of
   make timestamps and reports precision / recall / F1 + which makes were missed
   vs. spurious. This is the intended tuning loop (label once, tune knobs,
   re-run — instant off the cache).
5. The legacy color detector is still available via `--detector color`.

## Footage characteristics (these drive the limits)

- **720p, 30fps, fisheye, filmed at an angle** (never top-down).
- Camera ~static within a game but **slightly different each game** → per-game
  rim calibration.
- "SRM vs Lob City 1" had a zoomed-in, unusable first ~5 minutes (one-off).
- **Near (in-play) hoop only.** It's large/close in frame (ball 50–100px,
  detected with 0.6–0.9 confidence). The far hoop's ball is ~17px and barely
  detectable — out of scope on purpose.

## How well it works / inherent limits

- **Precision looks good** — detections are real ball-through-rim events, not
  noise (a big step up from the color method).
- **Make vs. near-miss is partly unsolvable from one angled camera.** A ball
  passing in front of vs. through the rim can project to nearly identical
  pixels, so some error is inherent to the capture, not the code (estimated
  ~55–70% of the residual error). Biggest real-world improvements are
  capture-side: higher/closer camera, static mount, ideally a view looking down
  through the rim, or a contrasting-color ball.

## Status / TODO

- [x] Environment rebuilt, paths fixed, end-to-end proven on a 5-min segment
      (3 makes → reel exported).
- [ ] **Verify `input/firsthalf/calib.json`** — its rim ≈ (295,285) was set by
      reading frames, not drawn on-screen; redraw with `calibrate_rim.py` if the
      preview box isn't on the rim.
- [ ] Calibrate the second half and run both halves fully.
- [ ] **Label one game's makes and run `validate.py`** to get real precision /
      recall, then tune the knobs. (~20–40 labeled makes is plenty. 5 games of
      footage available; hold one out.)

## Gotcha

YOLO/MPS inference segfaults when launched as a background process under a
sandbox; run scans in a normal foreground terminal.
