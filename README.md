# bball-highlights

Auto-generate a made-shots highlight reel from two half-length videos of a
pickup basketball game.

For each frame it runs a YOLO object detector to find the basketball near the
calibrated rim, and calls a **make** when the ball passes from clearly *above*
the rim to clearly *below* it (within the rim's width, descending, no
bounce-back-up) — then cuts those moments together with ffmpeg.

> Originally a color/motion prototype by a friend; reworked to use ball
> detection + a geometric rim-plane test. See [`NOTES.md`](NOTES.md) for the
> full design, why the old approach struggled, and what's next.

## Setup (macOS, Apple Silicon)

```bash
brew install ffmpeg                      # for clip export
python3.11 -m venv venv                  # torch/YOLO want Python 3.11
./venv/bin/python -m pip install -U pip
./venv/bin/python -m pip install -r requirements.txt
```

The YOLO weight (`yolo11m.pt`, ~39MB) downloads automatically on first run.
Inference uses the GPU (Apple MPS) if available.

## Run

```bash
# 1. Put each half in its slot (any filename):
#      input/firsthalf/<video>.mp4
#      input/secondhalf/<video>.mp4

# 2. Mark the near hoop's rim once per video (drag one box, press ENTER):
./venv/bin/python ui/calibrate_rim.py input/firsthalf/first_half.mp4
./venv/bin/python ui/calibrate_rim.py input/secondhalf/second_half.mp4

# 3. Build the reel:
./venv/bin/python make_reel.py --detector yolo
#    -> output/<today>/reel.mp4
```

First scan ≈ 1 min per 1.5 min of footage; results cache to `.cache/`, so
re-runs are instant. `--detector color` selects the legacy heuristic.

See [`QUICKSTART.md`](QUICKSTART.md) for more detail.

## Measure accuracy

Hand-label a game's makes (mm:ss per line; copy `validation/EXAMPLE_truth.csv`),
then:

```bash
./venv/bin/python validate.py --truth validation/your_game.csv
```

Prints precision / recall / F1 and lists missed vs. spurious detections.
Detector knobs live at the top of `pipeline/detect_makes_yolo.py`.

## Layout

```
make_reel.py               end-to-end: stage -> calibrate -> detect -> export
pipeline/
  detect_makes_yolo.py     YOLO ball detection + rim-plane make detector (default)
  scan_makes.py            legacy color/motion detector (--detector color)
  build_reel.py            clip budgeting + ffmpeg export
  classify_events.py       calibration geometry + region masks
ui/
  calibrate_rim.py         one-box rim calibration (for the YOLO detector)
  calibrate.py             original 3-box calibration
validate.py                precision/recall against hand-labeled makes
```

## Limitations

Single angled camera can't see depth, so a near-miss and a clean make sometimes
look identical from the side — some error is inherent to the footage, not the
code. Higher/closer camera angles and a static mount help most. Details in
[`NOTES.md`](NOTES.md).
