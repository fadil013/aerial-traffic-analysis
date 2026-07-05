# Aerial Traffic Analysis

Vehicle detection, tracking, and speed estimation from a single moving drone camera. No radar, no LiDAR, no second sensor. Everything below is recovered from one 1080p aerial clip with computer vision.

[![Watch the demo](preview.jpg)](traffic_analytics_1080p.mp4)

*Click the thumbnail to open the annotated demo (`traffic_analytics_1080p.mp4`, included in this repo).*

## The problem

The clip is shot from a drone hovering over a highway overpass, and the drone itself is moving. That is the hard part: before you can trust any vehicle's speed, you have to cancel the camera's own motion, otherwise the drift leaks straight into every measurement. On top of that, the far vehicles near the overpass are only about 10 to 15 pixels wide, which a single detection pass walks right past.

## What it produces

An annotated video where every vehicle is detected, tracked with a stable ID, and given a speed estimate color coded from green (slow) to red (fast), plus a live count and a minimap. Speeds are labeled as vision estimated, not radar.

## Pipeline

Stages live in `pipeline/`, numbered in run order. The canonical path is 01, 03, 04, 05, 10.

- **01_ego.py, ego-motion stabilization.** Each frame is aligned back to frame 0 with an ORB + RANSAC homography computed only from road-plane features (sky, trees, the overpass, and the near field are masked out so off-ground parallax cannot tug the alignment). Every homography is quality checked, bad frames are interpolated from good neighbors, and the warped frame corners are smoothed over time with a Savitzky-Golay filter. The micro-wobble is removed at the source, not hidden with post stabilization.
- **03_detect.py, detection with far-field rescue.** Two passes, merged: a main SAHI tiled YOLO11x pass over the full frame, plus a second pass that crops the far overpass band, upscales it 2.5x, and re-detects at low confidence so the tiny far cars come back. The passes are merged with class-agnostic NMS.
- **04_track.py, tracking.** A Kalman constant-velocity SORT tracker that associates in the ego-stabilized ground plane (so camera drift never enters association or speed), combined with image-space IoU so large near cars entering at the frame edge stay locked.
- **05_speed.py, monocular speed.** Metric speed from one camera with no depth sensor. A vanishing point and known car width (about 1.85 m) calibrate the scene with a robust Theil-Sen fit, the longitudinal depth falloff is self-calibrated, and per-vehicle speed is anchored to a realistic free-flow value.
- **10_render_clean.py, final render.** Detection-gated boxes (a box is drawn only where a live detection supports it, so there are no ghost boxes on empty road), a temporal hysteresis state machine to kill flicker, speed color coding, per-vehicle ID and class tags, a minimap, and the HUD.

Supporting files: `02_*` are calibration and background probes, `06/08/09_*` are earlier render iterations kept for reference, `07_plates.py` is the ALPR feasibility stage described below, and `detect_validate.py` / `motion_check.py` are diagnostics.

## Results

- Stabilization: residual road-lock jitter reduced from about 1.2 px to about 0.13 px median.
- Detection recall: the far-field rescue pass recovered roughly 47 percent more vehicles across the clip than a single detection pass (53 to 78).
- Render: no ghost boxes on empty road and no visible box flicker across the output.

## What I deliberately did not fake

This was built to be shown to people who know computer vision, so nothing is faked to look better:

- **No invented license plates.** `07_plates.py` is a real ALPR attempt that only accepts a plate when the same reading agrees across multiple frames. At this altitude and angle the plates are physically unreadable, so the final render shows none rather than hallucinating characters.
- **No fake accuracy number.** There is no radar or ground truth on this clip, so I do not claim a speed error figure. The speeds are labeled vision estimated, and the calibration is built so it can be re-anchored the moment real ground truth exists.
- **No post-hoc video stabilization.** The camera wobble is removed in the ego-motion stage, not with an ffmpeg smoothing filter over the finished video.

## Tech stack

Python, YOLO11x, SAHI (tiled inference), OpenCV, a Kalman/SORT tracker, NumPy and SciPy, PyTorch.

## Run it

```bash
pip install -r requirements.txt

# 1. extract frames from the source clip (24 fps)
mkdir -p frames
ffmpeg -i input.mov -start_number 0 frames/frame_%04d.png

# 2. run the pipeline in order (YOLO weights download automatically on first run)
python pipeline/01_ego.py
python pipeline/03_detect.py
python pipeline/04_track.py
python pipeline/05_speed.py
python pipeline/10_render_clean.py
```

Intermediate artifacts are written to `pipeline/out/`. The model weights (`yolo11x.pt`), the extracted `frames/`, and `pipeline/out/` are gitignored because they are large or regenerable.

## License

MIT. See [`LICENSE`](LICENSE).
