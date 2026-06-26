# 🚁 Aerial Traffic Analysis

**Vehicle detection & speed estimation on drone footage** — built and tuned on an aerial clip of the **Islamabad Blue-Area Expressway**. It detects every vehicle (cars, vans, trucks, buses, motorbikes) with **VisDrone-YOLOv8l + SAHI** tiling, then estimates per-vehicle speed using **ego-motion-compensated homography** — the drone is zooming, so the camera motion is cancelled *before* anything is measured.

![Detected frame](detected/detected_frame_0097.png)

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-blue">
  <img alt="YOLO" src="https://img.shields.io/badge/YOLO-VisDrone%20%2B%20SAHI-purple">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-CV-green">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-lightgrey">
</p>

---

## ✨ Highlights
- **~160 vehicles detected per frame** — about **4× the recall** of stock COCO YOLO on the same clip
- **SAHI sliced inference** recovers the tiny, distant cars near the vanishing point that full-frame detectors miss
- **Ego-motion compensation** (ORB + RANSAC homography) cancels the drone push-in so the speed math is valid
- **Automatic metric calibration** — every car is a known-size ruler (4.5 × 1.8 m); no manual point-picking, works across all road directions
- **1080p annotated overlay** with speed-coloured boxes, fading motion trails, and a live HUD

## 🖼️ Sample detections

| Frame 0018 | Frame 0129 |
|:--:|:--:|
| ![](detected/detected_frame_0018.png) | ![](detected/detected_frame_0129.png) |

| Frame | Vehicles | Breakdown |
|------:|:--------:|-----------|
| 0018 | **163** | 133 car · 11 van · 6 truck · 2 bus · 10 motor |
| 0054 | **168** | 136 car · 14 van · 7 truck · 10 motor |
| 0097 | **167** | 138 car · 11 van · 7 truck · 2 bus · 9 motor |
| 0129 | **173** | 140 car · 15 van · 5 truck · 3 bus · 8 motor |
| 0182 | **154** | 127 car · 12 van · 8 truck · 2 bus · 5 motor |

## 🧠 How it works

```mermaid
flowchart LR
  A[input.mp4] --> B[extract frames]
  B --> C["VisDrone-YOLOv8l + SAHI<br/>detect every vehicle"]
  B --> D["ORB + RANSAC homography<br/>ego-motion compensation"]
  C --> E["Kalman-SORT tracking<br/>in stabilized frame"]
  D --> E
  E --> F["car-as-ruler scale field<br/>pixels → metres"]
  F --> G["speed (km/h)<br/>median-filtered + clamped"]
  G --> H[1080p annotated overlay]
```

1. **Detection** — [`mshamrai/yolov8l-visdrone`](https://huggingface.co/mshamrai/yolov8l-visdrone) wrapped in **SAHI** (384 px slices, 30 % overlap). VisDrone is drone-native, so it nails small overhead vehicles COCO weights miss. SAHI adds +5–14 % AP on aerial small objects. ([paper](https://arxiv.org/abs/2202.06934))
2. **Ego-motion** — a per-frame homography from ORB features + RANSAC maps each frame back to frame 0. Validated by warping late frames onto frame 0: the **ground plane registers razor-sharp** despite the zoom (only the moving cars and tall-building tops double up).
3. **Tracking** — a compact **Kalman-SORT** runs in the stabilized coordinate frame with gap-bridging, giving stable IDs without the camera motion confusing association.
4. **Speed** — each moving *car* (known 4.5 × 1.8 m footprint) is orientation-corrected by its own travel direction and used as a ruler to fit a smooth **metres-per-pixel field** over the ground plane. Trajectories are median-filtered and physically clamped. Published drone methods reach ±2–3 km/h with a **hovering** drone + GPS; with a moving camera and no ground truth, treat these as **estimates (±~15 %)**. ([trajectory extraction, 2025](https://www.sciencedirect.com/science/article/pii/S0968090X25002098))

## 📁 Project structure
```
.
├── pipeline/
│   ├── extract_frames.py   # 0. input.mp4 -> frames/
│   ├── detect_frames.py    # detection-only showcase images -> detected/
│   ├── ego_motion.py       # 1. per-frame homography           -> homs.npy
│   ├── detect_track.py     # 2. SAHI detection + tracking       -> tracks.pkl
│   ├── retrack.py          # 3. clean re-tracking               -> tracks2.pkl
│   ├── speed.py            # 4. calibration + speed             -> speeds.pkl
│   └── render.py           # 5. 1080p annotated overlay         -> pipeline/out/render/
├── detected/               # committed sample annotated frames
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Setup
```bash
pip install -r requirements.txt
# Install the CUDA build of PyTorch that matches your GPU:
#   https://pytorch.org/get-started/locally/
```
Also requires **ffmpeg** on your PATH. Model weights download automatically on first run.

## ▶️ Usage
Drop your clip at `input.mp4` in the repo root, then:
```bash
python pipeline/extract_frames.py     # -> frames/
python pipeline/detect_frames.py      # -> detected/   (quick detection showcase)

# full speed-estimation pipeline:
python pipeline/ego_motion.py
python pipeline/detect_track.py
python pipeline/retrack.py
python pipeline/speed.py
python pipeline/render.py              # annotated frames -> pipeline/out/render/
```

## 🎯 Accuracy notes
- **Detection** catches essentially every visible vehicle; the smallest far cars are intentionally box-only (no speed label).
- **Speed** values are physically-calibrated **estimates (±~15 %)**, not radar. Supply one real map distance (Google Maps "measure distance") and set `SCALE` in `speed.py` to tighten absolute accuracy.

## 🛠️ Tech stack
Python · PyTorch · Ultralytics YOLO · SAHI · OpenCV · NumPy · SciPy

## 🙏 Acknowledgements
[Ultralytics](https://github.com/ultralytics/ultralytics) · [SAHI](https://github.com/obss/sahi) · VisDrone weights by [mshamrai](https://huggingface.co/mshamrai/yolov8l-visdrone)

## 📄 License
[MIT](LICENSE)
