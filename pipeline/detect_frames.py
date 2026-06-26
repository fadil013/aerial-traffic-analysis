"""
Detection-only renderer: draw clean, colour-coded vehicle boxes on selected
frames using VisDrone-YOLOv8l + SAHI (max-recall tiling). Saves to detected/.
Edit INDICES to choose which frames to annotate.
"""
import os, glob, collections, cv2, numpy as np, torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
OUT    = os.path.join(ROOT, "detected"); os.makedirs(OUT, exist_ok=True)
INDICES = [17, 53, 96, 128, 181]            # 0-based frame indices to annotate

device = "cuda:0" if torch.cuda.is_available() else "cpu"
model  = YOLO(hf_hub_download("mshamrai/yolov8l-visdrone", "best.pt"))
det    = AutoDetectionModel.from_pretrained(model_type="ultralytics", model=model,
                                            confidence_threshold=0.18, device=device)

NAMES = {2:'bicycle', 3:'car', 4:'van', 5:'truck', 6:'tricycle', 7:'tricycle', 8:'bus', 9:'motor'}
COL   = {2:(230,0,230), 3:(70,225,70), 4:(235,200,0), 5:(0,150,255),
         6:(190,120,210), 7:(190,120,210), 8:(45,45,240), 9:(0,225,225)}
VEH   = set(COL)

def panel(img, x, y, w, h, a=0.55):
    sub = img[y:y+h, x:x+w]; rect = np.full_like(sub, (18, 18, 20))
    img[y:y+h, x:x+w] = cv2.addWeighted(sub, 1-a, rect, a, 0)
    cv2.rectangle(img, (x, y), (x+w, y+h), (70, 70, 80), 1)

for fi in INDICES:
    res = get_sliced_prediction(
        FRAMES[fi], det, slice_height=384, slice_width=384,
        overlap_height_ratio=0.3, overlap_width_ratio=0.3, perform_standard_pred=True,
        postprocess_type="NMM", postprocess_match_threshold=0.5, verbose=0)
    img = cv2.imread(FRAMES[fi]); cnt = collections.Counter()
    for o in res.object_prediction_list:
        c = o.category.id
        if c not in VEH:
            continue
        b = o.bbox
        cv2.rectangle(img, (int(b.minx), int(b.miny)), (int(b.maxx), int(b.maxy)),
                      COL[c], 2, cv2.LINE_AA)
        cnt[c] += 1
    total = sum(cnt.values()); classes = [c for c in [3, 4, 9, 5, 8, 2, 6] if cnt.get(c, 0)]
    panel(img, 12, 12, 250, 40 + 22*len(classes))
    cv2.putText(img, f"VEHICLES DETECTED: {total}", (24, 38),
                cv2.FONT_HERSHEY_DUPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    yy = 62
    for c in classes:
        cv2.rectangle(img, (24, yy-11), (40, yy+1), COL[c], -1)
        cv2.putText(img, f"{NAMES[c]}: {cnt[c]}", (48, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        yy += 22
    cv2.imwrite(os.path.join(OUT, f"detected_frame_{fi+1:04d}.png"), img)
    print(f"frame {fi+1:04d}: {total} vehicles  {dict(cnt)}")
