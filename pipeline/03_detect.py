"""
Stage 3 - detection with FAR-FIELD RESCUE (maximise recall on tiny overpass cars).

Two passes, merged:
  1. MAIN  - SAHI tiled inference over the full frame (YOLO11x / COCO), slice 512.
  2. FAR   - the overpass / top-road band is cropped, upscaled 2.5x and re-detected
             with SAHI at a LOWER confidence, then mapped back to original coords.
             The upscale turns ~10-20 px vehicles into ~25-50 px, so YOLO recovers
             the tiny cars a single pass misses.
Passes are merged with a class-agnostic greedy NMS (IoU 0.55): true duplicates from
the pass overlap are collapsed, but distinct nearby tiny cars are preserved.
Low-confidence far detections are KEPT on purpose - the SORT tracker validates them
across frames (a one-frame ghost never reaches MIN_HITS; a consistent car does).

Saves dets.pkl: list (len N) of arrays [x1, y1, x2, y2, conf, cls].
"""
import os, glob, time, pickle, numpy as np, torch, cv2
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
OUT    = os.path.join(ROOT, "pipeline", "out"); os.makedirs(OUT, exist_ok=True)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
VEH    = {2, 3, 5, 7}                 # COCO car, motorcycle, bus, truck
N      = len(FRAMES)
CONF_MAIN, CONF_FAR = 0.25, 0.12
FX1, FY1, FX2, FY2 = 470, 150, 1450, 400      # overpass / far-road band (between the L/R HUD panels)
SCALE = 2.5

model    = YOLO("yolo11x.pt")
det_main = AutoDetectionModel.from_pretrained(model_type="ultralytics", model=model, confidence_threshold=CONF_MAIN, device=device)
det_far  = AutoDetectionModel.from_pretrained(model_type="ultralytics", model=model, confidence_threshold=CONF_FAR, device=device)

def nms_agnostic(rows, iou_thr=0.55):
    if not rows: return np.zeros((0, 6), np.float32)
    b = np.array(rows, np.float32); order = np.argsort(-b[:, 4]); keep = []
    while len(order):
        i = order[0]; keep.append(i); rest = order[1:]
        if len(rest) == 0: break
        xx1 = np.maximum(b[i, 0], b[rest, 0]); yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2]); yy2 = np.minimum(b[i, 3], b[rest, 3])
        w = np.clip(xx2 - xx1, 0, None); h = np.clip(yy2 - yy1, 0, None); inter = w * h
        ai = (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1]); ar = (b[rest, 2] - b[rest, 0]) * (b[rest, 3] - b[rest, 1])
        iou = inter / (ai + ar - inter + 1e-9)
        order = rest[iou < iou_thr]
    return b[keep]

dets, t0, zc = [], time.time(), {"near": 0, "mid": 0, "far": 0}
for i, fp in enumerate(FRAMES):
    img = cv2.imread(fp)
    s = get_sliced_prediction(fp, det_main, slice_height=512, slice_width=512,
                              overlap_height_ratio=0.25, overlap_width_ratio=0.25,
                              perform_standard_pred=True, postprocess_type="GREEDYNMM",
                              postprocess_match_threshold=0.5, verbose=0)
    rows = [[o.bbox.minx, o.bbox.miny, o.bbox.maxx, o.bbox.maxy, o.score.value, o.category.id]
            for o in s.object_prediction_list if o.category.id in VEH]
    # ---- far-field rescue ----
    roi = img[FY1:FY2, FX1:FX2]
    up = cv2.resize(roi, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    s2 = get_sliced_prediction(up, det_far, slice_height=384, slice_width=384,
                               overlap_height_ratio=0.2, overlap_width_ratio=0.2,
                               perform_standard_pred=True, postprocess_type="GREEDYNMM",
                               postprocess_match_threshold=0.4, verbose=0)
    for o in s2.object_prediction_list:
        if o.category.id in VEH:
            rows.append([FX1 + o.bbox.minx / SCALE, FY1 + o.bbox.miny / SCALE,
                         FX1 + o.bbox.maxx / SCALE, FY1 + o.bbox.maxy / SCALE,
                         o.score.value, o.category.id])
    m = nms_agnostic(rows, 0.55)
    dets.append(m.reshape(-1, 6).astype(np.float32))
    for r in m:
        cy = (r[1] + r[3]) / 2
        zc["far" if cy < 360 else "mid" if cy < 560 else "near"] += 1
    if i % 30 == 0:
        print(f"  {i:3d}/{N}  {len(m)} veh  ({time.time()-t0:.0f}s)")
with open(os.path.join(OUT, "dets.pkl"), "wb") as f:
    pickle.dump(dets, f)
print(f"[detect] saved dets.pkl  {N} frames  in {time.time()-t0:.1f}s")
print(f"[detect] zone totals (by box-centre y): near(>560)={zc['near']}  mid(360-560)={zc['mid']}  far(<360)={zc['far']}")
