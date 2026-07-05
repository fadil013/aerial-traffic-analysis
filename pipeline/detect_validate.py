"""
Stage 1 - detection validation.
Compare plain YOLO11x @ high-res vs SAHI tiled inference on sample frames to
pick the recall-maximising setup (especially for the tiny far-field vehicles
near the overpass). Also runs a static-camera sanity check. Saves annotated
full frames + a zoomed far-field crop for visual verification.
"""
import os, glob, collections, time, cv2, numpy as np, torch
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
OUT    = os.path.join(ROOT, "pipeline", "out", "validate"); os.makedirs(OUT, exist_ok=True)
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# COCO vehicle classes
VEH   = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
COL   = {2: (70, 225, 70), 3: (0, 225, 225), 5: (45, 45, 240), 7: (0, 150, 255)}
CONF  = 0.25

# ---- static-camera check (median abs-diff is robust to moving cars) ----
g0 = cv2.cvtColor(cv2.imread(FRAMES[0]),   cv2.COLOR_BGR2GRAY).astype(np.int16)
g1 = cv2.cvtColor(cv2.imread(FRAMES[119]), cv2.COLOR_BGR2GRAY).astype(np.int16)
g2 = cv2.cvtColor(cv2.imread(FRAMES[239]), cv2.COLOR_BGR2GRAY).astype(np.int16)
d = np.abs(g0 - g2)
print(f"[static-check] frame0 vs frame240  median|diff|={np.median(d):.2f}  p95={np.percentile(d,95):.1f}  (low median => static)")

model = YOLO("yolo11x.pt")
det   = AutoDetectionModel.from_pretrained(model_type="ultralytics", model=model,
                                           confidence_threshold=CONF, device=device)

def draw(img, boxes, tag):
    out = img.copy()
    for (x1, y1, x2, y2, c) in boxes:
        cv2.rectangle(out, (x1, y1), (x2, y2), COL[c], 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (430, 38), (18, 18, 20), -1)
    cv2.putText(out, f"{tag}: {len(boxes)} vehicles", (12, 27),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    return out

idxs = [0, 59, 119, 179, 239]
for fi in idxs:
    img = cv2.imread(FRAMES[fi])

    # plain, high-res
    t = time.time()
    r = model.predict(img, imgsz=1920, conf=CONF, classes=list(VEH), verbose=False)[0]
    plain = [(int(b[0]), int(b[1]), int(b[2]), int(b[3]), int(cl))
             for b, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())]
    t_plain = time.time() - t

    # SAHI tiled
    t = time.time()
    s = get_sliced_prediction(img, det, slice_height=512, slice_width=512,
                              overlap_height_ratio=0.25, overlap_width_ratio=0.25,
                              perform_standard_pred=True, postprocess_type="GREEDYNMM",
                              postprocess_match_threshold=0.5, verbose=0)
    sahi = [(int(o.bbox.minx), int(o.bbox.miny), int(o.bbox.maxx), int(o.bbox.maxy), o.category.id)
            for o in s.object_prediction_list if o.category.id in VEH]
    t_sahi = time.time() - t

    cv2.imwrite(os.path.join(OUT, f"f{fi+1:04d}_plain.png"), draw(img, plain, "PLAIN@1920"))
    cv2.imwrite(os.path.join(OUT, f"f{fi+1:04d}_sahi.png"),  draw(img, sahi,  "SAHI 512"))
    pc, sc = collections.Counter(b[4] for b in plain), collections.Counter(b[4] for b in sahi)
    print(f"frame {fi+1:04d}: PLAIN {len(plain):2d} ({t_plain*1000:.0f}ms) {dict((VEH[k],v) for k,v in pc.items())}"
          f"  |  SAHI {len(sahi):2d} ({t_sahi*1000:.0f}ms) {dict((VEH[k],v) for k,v in sc.items())}")

# far-field crop comparison (top-center near the overpass, where cars are tiny)
fi = 119
img = cv2.imread(FRAMES[fi])
r = model.predict(img, imgsz=1920, conf=CONF, classes=list(VEH), verbose=False)[0]
plain = [(int(b[0]),int(b[1]),int(b[2]),int(b[3]),int(cl)) for b,cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())]
s = get_sliced_prediction(img, det, slice_height=512, slice_width=512, overlap_height_ratio=0.25,
                          overlap_width_ratio=0.25, perform_standard_pred=True,
                          postprocess_type="GREEDYNMM", postprocess_match_threshold=0.5, verbose=0)
sahi = [(int(o.bbox.minx),int(o.bbox.miny),int(o.bbox.maxx),int(o.bbox.maxy),o.category.id)
        for o in s.object_prediction_list if o.category.id in VEH]
cx1, cy1, cx2, cy2 = 600, 70, 1320, 320          # far-field band around the overpass
crop_p = draw(img, plain, "PLAIN")[cy1:cy2, cx1:cx2]
crop_s = draw(img, sahi,  "SAHI")[cy1:cy2, cx1:cx2]
combo = np.vstack([cv2.resize(crop_p, (1440, 500)), cv2.resize(crop_s, (1440, 500))])
cv2.imwrite(os.path.join(OUT, "farfield_plain_vs_sahi.png"), combo)
print("saved ->", OUT)
