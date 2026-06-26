"""
Stage B+C - SAHI detection (VisDrone-YOLOv8l) + tracking in the ego-motion-
stabilized coordinate frame. Caches detections and tracks for fast iteration.
"""
import os, glob, pickle, numpy as np, cv2, torch
from scipy.optimize import linear_sum_assignment
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
OUT    = os.path.join(ROOT, "pipeline", "out")
HOMS   = np.load(os.path.join(OUT, "homs.npy"))
VEH    = {2, 3, 4, 5, 6, 7, 8, 9}                 # VisDrone vehicle classes (exclude pedestrian/people)
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# ---------- detector ----------
wpath = hf_hub_download("mshamrai/yolov8l-visdrone", "best.pt")
det_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics", model=YOLO(wpath),
    confidence_threshold=0.20, device=device)

def detect(path):
    res = get_sliced_prediction(
        path, det_model, slice_height=384, slice_width=384,
        overlap_height_ratio=0.25, overlap_width_ratio=0.25,
        perform_standard_pred=True, postprocess_type="NMM",
        postprocess_match_threshold=0.5, verbose=0)
    out = []
    for o in res.object_prediction_list:
        if o.category.id not in VEH:
            continue
        b = o.bbox
        out.append([b.minx, b.miny, b.maxx, b.maxy, o.score.value, o.category.id])
    return np.array(out, dtype=np.float32).reshape(-1, 6)

def warp_pt(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])

# ---------- compact Kalman-SORT in stabilized coords (contact point) ----------
class Track:
    _next = 1
    def __init__(self, sx, sy, cls):
        self.id = Track._next; Track._next += 1
        # state [x, y, vx, vy]
        self.x = np.array([sx, sy, 0, 0], dtype=np.float64)
        self.P = np.diag([10, 10, 100, 100]).astype(np.float64)
        self.cls = cls; self.hits = 1; self.age = 0; self.time_since = 0
    def predict(self):
        F = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], float)
        self.x = F @ self.x
        Q = np.diag([1,1,4,4]).astype(float)
        self.P = F @ self.P @ F.T + Q
        self.age += 1; self.time_since += 1
        return self.x[:2]
    def update(self, sx, sy):
        H = np.array([[1,0,0,0],[0,1,0,0]], float)
        R = np.diag([9, 9]).astype(float)
        z = np.array([sx, sy], float)
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        self.hits += 1; self.time_since = 0

def track_frames():
    tracks = []
    GATE = 55.0            # max stabilized-pixel jump for association
    MAX_AGE = 8; MIN_HITS = 3
    per_frame = []
    for fi, path in enumerate(FRAMES):
        dets = detect(path)
        H = HOMS[fi]
        # stabilized contact points (bottom-center)
        contacts = []
        for d in dets:
            cx = (d[0] + d[2]) / 2.0; cy = d[3]
            sx, sy = warp_pt(H, cx, cy)
            contacts.append((sx, sy))
        preds = [t.predict() for t in tracks]
        assigned_d = set(); assigned_t = set()
        if tracks and len(dets):
            cost = np.zeros((len(tracks), len(dets)))
            for ti, p in enumerate(preds):
                for di, (sx, sy) in enumerate(contacts):
                    cost[ti, di] = np.hypot(p[0]-sx, p[1]-sy)
            ri, ci = linear_sum_assignment(cost)
            for t_i, d_i in zip(ri, ci):
                if cost[t_i, d_i] <= GATE:
                    tracks[t_i].update(*contacts[d_i])
                    assigned_t.add(t_i); assigned_d.add(d_i)
        # new tracks
        for di in range(len(dets)):
            if di not in assigned_d:
                tracks.append(Track(*contacts[di], int(dets[di][5])))
        # build per-frame record (match dets back to track ids)
        rec = []
        # re-associate: nearest track to each det within gate (for drawing original boxes)
        for di, d in enumerate(dets):
            sx, sy = contacts[di]
            best = None; bestc = GATE
            for t in tracks:
                c = np.hypot(t.x[0]-sx, t.x[1]-sy)
                if c < bestc:
                    bestc = c; best = t
            tid = best.id if best else -1
            rec.append([tid, d[0], d[1], d[2], d[3], d[4], d[5], sx, sy])
        per_frame.append(np.array(rec, dtype=np.float64).reshape(-1, 9))
        # cull dead tracks
        tracks = [t for t in tracks if t.time_since <= MAX_AGE]
        if fi % 30 == 0:
            print(f"frame {fi:3d}: {len(dets):3d} dets, {len(tracks):3d} live tracks")
    return per_frame

if __name__ == "__main__":
    pf = track_frames()
    with open(os.path.join(OUT, "tracks.pkl"), "wb") as f:
        pickle.dump(pf, f)
    allids = set()
    for r in pf:
        for row in r:
            if row[0] > 0: allids.add(int(row[0]))
    print(f"\nsaved tracks.pkl | frames={len(pf)} | unique track ids={len(allids)} | "
          f"avg dets/frame={np.mean([len(r) for r in pf]):.1f}")
