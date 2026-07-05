"""
Stage 4 - tracking. Kalman constant-velocity SORT in EGO-STABILISED coordinates
(detection ground points mapped to the reference frame via ego.npy, so camera
drift never enters association or speed).

Association combines ego-stabilised ground-point distance with image-space box
IoU, so large near-field cars entering at the frame edge (where the ground point
jumps as the box un-clamps) stay locked. Detections whose box touches the bottom
edge are excluded from the speed history (their ground point is unreliable).
Track buffer bridges the centre-pole occlusion.

Outputs tracks.pkl:
  frames: per-frame [id, x1, y1, x2, y2, cls, conf, gx_ref, gy_ref]  (boxes ORIG)
  hist:   id -> [(frame, gx_ref, gy_ref)]   (clean ground points for speed)
"""
import os, glob, pickle, numpy as np
from scipy.optimize import linear_sum_assignment

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT    = os.path.join(ROOT, "pipeline", "out")
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
dets   = pickle.load(open(os.path.join(OUT, "dets.pkl"), "rb"))
EGO    = np.load(os.path.join(OUT, "ego.npy"))
import cv2
FH, FW = cv2.imread(FRAMES[0]).shape[:2]

GATE, MAX_AGE, MIN_HITS = 110.0, 18, 2

def to_ref(pts, Hh):
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ Hh.T
    return p[:, :2] / p[:, 2:3]

def iou_mat(A, B):
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    x11, y11, x12, y12 = [A[:, i][:, None] for i in range(4)]
    x21, y21, x22, y22 = [B[:, i][None, :] for i in range(4)]
    iw = np.clip(np.minimum(x12, x22) - np.maximum(x11, x21), 0, None)
    ih = np.clip(np.minimum(y12, y22) - np.maximum(y11, y21), 0, None)
    inter = iw * ih
    a1 = (x12 - x11) * (y12 - y11); a2 = (x22 - x21) * (y22 - y21)
    return inter / (a1 + a2 - inter + 1e-9)

class Track:
    _n = 0
    def __init__(self, gp, box, cls, conf, edge):
        Track._n += 1; self.id = Track._n
        self.x = np.array([gp[0], gp[1], 0, 0], np.float64)
        self.P = np.diag([10, 10, 1e4, 1e4]).astype(np.float64)
        self.box, self.conf, self.edge = box, conf, edge
        self.cls_votes = {cls: 1}
        self.hits = 1; self.since = 0
    @property
    def cls(self): return max(self.cls_votes, key=self.cls_votes.get)
    def predict(self):
        F = np.eye(4); F[0, 2] = F[1, 3] = 1.0
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.diag([1, 1, 25, 25])
        self.since += 1
    def update(self, gp, box, cls, conf, edge):
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float64)
        R = np.diag([9, 9]).astype(np.float64)
        y = np.array(gp) - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        self.box, self.conf, self.edge = box, conf, edge
        self.cls_votes[cls] = self.cls_votes.get(cls, 0) + 1
        self.hits += 1; self.since = 0

tracks, out, hist = [], [], {}
for fi in range(len(dets)):
    d = dets[fi]
    edge = (d[:, 3] >= FH - 3) if len(d) else np.zeros(0, bool)
    if len(d):
        gp_ref = to_ref(np.stack([(d[:, 0] + d[:, 2]) / 2, d[:, 3]], 1), EGO[fi])
    else:
        gp_ref = np.zeros((0, 2))
    for t in tracks:
        t.predict()

    if tracks and len(d):
        pred = np.array([t.x[:2] for t in tracks])
        dist = np.linalg.norm(pred[:, None, :] - gp_ref[None, :, :], axis=2)
        iou = iou_mat(np.array([t.box for t in tracks]), d[:, :4])
        allowed = (dist < GATE) | (iou > 0.15)
        cost = dist - 300.0 * iou
        cost[~allowed] = 1e6
        ri, ci = linear_sum_assignment(cost)
        ad = set()
        for r, c in zip(ri, ci):
            if allowed[r, c]:
                tracks[r].update(gp_ref[c], d[c, :4], int(d[c, 5]), float(d[c, 4]), bool(edge[c]))
                ad.add(c)
        un = [j for j in range(len(d)) if j not in ad]
    else:
        un = list(range(len(d)))
    for j in un:
        tracks.append(Track(gp_ref[j], d[j, :4], int(d[j, 5]), float(d[j, 4]), bool(edge[j])))

    alive, rows = [], []
    for t in tracks:
        if t.since == 0 and not t.edge:
            hist.setdefault(t.id, []).append((fi, float(t.x[0]), float(t.x[1])))
        if t.since <= MAX_AGE:
            alive.append(t)
        if t.since == 0 and (t.hits >= MIN_HITS or t.conf >= 0.40):
            x1, y1, x2, y2 = t.box
            rows.append([t.id, x1, y1, x2, y2, t.cls, t.conf, t.x[0], t.x[1]])
    tracks = alive
    out.append(np.array(rows, np.float32).reshape(-1, 9))

pickle.dump({"frames": out, "hist": hist}, open(os.path.join(OUT, "tracks.pkl"), "wb"))
ids = len({int(r[0]) for rows in out for r in rows})
print(f"[track] frames={len(out)}  confirmed IDs={ids}  saved tracks.pkl")
