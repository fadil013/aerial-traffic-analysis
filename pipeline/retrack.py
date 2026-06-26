"""
Clean re-tracking from cached detections (no SAHI re-run needed).
Proper Kalman-SORT in the ego-motion-stabilized frame with gap bridging
(coasting through missed detections) and correct per-detection ID assignment.
Output: tracks2.pkl  (same row format: [id,x1,y1,x2,y2,conf,cls,sx,sy])
"""
import os, pickle, numpy as np
from scipy.optimize import linear_sum_assignment

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline", "out")
per_frame = pickle.load(open(os.path.join(OUT, "tracks.pkl"), "rb"))

GATE = 34.0          # max stabilized-pixel association distance (tighter = fewer teleports)
MAX_AGE = 12         # frames a track may coast unmatched before deletion
MIN_HITS = 4         # min detections for an ID to be considered stable

F = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], float)
Q = np.diag([1,1,4,4]).astype(float)
Hm = np.array([[1,0,0,0],[0,1,0,0]], float)
R = np.diag([9,9]).astype(float)

class Track:
    def __init__(self, nid, x, y, cls):
        self.id = nid; self.cls = cls
        self.x = np.array([x, y, 0, 0], float)
        self.P = np.diag([10,10,1e3,1e3]).astype(float)
        self.hits = 1; self.miss = 0
    def predict(self):
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.miss += 1
        return self.x[:2]
    def update(self, z):
        y = z - Hm @ self.x
        S = Hm @ self.P @ Hm.T + R
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ Hm) @ self.P
        self.hits += 1; self.miss = 0

tracks, nid = [], 1
out_frames, hitcount = [], {}
for fi, rows in enumerate(per_frame):
    dets = rows.reshape(-1, 9)
    preds = np.array([t.predict() for t in tracks]) if tracks else np.empty((0, 2))
    assign = {}
    if len(tracks) and len(dets):
        C = np.zeros((len(tracks), len(dets)))
        for ti, p in enumerate(preds):
            C[ti] = np.hypot(dets[:, 7] - p[0], dets[:, 8] - p[1])
        ri, ci = linear_sum_assignment(C)
        for t_i, d_i in zip(ri, ci):
            if C[t_i, d_i] <= GATE:
                tracks[t_i].update(dets[d_i, 7:9]); assign[d_i] = tracks[t_i]
    for d_i in range(len(dets)):
        if d_i not in assign:
            t = Track(nid, dets[d_i, 7], dets[d_i, 8], int(dets[d_i, 6])); nid += 1
            tracks.append(t); assign[d_i] = t
    outrows = []
    for d_i, r in enumerate(dets):
        t = assign[d_i]
        outrows.append([t.id, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]])
        hitcount[t.id] = hitcount.get(t.id, 0) + 1
    out_frames.append(np.array(outrows, float).reshape(-1, 9))
    tracks = [t for t in tracks if t.miss <= MAX_AGE]

# demote unstable (short) ids to -1
stable = {i for i, c in hitcount.items() if c >= MIN_HITS}
for r in out_frames:
    for row in r:
        if int(row[0]) not in stable:
            row[0] = -1

pickle.dump(out_frames, open(os.path.join(OUT, "tracks2.pkl"), "wb"))
print(f"frames={len(out_frames)}  total ids={nid-1}  stable ids(>= {MIN_HITS} hits)={len(stable)}")
print(f"avg dets/frame={np.mean([len(r) for r in out_frames]):.1f}")
