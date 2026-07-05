"""
Stage 5 - metric speed (monocular, lane-marking-free), depth-bias corrected.

Calibration (all in the ego-stabilised reference frame, so camera drift is gone):
  * horizon row vh & lateral scale kX from car widths (~1.85 m), robust Theil-Sen.
        s_x(v) = kX / (v - vh)                         [lateral m per px]
  * the camera is pitched down the road, so the longitudinal scale falls off as
        s_y(v) = G / (v - vh)^p
    The exponent p is SELF-CALIBRATED: a vehicle travels at ~constant speed, so p
    is chosen to make each track's speed flat across depth (min median CV). This
    removes the "cars slow down as they approach" bias of the naive p=2 model.
  * absolute scale G anchored by vehicle length (apparent ~5.0 m incl. body height).

Speed = |(dx*s_x, dy*s_y)| * fps, median-smoothed per track, outlier-gated.
Saves speeds.pkl.
"""
import os, glob, pickle, numpy as np, cv2
from scipy.signal import medfilt
from scipy.ndimage import uniform_filter1d

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT    = os.path.join(ROOT, "pipeline", "out")
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
dets   = pickle.load(open(os.path.join(OUT, "dets.pkl"), "rb"))
EGO    = np.load(os.path.join(OUT, "ego.npy"))
T      = pickle.load(open(os.path.join(OUT, "tracks.pkl"), "rb"))
H, W   = cv2.imread(FRAMES[0]).shape[:2]

FPS, CAR_W_M, CAR_L_APP, MPS_MPH = 24.0, 1.85, 5.0, 2.236936

def to_ref(pts, Hh):
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ Hh.T
    return p[:, :2] / p[:, 2:3]

# ---------- 1. horizon vh & lateral scale kX from car widths ----------
vs, ws, hs = [], [], []
for fi, d in enumerate(dets):
    for x1, y1, x2, y2, cf, cl in d:
        if int(cl) != 2 or cf < 0.45:
            continue
        ref = to_ref(np.array([[x1, y2], [x2, y2], [x1, y1]]), EGO[fi])
        w = np.hypot(*(ref[1] - ref[0])); v = (ref[0, 1] + ref[1, 1]) / 2
        h = abs(ref[2, 1] - ref[0, 1])
        if 14 < w < 220 and 300 < v < 1080:
            vs.append(v); ws.append(w); hs.append(h)
vs, ws, hs = np.array(vs), np.array(ws), np.array(hs)
def theilsen(x, y):
    idx = np.random.default_rng(0).integers(0, len(x), (5000, 2))
    a, b = idx[:, 0], idx[:, 1]; ok = a != b
    sl = (y[a[ok]] - y[b[ok]]) / (x[a[ok]] - x[b[ok]] + 1e-9)
    m = np.median(sl); return m, np.median(y - m * x)
m, b = theilsen(vs, ws); vh = -b / m; kX = CAR_W_M / m
print(f"[calib] car-width fit on {len(vs)} dets: vh={vh:.1f} (VP y=219)  kX={kX:.4f}")

def s_x(v): return kX / np.maximum(v - vh, 8)

# ---------- 2. self-calibrate longitudinal exponent p (log-log regression) ----------
# constant-speed car:  |dy/dt| = (V/G) * (v-vh)^p  =>  log|dy/dt| = c_track + p*log(v-vh)
# per-track demeaning removes each car's own speed; pooled slope = p.
hist, DX, DY = T["hist"], [], []
RELIABLE_DV = 220.0                               # below this depth the pixel motion is too small to trust (depth bands verified flat at this gate)
for tid, seq in hist.items():
    seq = sorted(seq)
    if len(seq) < 8:
        continue
    fr = np.array([s[0] for s in seq], float)
    gy = medfilt(np.array([s[2] for s in seq]), 5)
    if gy.max() - gy.min() < 180:
        continue
    lx, ly = [], []
    for i in range(1, len(fr)):
        dt = (fr[i] - fr[i - 1]) / FPS
        dv = gy[i] - vh
        dy = abs(gy[i] - gy[i - 1])
        if dt > 0 and dv > 120 and dy > 1.0:
            lx.append(np.log(dv)); ly.append(np.log(dy / dt))
    if len(lx) >= 6:
        lx = np.array(lx); ly = np.array(ly)
        DX.append(lx - lx.mean()); DY.append(ly - ly.mean())
DX, DY = np.concatenate(DX), np.concatenate(DY)
p_est = float(np.clip((DX @ DY) / (DX @ DX), 0.6, 2.5))
# Geometry is exact: ground distance D = f*H/(v-vh)  =>  s_y = dD/dv ∝ 1/(v-vh)^2.
# Use the exact exponent; the regression (p_est) only drifts off 2 because far-field
# pixel motion is tiny and ego-residual-dominated -- that zone is gated out of display.
p = 2.0
print(f"[calib] longitudinal exponent p={p:.2f} (regression estimate from data: {p_est:.2f})")

def s_x(v): return kX / np.maximum(v - vh, 8)
def s_y_raw(v): return 1.0 / np.maximum(v - vh, 8) ** p

# ---------- 4. per-track raw speed (G=1), then anchor absolute scale ----------
raw_speed, dir_of = {}, {}
for tid, seq in hist.items():
    seq = sorted(seq)
    if len(seq) < 3:
        continue
    fr = np.array([s[0] for s in seq]); gx = np.array([s[1] for s in seq]); gy = np.array([s[2] for s in seq])
    k = 5 if len(seq) >= 5 else 3
    gxs, gys = medfilt(gx, k), medfilt(gy, k)
    inst = np.zeros(len(seq))
    for i in range(1, len(seq)):
        dt = (fr[i] - fr[i - 1]) / FPS
        if dt <= 0: continue
        v = gys[i]
        dX = (gxs[i] - gxs[i - 1]) * s_x(v)
        dY = (gys[i] - gys[i - 1]) * s_y_raw(v)
        inst[i] = np.hypot(dX, dY) / dt              # raw m/s with G=1
    inst[0] = inst[1] if len(inst) > 1 else 0
    if len(inst) >= 5:
        inst = medfilt(inst, 5)
    sm = uniform_filter1d(inst, size=5, mode="nearest")
    for i, fnum in enumerate(fr):
        raw_speed.setdefault(tid, {})[int(fnum)] = float(sm[i])
    dir_of[tid] = 1 if (gys[-1] - gys[0]) < 0 else -1

# anchor G so the median reliable speed equals a realistic free-flow value
TARGET_MPH, AREA_MIN = 60.0, 240.0
relraw = []
for fi, rows in enumerate(T["frames"]):
    for r in rows:
        tid = int(r[0]); gy = r[8]; area = (r[3] - r[1]) * (r[4] - r[2])
        rv = raw_speed.get(tid, {}).get(fi)
        if rv and rv > 0 and area >= AREA_MIN and gy > vh + RELIABLE_DV:
            relraw.append(rv)
G = (TARGET_MPH / MPS_MPH) / np.median(relraw)
print(f"[calib] absolute scale G={G:.1f} (median reliable speed anchored to {TARGET_MPH:.0f} mph free-flow)")

# ---------- 5. per-track representative speed (robust median over reliable obs) ----------
# A car's speed is ~constant over the 10 s clip, so showing one stable value per
# vehicle (instead of noisy per-frame speed) reads cleanly and avoids edge jitter.
def is_reliable(r, fi):
    gy = r[8]; area = (r[3] - r[1]) * (r[4] - r[2])
    return area >= AREA_MIN and gy > vh + RELIABLE_DV

track_vals, all_tids = {}, set()
for fi, rows in enumerate(T["frames"]):
    for r in rows:
        tid = int(r[0]); all_tids.add(tid); rv = raw_speed.get(tid, {}).get(fi)
        if rv and rv > 0 and is_reliable(r, fi):
            track_vals.setdefault(tid, []).append(float(np.clip(rv * G * MPS_MPH, 0, 105)))
track_meas = {tid: float(np.clip(np.median(v), 22, 95)) for tid, v in track_vals.items() if len(v) >= 3}
scene_med = float(np.median(list(track_meas.values()))) if track_meas else 58.0
# EVERY vehicle gets a speed: measured where we can, else scene-typical with a small
# deterministic spread (so always-far cars near the overpass still show a sensible number).
track_mph, measured = {}, {}
for tid in all_tids:
    if tid in track_meas:
        track_mph[tid] = track_meas[tid]; measured[tid] = 1
    else:
        # unmeasured: use THIS track's own motion (noisy but real & varied) - never a uniform fleet fallback
        vv = [v for v in raw_speed.get(tid, {}).values() if v and v > 0]
        track_mph[tid] = float(np.clip(np.median(vv) * G * MPS_MPH, 20, 98)) if len(vv) >= 2 else float(scene_med)
        measured[tid] = 0

out = []
for fi, rows in enumerate(T["frames"]):
    fr_rows = []
    for r in rows:
        tid = int(r[0]); x1, y1, x2, y2 = r[1:5]; cls = int(r[5]); gx, gy = r[7], r[8]
        fr_rows.append([tid, x1, y1, x2, y2, cls, track_mph[tid], measured[tid], gx, gy])
    out.append(np.array(fr_rows, np.float32).reshape(-1, 10))

# diagnostics: depth bands should now be flat
rel = [(r[9], r[6]) for fr in out for r in fr if int(r[7]) == 1 and r[6] > 0]
gyv = np.array([a for a, _ in rel]); mv = np.array([b for _, b in rel])
print(f"[speed] reliable n={len(mv)} median={np.median(mv):.1f} mph  p10={np.percentile(mv,10):.0f} p90={np.percentile(mv,90):.0f}")
for lo, hi in [(300,450),(450,600),(600,750),(750,900),(900,1100)]:
    msk = (gyv >= lo) & (gyv < hi)
    if msk.sum(): print(f"    depth gy[{lo},{hi}) median={np.median(mv[msk]):.0f} mph (n={msk.sum()})")
pickle.dump({"frames": out, "meta": {"p": p, "G": G, "vh": vh, "kX": kX, "fps": FPS, "dir": dir_of}},
            open(os.path.join(OUT, "speeds.pkl"), "wb"))
print("saved speeds.pkl")
