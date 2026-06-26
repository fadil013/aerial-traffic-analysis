"""
Stage D - Automatic metric calibration + robust speed estimation.
Every moving 'car' is a known-size ruler (4.5 x 1.8 m), orientation-corrected
by its own travel direction, giving a smooth meters-per-pixel field over the
stabilized plane. Trajectories are median-filtered, impossible jumps clipped,
and speed labels gated to vehicles big enough to measure reliably.
"""
import os, pickle, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "pipeline", "out")
FPS  = 300.0 / 17.0
CAR_L, CAR_W = 4.5, 1.8
SCALE = 1.0                      # global tuner (after lane-width validation)
MAX_MS = 26.0                    # clip per-frame jumps above ~94 km/h
CAP_KMH = 95.0                   # display cap
AREA_MIN = 260.0                 # min bbox area (orig px) to trust a speed

homs = np.load(os.path.join(OUT, "homs.npy"))
per_frame = pickle.load(open(os.path.join(OUT, "tracks2.pkl"), "rb"))

tracks = {}
for fi, rows in enumerate(per_frame):
    for r in rows.reshape(-1, 9):
        tid = int(r[0])
        if tid <= 0:
            continue
        tracks.setdefault(tid, []).append(
            dict(f=fi, x1=r[1], y1=r[2], x2=r[3], y2=r[4],
                 conf=r[5], cls=int(r[6]), sx=r[7], sy=r[8]))
for t in tracks.values():
    t.sort(key=lambda d: d["f"])

def medfilt(a, k=5):
    n = len(a)
    if n < 3:
        return a.copy()
    k = min(k, n if n % 2 else n - 1);  k = max(3, k | 1)
    pad = k // 2
    ap = np.pad(a, (pad, pad), mode="edge")
    return np.array([np.median(ap[i:i+k]) for i in range(n)])

def movavg(a, k=5):
    n = len(a)
    if n < 3:
        return a.copy()
    k = min(k, n | 1); pad = k // 2
    ap = np.pad(a, (pad, pad), mode="edge")
    return np.convolve(ap, np.ones(k)/k, mode="valid")

def warp_box_wh(H, x1, y1, x2, y2):
    pts = np.array([[x1,y1,1],[x2,y1,1],[x2,y2,1],[x1,y2,1]], float).T
    p = H @ pts; p = p[:2] / p[2]
    return p[0].max()-p[0].min(), p[1].max()-p[1].min()

# ---- robust velocities (median-filter then smooth) ----
for tid, t in tracks.items():
    sx = movavg(medfilt(np.array([d["sx"] for d in t])))
    sy = movavg(medfilt(np.array([d["sy"] for d in t])))
    for i, d in enumerate(t):
        d["ssx"], d["ssy"] = sx[i], sy[i]
    if len(t) < 2:
        vx = vy = np.zeros(len(t))
    else:
        vx, vy = np.gradient(sx), np.gradient(sy)
    for i, d in enumerate(t):
        d["vx"], d["vy"] = vx[i], vy[i]
        d["spd_px"] = float(np.hypot(vx[i], vy[i]))
        d["area"] = (d["x2"]-d["x1"]) * (d["y2"]-d["y1"])

# ---- meters-per-pixel samples from moving cars ----
samples = []
for tid, t in tracks.items():
    if len(t) < 6:
        continue
    for d in t:
        if d["cls"] != 3 or d["spd_px"] < 1.0:
            continue
        th = np.arctan2(d["vy"], d["vx"])
        We = CAR_L*abs(np.cos(th)) + CAR_W*abs(np.sin(th))
        He = CAR_L*abs(np.sin(th)) + CAR_W*abs(np.cos(th))
        w0, h0 = warp_box_wh(homs[d["f"]], d["x1"], d["y1"], d["x2"], d["y2"])
        if w0 < 4 or h0 < 4:
            continue
        ppm = 0.5*(w0/We + h0/He)
        if ppm > 0:
            samples.append((d["ssx"], d["ssy"], 1.0/ppm))
samples = np.array(samples)

X = np.column_stack([np.ones(len(samples)), samples[:,0], samples[:,1]])
yv = samples[:,2]
coef = np.linalg.lstsq(X, yv, rcond=None)[0]
for _ in range(3):
    res = np.abs(X @ coef - yv)
    keep = res < np.percentile(res, 80)
    coef = np.linalg.lstsq(X[keep], yv[keep], rcond=None)[0]
print(f"calibration samples={len(samples)}  m/px = {coef[0]:.4f} + {coef[1]:.2e}x + {coef[2]:.3e}y")

def mpp(sx, sy):
    sy = min(max(sy, 120.0), 760.0)
    return float(np.clip((coef[0] + coef[1]*sx + coef[2]*sy) * SCALE, 0.03, 0.8))

# ---- per-track speed (km/h), clipped + gated ----
speeds = {}
for tid, t in tracks.items():
    kmh = []
    for d in t:
        ms = min(d["spd_px"] * mpp(d["ssx"], d["ssy"]) * FPS, MAX_MS)
        kmh.append(ms * 3.6)
    kmh = movavg(np.array(kmh), 7)
    med_area = np.median([d["area"] for d in t])
    reliable = (med_area >= AREA_MIN) and (len(t) >= 6)
    for i, d in enumerate(t):
        d["kmh"] = float(min(kmh[i], CAP_KMH))
        d["reliable"] = bool(reliable)
    moving = [k for k in kmh if k > 5]
    speeds[tid] = dict(med=float(np.median(moving)) if len(moving) >= 3 else 0.0,
                       n=len(t), reliable=reliable, area=float(med_area))

# ---- render payload: [id,x1,y1,x2,y2,cls,kmh,reliable] ----
render = []
for fi, rows in enumerate(per_frame):
    out = []
    for r in rows.reshape(-1, 9):
        tid = int(r[0]); kmh = 0.0; rel = 0
        if tid in tracks:
            for d in tracks[tid]:
                if d["f"] == fi:
                    kmh = d["kmh"]; rel = 1 if d["reliable"] else 0; break
        out.append([tid, r[1], r[2], r[3], r[4], int(r[6]), kmh, rel])
    render.append(np.array(out, float).reshape(-1, 8))

pickle.dump(dict(render=render, speeds=speeds, coef=coef, fps=FPS,
                 mpp_coef=coef, scale=SCALE),
            open(os.path.join(OUT, "speeds.pkl"), "wb"))

rel = np.array([s["med"] for s in speeds.values()
                if s["reliable"] and s["med"] > 5])
print(f"\nreliable moving vehicles: {len(rel)}")
if len(rel):
    print(f"km/h  median={np.median(rel):.1f}  mean={rel.mean():.1f}  "
          f"p15={np.percentile(rel,15):.1f}  p85={np.percentile(rel,85):.1f}  max={rel.max():.1f}")
    for lo,hi in [(0,20),(20,40),(40,60),(60,80),(80,110)]:
        print(f"  {lo:3d}-{hi:3d}: {int(((rel>=lo)&(rel<hi)).sum())}")
