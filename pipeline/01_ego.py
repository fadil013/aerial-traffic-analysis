"""
Stage 1 - ego-motion, STABILISED + SMOOTHED (locks the road plane, kills micro-wobble).

Every frame is mapped back to frame 0 with an ORB+RANSAC homography (direct match,
no drift accumulation). Two things make the stabilised road *smooth* instead of vibrating:

  * ROAD-PLANE FEATURE MASK - ORB features are taken only from the road band; sky,
    trees, the overpass, the near-field and the centre-pole strip are excluded, so
    parallax from off-ground structures can't tug the alignment frame-to-frame.
  * QC + CORNER-TRAJECTORY SMOOTHING - each raw H is quality-checked (inlier ratio,
    reprojection RMS, frame-to-frame corner jump); egregious frames are interpolated
    from good neighbours; then the four warped frame-corners are smoothed over time
    (Savitzky-Golay) and each final H is rebuilt from original -> smoothed corners.
    This removes the high-frequency estimation noise while keeping the true slow drift.

Outputs:
  ego_raw.npy            (N,3,3)  raw per-frame homographies (reference / metric audit)
  ego.npy                (N,3,3)  QC-gated + smoothed homographies (used by tracking/speed/render)
  stabilization_qc.csv            per-frame inliers, inlier_ratio, reproj_rms, corner_disp, ftf_jump, gated
"""
import os, glob, time, csv, cv2, numpy as np
from scipy.signal import savgol_filter

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
OUT    = os.path.join(ROOT, "pipeline", "out"); os.makedirs(OUT, exist_ok=True)
FH, FW = cv2.imread(FRAMES[0]).shape[:2]
N      = len(FRAMES); POLE_X = 953
SMOOTH_WIN = 25                                  # corner-trajectory smoothing window (odd)

# ---- static road-plane mask: keep road band, drop sky/trees/overpass, near-field, centre-pole ----
MASK = np.zeros((FH, FW), np.uint8)
MASK[int(0.30 * FH):int(0.92 * FH), :] = 255
MASK[:, int(POLE_X - 36):int(POLE_X + 36)] = 0

orb = cv2.ORB_create(6000)
bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
g0  = cv2.cvtColor(cv2.imread(FRAMES[0]), cv2.COLOR_BGR2GRAY)
k0, d0 = orb.detectAndCompute(g0, MASK)

corners = np.array([[0, 0], [FW, 0], [FW, FH], [0, FH]], np.float32)
def warp_corners(H): return cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H).reshape(4, 2)

Hraw = np.zeros((N, 3, 3)); Hraw[0] = np.eye(3)
inl_ratio = np.ones(N); rms = np.zeros(N); ninl = np.zeros(N, int)
t0 = time.time()
for i in range(1, N):
    g = cv2.cvtColor(cv2.imread(FRAMES[i]), cv2.COLOR_BGR2GRAY)
    k, d = orb.detectAndCompute(g, MASK)
    if d is None or len(d) < 20:
        Hraw[i] = Hraw[i - 1]; inl_ratio[i] = 0.0; continue
    m = sorted(bf.match(d, d0), key=lambda x: x.distance)[:1400]
    src = np.float32([k[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)   # frame_i
    dst = np.float32([k0[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)  # ref
    Hi, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if Hi is None:
        Hraw[i] = Hraw[i - 1]; inl_ratio[i] = 0.0; continue
    Hraw[i] = Hi
    inl = inl.ravel().astype(bool); ninl[i] = int(inl.sum()); inl_ratio[i] = ninl[i] / max(1, len(m))
    if ninl[i] >= 4:
        proj = cv2.perspectiveTransform(src[inl], Hi)
        rms[i] = float(np.sqrt(np.mean(np.sum((proj - dst[inl]) ** 2, axis=2))))
    else:
        rms[i] = 9.9
    if i % 40 == 0:
        print(f"  {i:3d}/{N}  inliers={ninl[i]}  ratio={inl_ratio[i]:.2f}  rms={rms[i]:.2f}")
np.save(os.path.join(OUT, "ego_raw.npy"), Hraw)

# ---- QC: corner trajectories, frame-to-frame jump, gating ----
dstc = np.array([warp_corners(Hraw[i]) for i in range(N)])                 # (N,4,2)
ftf = np.zeros(N)
for i in range(1, N): ftf[i] = float(np.max(np.linalg.norm(dstc[i] - dstc[i - 1], axis=1)))
gated = (inl_ratio < 0.18) | (rms > 4.0) | (ftf > 8.0); gated[0] = False    # only egregious frames
good = ~gated; idx = np.arange(N)
dstc_fix = dstc.copy()
for c in range(4):
    for xy in range(2):
        dstc_fix[:, c, xy] = np.interp(idx, idx[good], dstc[good, c, xy])   # bridge bad frames

# ---- corner-trajectory smoothing (removes high-freq jitter, keeps slow drift) ----
win = SMOOTH_WIN if N >= SMOOTH_WIN else (N // 2 * 2 - 1)
dstc_sm = savgol_filter(dstc_fix.reshape(N, 8), win, 2, axis=0).reshape(N, 4, 2)
Hsm = np.zeros((N, 3, 3))
for i in range(N):
    Hsm[i] = cv2.getPerspectiveTransform(corners, dstc_sm[i].astype(np.float32))
np.save(os.path.join(OUT, "ego.npy"), Hsm)

# ---- QC csv + jitter report (raw vs smoothed frame-to-frame corner jump) ----
dstc2 = np.array([warp_corners(Hsm[i]) for i in range(N)])
ftf_sm = np.zeros(N)
for i in range(1, N): ftf_sm[i] = float(np.max(np.linalg.norm(dstc2[i] - dstc2[i - 1], axis=1)))
with open(os.path.join(OUT, "stabilization_qc.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["frame", "inliers", "inlier_ratio", "reproj_rms", "corner_disp", "ftf_jump_raw", "ftf_jump_smoothed", "gated"])
    for i in range(N):
        w.writerow([i, ninl[i], f"{inl_ratio[i]:.3f}", f"{rms[i]:.3f}",
                    f"{float(np.max(np.linalg.norm(dstc[i] - corners, axis=1))):.2f}",
                    f"{ftf[i]:.3f}", f"{ftf_sm[i]:.3f}", int(gated[i])])
print(f"[ego] saved ego_raw.npy + ego.npy {Hsm.shape}  in {time.time()-t0:.1f}s  (gated {int(gated.sum())} frames)")
print(f"[ego] frame-to-frame corner jump  RAW: median={np.median(ftf[1:]):.2f} p95={np.percentile(ftf[1:],95):.2f} max={ftf[1:].max():.2f} px")
print(f"[ego]                        SMOOTHED: median={np.median(ftf_sm[1:]):.2f} p95={np.percentile(ftf_sm[1:],95):.2f} max={ftf_sm[1:].max():.2f} px")
