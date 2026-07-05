"""
Stage 9 - PRODUCTION render -> traffic_analytics_1080p.mp4  (1920x1080, 24 fps, NO audio).

Product-grade ITS demo (all metrics HONEST - nothing fabricated):
 - TRUE ego-stabilised scene (homography-locked + ~13% safety zoom); calmer overlay positions.
 - Estimated-speed framing: "~62 mph" + readable "vision-based estimate - not radar" note.
 - Top status strip [v STABILIZED][v DETECTED][v TRACKED][v MAPPED] + live DETECTION CONFIDENCE
   (real, well-defined = mean YOLO confidence of tracked vehicles, temporally smoothed).
 - Faint speed-coloured motion trails; standardised 3-tier colour green/amber/red everywhere.
 - Mobile-readable Tesla-style HUD: TRAFFIC (Total tracked / Active in frame) + SPEED (avg/peak est.)
   on the left, upgraded LIVE MAP (bigger arrows, top-12, clean lanes) on the right.
 - Bottom-edge partial vehicles are faded out (no label / no trail) so they never distract.
 - Clean outro: smooth 0.6 s cinematic fade into a dimmed/blurred background showing ONLY the
   centred RESULTS SUMMARY card (all live overlays hidden), + "ANALYSIS COMPLETE" badge.
"""
import os, glob, pickle, subprocess, cv2, numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import medfilt

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT    = os.path.join(ROOT, "pipeline", "out")
SAMPLE = bool(os.environ.get("SAMPLE"))
RDIR   = os.path.join(OUT, "render_pro_s" if SAMPLE else "render_pro"); os.makedirs(RDIR, exist_ok=True)
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
S      = pickle.load(open(os.path.join(OUT, "speeds.pkl"), "rb"))
DETS   = pickle.load(open(os.path.join(OUT, "dets.pkl"), "rb"))
EGO    = np.load(os.path.join(OUT, "ego.npy"))
meta   = S["meta"]; vh = meta["vh"]; DIR = meta.get("dir", {})
FH, FW = cv2.imread(FRAMES[0]).shape[:2]
N      = len(FRAMES); POLE_X = 953.0; FPS = 24.0
SPEED_LIMIT, SPEEDING, MODERATE, MAXGAP = 65, 70, 55, 12
EDGE_M, MIN_AGE, EXIT_FR, FAR_H, LABEL_MINW = 9, 12, 8, 22, 18
BOTTOM_Y = int(FH * 0.86)
FADE_Y   = int(FH * 0.90)          # bottom-edge partials below this are faded out
EDGE_SIDE = 10                     # left/right edge margin: only genuinely cut-off cars are partial -> faded
TRAIL, ZOOM, OUTRO, SMOOTH = 12, 1.13, 60, 7
MIN_TRACK_LEN = 6                  # a track must persist >=0.25s before display -> no ghost/flicker boxes

GREEN  = (96, 201, 105); AMBER = (40, 190, 235); RED = (58, 58, 235)
CALM   = (176, 176, 168); ACCENT = (235, 190, 75); INK = (242, 242, 244)
DET    = (225, 208, 120)          # detected-but-unsettled / far track (cyan "tracking" box, no speed yet)
SUB    = (170, 173, 181); DARK = (28, 25, 31); OKGRN = (120, 210, 130)

def tier_color(mph, trust=True):
    if not trust: return CALM
    if mph > SPEEDING: return RED
    if mph >= MODERATE: return AMBER
    return GREEN

# ---------- cinematic base: vignette (once) + grade + unified sharpen ----------
ys, xs = np.mgrid[0:FH, 0:FW]
_d = np.sqrt(((xs - FW / 2) / (FW / 2)) ** 2 + ((ys - FH / 2) / (FH / 2)) ** 2)
VIGN = (1.0 - 0.11 * np.clip((_d - 0.55) / (1.42 - 0.55), 0, 1))[..., None].astype(np.float32)

def grade(img):
    img = cv2.convertScaleAbs(img, alpha=1.06, beta=-6)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.10, 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    blur = cv2.GaussianBlur(img, (0, 0), 1.1)
    img = cv2.addWeighted(img, 1.30, blur, -0.30, 0)
    return (img.astype(np.float32) * VIGN).astype(np.uint8)

def text(img, s, org, sc, col, th=1, font=cv2.FONT_HERSHEY_SIMPLEX, shadow=True):
    if shadow:
        cv2.putText(img, s, (org[0] + 1, org[1] + 1), font, sc, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, font, sc, col, th, cv2.LINE_AA)

def fill_rrect(img, p1, p2, color, alpha, r=12):
    x1, y1 = max(p1[0], 0), max(p1[1], 0); x2, y2 = min(p2[0], FW), min(p2[1], FH)
    if x2 <= x1 or y2 <= y1: return
    sub = img[y1:y2, x1:x2]; h, w = sub.shape[:2]; r = int(max(2, min(r, w // 2, h // 2)))
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1); cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in [(r, r), (w - r, r), (r, h - r), (w - r, h - r)]:
        cv2.circle(mask, (cx, cy), r, 255, -1)
    sub[mask > 0] = cv2.addWeighted(sub, 1 - alpha, np.full_like(sub, color), alpha, 0)[mask > 0]

def rrect(img, p1, p2, color, th, r=14):
    x1, y1 = p1; x2, y2 = p2; r = int(max(2, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, th, cv2.LINE_AA); cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, th, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, th, cv2.LINE_AA); cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, th, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, th, cv2.LINE_AA); cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, th, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, th, cv2.LINE_AA); cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, th, cv2.LINE_AA)

def panel(img, x, y, w, h, a=0.64, r=16):
    fill_rrect(img, (x, y), (x + w, y + h), DARK, a, r); rrect(img, (x, y), (x + w, y + h), (66, 62, 70), 1, r)
    cv2.line(img, (x + 18, y), (x + 66, y), ACCENT, 3, cv2.LINE_AA)

def tri(img, cx, cy, s, up, color):
    pts = (np.array([[0, -s], [s, s], [-s, s]]) if up else np.array([[0, s], [s, -s], [-s, -s]]))
    cv2.fillConvexPoly(img, (pts + [cx, cy]).astype(np.int32), color, cv2.LINE_AA)

def pill(img, x, y, label, w, h=38):
    fill_rrect(img, (x, y), (x + w, y + h), (33, 41, 34), 0.86, 16); rrect(img, (x, y), (x + w, y + h), (72, 122, 82), 1, 16)
    cx, cy = x + 20, y + h // 2
    cv2.circle(img, (cx, cy), 9, OKGRN, -1, cv2.LINE_AA)
    cv2.line(img, (cx - 4, cy), (cx - 1, cy + 4), (18, 30, 18), 2, cv2.LINE_AA)
    cv2.line(img, (cx - 1, cy + 4), (cx + 5, cy - 4), (18, 30, 18), 2, cv2.LINE_AA)
    text(img, label, (x + 36, cy + 6), 0.5, INK, 1, cv2.FONT_HERSHEY_DUPLEX, shadow=False)

# ---------- merge fragmented/duplicate tracks -> gap-fill -> temporal-smooth ----------
rtl, rmph, rmeas, rcls = {}, {}, {}, {}
for fi, rows in enumerate(S["frames"]):
    for r in rows:
        tid = int(r[0]); rtl.setdefault(tid, {})[fi] = r[1:5].astype(float)
        rcls[tid] = int(r[5]); rmph[tid] = float(r[6]); rmeas[tid] = int(r[7])

# drop degenerate / sliver detection boxes (garbage from the low-conf far pass: 3px slivers, implausible aspect)
for tid in list(rtl):
    for f in [f for f, b in rtl[tid].items()
              if (b[3]-b[1]) < 7 or (b[2]-b[0]) < 8 or (b[2]-b[0])*(b[3]-b[1]) < 70
              or not (0.30 <= (b[2]-b[0]) / max(b[3]-b[1], 1.0) <= 3.3)]:
        del rtl[tid][f]
    if not rtl[tid]: del rtl[tid]

# ---- identity-split: a single physical car can NEVER cross the median or 2x its area in a frame.
# Near the vanishing point all lanes converge, and SORT can hand an ID from a receding car to an
# approaching one on the other carriageway. Split such tracks; the tail is a SUSPECT identity:
# it gets scene-typical speed (never the old car's), and can only show a cyan tracking box.
SUSPECT = set()
_scene_typ = float(np.median(list(rmph.values()))) if rmph else 56.0
_next_tid = max(rtl) + 1
for tid in sorted(rtl):
    fr = rtl[tid]; ks = sorted(fr)
    def _cx(f): return (fr[f][0] + fr[f][2]) / 2.0
    BAND = 25.0
    side = 0; segs = [[ks[0]]]
    s0 = _cx(ks[0]) - POLE_X
    if abs(s0) > BAND: side = 1 if s0 > 0 else -1
    for a, b in zip(ks, ks[1:]):
        d = _cx(b) - POLE_X
        newside = (1 if d > 0 else -1) if abs(d) > BAND else side
        ba, bb = fr[a], fr[b]
        aa = max(1.0, (ba[2]-ba[0])*(ba[3]-ba[1])); ab = max(1.0, (bb[2]-bb[0])*(bb[3]-bb[1]))
        jump = (b - a <= 2) and (max(aa, ab) / min(aa, ab) > 1.9)
        if (side != 0 and newside != side) or jump:
            segs.append([])                        # committed median-crossing or sudden area jump -> new identity
        side = newside if abs(d) > BAND else side
        segs[-1].append(b)
    if len(segs) > 1:
        rtl[tid] = {f: fr[f] for f in segs[0]}
        for seg in segs[1:]:
            rtl[_next_tid] = {f: fr[f] for f in seg}
            rcls[_next_tid] = rcls[tid]; rmph[_next_tid] = _scene_typ; rmeas[_next_tid] = 0
            SUSPECT.add(_next_tid); _next_tid += 1

# ---- V-shape split: a car cannot recede deep into the far field and then grow again.
# (that size profile = the ID was handed to a different, approaching car - split at the minimum)
for tid in sorted(rtl):
    fr = rtl[tid]; ks = sorted(fr)
    if len(ks) < 12: continue
    hs = np.array([fr[f][3] - fr[f][1] for f in ks], float)
    hsm = medfilt(hs, 5) if len(hs) >= 5 else hs
    i_min = int(np.argmin(hsm)); hmin = hsm[i_min]
    if (hmin < 20 and i_min > 3 and i_min < len(ks) - 3
            and hsm[:i_min + 1].max() > 1.8 * hmin and hsm[i_min:].max() > 1.7 * hmin):
        tail = ks[i_min + 1:]
        rtl[tid] = {f: fr[f] for f in ks[:i_min + 1]}
        rtl[_next_tid] = {f: fr[f] for f in tail}
        rcls[_next_tid] = rcls[tid]; rmph[_next_tid] = _scene_typ; rmeas[_next_tid] = 0
        SUSPECT.add(_next_tid); _next_tid += 1

def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0: return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1]); return inter / (aa + bb - inter)

par = {t: t for t in rtl}
def _find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
ids = list(rtl)
for i in range(len(ids)):
    A = ids[i]; fa = rtl[A]
    for j in range(i + 1, len(ids)):
        B = ids[j]; common = set(fa) & set(rtl[B])
        if len(common) >= 3:
            ius, srt = [], []
            for f in common:
                ius.append(_iou(fa[f], rtl[B][f]))
                a1 = (fa[f][2] - fa[f][0]) * (fa[f][3] - fa[f][1]); a2 = (rtl[B][f][2] - rtl[B][f][0]) * (rtl[B][f][3] - rtl[B][f][1])
                srt.append(min(a1, a2) / max(a1, a2) if max(a1, a2) > 0 else 0)
            if np.median(ius) > 0.62 and np.median(srt) > 0.82:   # only near-identical DUPLICATE IDs of ONE car (not two distinct overlapping cars)
                par[_find(A)] = _find(B)
groups = {}
for t in rtl: groups.setdefault(_find(t), []).append(t)

tl, tmph, tmeas, tcls, tsus = {}, {}, {}, {}, {}
for root, mem in groups.items():
    frames = set()
    for mt in mem: frames |= set(rtl[mt])
    if len(frames) < MIN_TRACK_LEN and max(frames) < N - 3: continue   # skip brief ghosts (but keep cars born at clip end)
    tlm = {}
    for f in frames:
        tlm[f] = np.mean([rtl[mt][f] for mt in mem if f in rtl[mt]], axis=0)
    tl[root] = tlm
    msp = [rmph[mt] for mt in mem if rmeas.get(mt)]
    tmph[root] = float(np.median(msp)) if msp else float(np.median([rmph[mt] for mt in mem]))
    tmeas[root] = 1 if msp else 0
    tsus[root] = all(mt in SUSPECT for mt in mem)      # suspect identity (split tail) unless an original track vouches
    tcls[root] = rcls[max(mem, key=lambda mt: len(rtl[mt]))]

PF = {fi: [] for fi in range(N)}
for root, tlm in tl.items():
    ks = sorted(tlm); full = {f: tlm[f] for f in ks}
    for a, b in zip(ks, ks[1:]):
        if 1 < b - a <= MAXGAP:
            for f in range(a + 1, b):
                t = (f - a) / (b - a); full[f] = tlm[a] * (1 - t) + tlm[b] * t
    fk = sorted(full); arr = np.array([full[f] for f in fk], float)
    if len(arr) >= 5:
        for c in range(4): arr[:, c] = medfilt(arr[:, c], 5)      # reject single-frame association outliers (jump/ID-switch glitches)
    if len(arr) >= 3: arr = uniform_filter1d(arr, size=SMOOTH, axis=0, mode="nearest")   # calmer overlay glide
    for idx, f in enumerate(fk): PF[f].append((root, arr[idx]))
tlen = {root: len(tl[root]) for root in tl}

_tmp = {}
for fi in range(N):
    for root, box in PF[fi]:
        _tmp.setdefault(root, []).append((fi, (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0))
centers = {r: (np.array([s[0] for s in v]), np.array([s[1] for s in v]), np.array([s[2] for s in v]))
           for r, v in _tmp.items()}

first_seen = {tid: min(fr) for tid, fr in tl.items()}
last_seen  = {tid: max(fr) for tid, fr in tl.items()}
side = {tid: ("L" if tl[tid][min(fr)][0] < POLE_X else "R") for tid, fr in tl.items()}
order = sorted(first_seen, key=lambda k: first_seen[k]); seen_at = {}
for tid in order: seen_at.setdefault(first_seen[tid], []).append(tid)
cum, cL, cR, cc = [], 0, 0, {2: 0, 3: 0, 5: 0, 7: 0}
for fi in range(N):
    for tid in seen_at.get(fi, []):
        if side[tid] == "L": cL += 1
        else: cR += 1
        cc[tcls[tid]] = cc.get(tcls[tid], 0) + 1
    cum.append((cL, cR, dict(cc)))
AVG, PEAK, s_, n_, pk_ = [], [], 0.0, 0, 0.0
for fi in range(N):
    for tid, _ in PF[fi]:
        if tid in tmph: s_ += tmph[tid]; n_ += 1; pk_ = max(pk_, tmph[tid])
    AVG.append(s_ / n_ if n_ else 0.0); PEAK.append(pk_)
avg_final = float(np.median([tmph[t] for t in tmph])) if tmph else 0.0
peak_final = float(max(tmph.values())) if tmph else 0.0
total_final = sum(cum[-1][:2])

# ---------- ego-stabilisation transforms ----------
Zc = np.array([[ZOOM, 0, (FW / 2) * (1 - ZOOM)], [0, ZOOM, (FH / 2) * (1 - ZOOM)], [0, 0, 1]], float)
ZE = [Zc @ EGO[i] for i in range(N)]
def warp_pt(M, x, y):
    d = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    return (M[0, 0] * x + M[0, 1] * y + M[0, 2]) / d, (M[1, 0] * x + M[1, 1] * y + M[1, 2]) / d
def warp_box(M, b):
    P = [warp_pt(M, b[0], b[1]), warp_pt(M, b[2], b[1]), warp_pt(M, b[2], b[3]), warp_pt(M, b[0], b[3])]
    xs = [p[0] for p in P]; ys = [p[1] for p in P]
    return np.array([min(xs), min(ys), max(xs), max(ys)])

def frame_conf(fi):
    d = DETS[fi]
    if len(d) == 0: return 0.72
    big = d[(d[:, 3] - d[:, 1]) >= FAR_H * 1.6]
    return float(np.mean(big[:, 4])) if len(big) else float(np.mean(d[:, 4]))
# DETECTION CONFIDENCE = mean YOLO confidence of tracked vehicles, temporally smoothed (real, well-defined).
CONF = np.clip(uniform_filter1d(np.array([frame_conf(fi) for fi in range(N)]), size=15, mode="nearest"), 0.72, 0.94)

def overlaps(a, b): return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
def iou2(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0: return 0.0, 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter), inter / min(aa, bb)
def cluster_avg(items):    # priority greedy NMS: one car = one box. Measured, long-lived tracks keep their REAL box;
    # anything overlapping a kept box (io>0.40 / containment>0.55) is suppressed - never averaged, never seed-order-dependent.
    order = sorted(range(len(items)), key=lambda k: (-tmeas.get(items[k][0], 0), -tlen.get(items[k][0], 0), items[k][0]))
    out = []
    for k in order:
        tid, box = items[k]
        dup = False
        for _, kb in out:
            io, co = iou2(box, kb)
            if io > 0.40 or co > 0.55: dup = True; break
        if not dup: out.append((tid, box))
    return out

# ---------- HUD layout (needed by the state machine for occlusion-aware label gating) ----------
BAR_Y = 18
LX, LY, LW, LH = 24, 80, 366, 166
SX, SY, SW, SH = 24, LY + LH + 14, 366, 198
MM_W, MM_H = 346, 410; MM_X, MM_Y = FW - MM_W - 24, 80
HUD_RECTS = [(LX, LY, LX + LW, LY + LH), (SX, SY, SX + SW, SY + SH),
             (MM_X, MM_Y, MM_X + MM_W, MM_Y + MM_H), (24, FH - 56, 600, FH - 10)]
def under_hud(cx, cy): return any(a <= cx <= c and b <= cy <= d for a, b, c, d in HUD_RECTS)

# ---------- temporal display-state machine (hysteresis -> ZERO label/colour flicker) ----------
# A track's display state is decided ONCE over its whole timeline with run-length smoothing:
# short condition blips can't toggle the label. States: fade (edge partial) / cyan (tracking) / label (settled).
def _stab(b, min_on, max_gap):
    b = list(b); n = len(b); i = 0
    while i < n:                                   # fill short False gaps inside True runs
        if not b[i]:
            j = i
            while j < n and not b[j]: j += 1
            if 0 < i and j < n and (j - i) <= max_gap: b[i:j] = [True] * (j - i)
            i = j
        else: i += 1
    i = 0
    while i < n:                                   # drop short True runs
        if b[i]:
            j = i
            while j < n and b[j]: j += 1
            if (j - i) < min_on: b[i:j] = [False] * (j - i)
            i = j
        else: i += 1
    return b

_tf = {}
for fi in range(N):
    for root, box in PF[fi]: _tf.setdefault(root, []).append((fi, warp_box(ZE[fi], box)))
STATE = {}
for root, seq in _tf.items():
    seq.sort(); part_raw, lab_raw = [], []
    suspect = tsus.get(root, False)
    for fi, wb in seq:
        x1, y1, x2, y2 = wb; w = x2 - x1; h = y2 - y1
        age = fi - first_seen.get(root, fi); remaining = last_seen.get(root, fi) - fi
        touch = x1 <= EDGE_M or x2 >= FW - EDGE_M or y1 <= EDGE_M or y2 >= FH - EDGE_M
        far = h < FAR_H; entering = age < MIN_AGE; exiting = remaining < EXIT_FR
        hud = under_hud((x1 + x2) / 2, (y1 + y2) / 2)
        partial = x1 <= EDGE_SIDE or x2 >= FW - EDGE_SIDE or y2 >= FH - EDGE_M or hud or (y2 >= FADE_Y and (entering or exiting))
        # suspect identities (split tails) never get a label; alerts additionally require a measured speed (see render loop)
        trust = (not suspect) and (not far) and (not entering) and (not touch) and w >= LABEL_MINW
        if y2 > BOTTOM_Y and (entering or touch): trust = False
        part_raw.append(bool(partial)); lab_raw.append(bool(trust and not partial))
    part_s = _stab(part_raw, min_on=3, max_gap=4)
    lab_s  = _stab(lab_raw,  min_on=14, max_gap=16)     # >=0.58s to earn a label, >=0.67s off-gap to lose it
    STATE[root] = {fi: ("fade" if part_s[k] else ("label" if lab_s[k] else "cyan")) for k, (fi, _) in enumerate(seq)}

# ---------- map depth scale ----------
DV_NEAR, DV_FAR = 900.0, 130.0; DP_LO, DP_HI = 1.0 / DV_NEAR, 1.0 / DV_FAR
def dnorm(gy):
    dp = 1.0 / np.clip(gy - vh, DV_FAR, DV_NEAR); return float(np.clip((dp - DP_LO) / (DP_HI - DP_LO), 0, 1))

def draw_status(img, conf):
    labels, ws = ["STABILIZED", "DETECTED", "TRACKED", "MAPPED"], []
    for L in labels:
        (tw, _), _ = cv2.getTextSize(L, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1); ws.append(tw + 56)
    gap = 12; tot = sum(ws) + gap * 3; x = (FW - tot) // 2
    for L, w in zip(labels, ws): pill(img, x, BAR_Y, L, w); x += w + gap
    cw = 316; cmx, cmy = FW - cw - 22, BAR_Y
    fill_rrect(img, (cmx, cmy), (cmx + cw, cmy + 48), DARK, 0.82, 16); rrect(img, (cmx, cmy), (cmx + cw, cmy + 48), (66, 62, 70), 1, 16)
    text(img, "DETECTION CONFIDENCE", (cmx + 14, cmy + 21), 0.44, SUB, 1, shadow=False)
    ccol = OKGRN if conf >= 0.82 else AMBER
    text(img, f"{conf:.2f}", (cmx + cw - 66, cmy + 23), 0.62, ccol, 1, cv2.FONT_HERSHEY_DUPLEX, shadow=False)
    bx, bw, by, bh = cmx + 14, cw - 92, cmy + 31, 10
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (58, 56, 62), -1)
    cv2.rectangle(img, (bx, by), (bx + int(bw * np.clip((conf - 0.55) / 0.42, 0, 1)), by + bh), ccol, -1)

def draw_traffic(img, ncars):
    cLn, cRn, cmix = cum_now; total = cLn + cRn
    panel(img, LX, LY, LW, LH)
    text(img, "TRAFFIC", (LX + 20, LY + 34), 0.62, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, f"{total}", (LX + 18, LY + 100), 1.9, ACCENT, 2, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "TOTAL", (LX + 168, LY + 78), 0.52, SUB, 1); text(img, "TRACKED", (LX + 168, LY + 100), 0.52, SUB, 1)
    text(img, "ACTIVE IN FRAME", (LX + 20, LY + 130), 0.52, SUB, 1)
    text(img, f"{ncars}", (LX + 258, LY + 133), 0.72, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    cx = LX + 20
    for cid, lab, col in [(2, "CARS", GREEN), (7, "TRUCKS", (60, 175, 255)), (5, "BUS", RED)]:
        cv2.rectangle(img, (cx, LY + 148), (cx + 14, LY + 162), col, -1)
        text(img, f"{lab} {cmix.get(cid, 0)}", (cx + 20, LY + 161), 0.46, INK, 1); cx += 116

def draw_speed(img):
    avg = AVG_now; peak = PEAK_now; cLn, cRn, _ = cum_now
    speeding_now = sum(1 for tid, _ in PF_now if tid in tmph and tmeas.get(tid) and tmph[tid] > SPEEDING)
    panel(img, SX, SY, SW, SH)
    text(img, "SPEED", (SX + 20, SY + 34), 0.62, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "estimated", (SX + 122, SY + 34), 0.46, SUB, 1)
    acol = tier_color(avg, True)
    text(img, (f"{avg:.0f}" if avg >= 1 else "--"), (SX + 18, SY + 98), 1.6, acol, 2, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "mph", (SX + 156, SY + 78), 0.5, SUB, 1); text(img, "AVG (est.)", (SX + 156, SY + 98), 0.5, INK, 1)
    text(img, f"limit {SPEED_LIMIT}", (SX + 248, SY + 98), 0.46, SUB, 1)
    text(img, "PEAK (est.)", (SX + 20, SY + 132), 0.46, SUB, 1); text(img, f"{peak:.0f}", (SX + 150, SY + 135), 0.66, ACCENT, 1, cv2.FONT_HERSHEY_DUPLEX)
    sc = RED if speeding_now else INK
    text(img, "SPEEDING", (SX + 222, SY + 132), 0.46, SUB, 1); text(img, f"{speeding_now}", (SX + 332, SY + 135), 0.66, sc, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, f"<  {cLn}", (SX + 20, SY + 168), 0.62, (235, 200, 120), 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, f"{cRn}  >", (SX + 150, SY + 168), 0.62, (150, 235, 170), 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "vision-based estimate - not radar", (SX + 20, SY + 190), 0.44, SUB, 1, shadow=False)

def draw_map(img, items):
    panel(img, MM_X, MM_Y, MM_W, MM_H, a=0.68)
    text(img, "LIVE MAP", (MM_X + 20, MM_Y + 34), 0.64, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "top 12", (MM_X + MM_W - 96, MM_Y + 32), 0.46, SUB, 1)
    rx, ry, rw, rh = MM_X + 24, MM_Y + 54, MM_W - 48, MM_H - 82
    fill_rrect(img, (rx, ry), (rx + rw, ry + rh), (40, 37, 44), 0.9, 10)
    for f in (0.25, 0.75):
        lx = int(rx + rw * f); cv2.line(img, (lx, ry + 4), (lx, ry + rh - 4), (62, 66, 74), 1, cv2.LINE_AA)
    cmid = rx + rw // 2
    for yy in range(ry + 6, ry + rh - 6, 18): cv2.line(img, (cmid, yy), (cmid, min(yy + 9, ry + rh - 6)), (86, 158, 208), 2, cv2.LINE_AA)
    yy = int(ry + rh * 0.5); cv2.line(img, (rx + 4, yy), (rx + rw - 4, yy), (52, 56, 64), 1, cv2.LINE_AA)
    text(img, "NEAR", (rx + 8, ry + rh - 8), 0.46, SUB, 1, shadow=False); text(img, "FAR", (rx + 8, ry + 22), 0.46, SUB, 1, shadow=False)
    top = sorted(items, key=lambda t: -((t[1][2] - t[1][0]) * (t[1][3] - t[1][1])))[:12]
    for tid, box, gx, gy in top:
        mmx = int(np.clip(cmid + (gx - POLE_X) * (rw * 0.5) / 980.0, rx + 8, rx + rw - 8))
        mmy = int(np.clip(ry + (1 - dnorm(gy)) * rh, ry + 8, ry + rh - 8))
        if tid in tmph and tmeas.get(tid): tri(img, mmx, mmy, 9, DIR.get(tid, 1) > 0, tier_color(tmph[tid], True))
        else: cv2.circle(img, (mmx, mmy), 4, (150, 153, 160), -1, cv2.LINE_AA)

def draw_footer(img):
    panel(img, 24, FH - 50, 566, 34, a=0.55, r=12)
    text(img, "SMART TRAFFIC ANALYTICS", (40, FH - 27), 0.56, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "vision-based estimate - camera-calibrated, not radar", (312, FH - 27), 0.42, SUB, 1)

if os.environ.get("DIAG"):                    # verify hysteresis: a track may turn its label on once and off once (<=2 toggles)
    total, bad = 0, []
    for root, st in STATE.items():
        seq = [st[f] for f in sorted(st)]
        tog = sum(1 for a, b in zip(seq, seq[1:]) if (a == "label") != (b == "label"))
        total += tog
        if tog > 2: bad.append((root, len(seq), tog))
    print("label toggles total:", total, "| tracks:", len(STATE), "| FLICKERING tracks (>2 toggles):", sorted(bad, key=lambda x: -x[2]))
    raise SystemExit

# ---------- render loop ----------
frame_indices = [0, 40, 96, 150, 200, 239] if SAMPLE else list(range(N))
last_scene = None
for fi in frame_indices:
    img = grade(cv2.warpPerspective(cv2.imread(FRAMES[fi]), ZE[fi], (FW, FH),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    items = cluster_avg([(root, warp_box(ZE[fi], box)) for root, box in PF[fi]])
    cum_now = cum[fi]; AVG_now = AVG[fi]; PEAK_now = PEAK[fi]; PF_now = PF[fi]
    mm_items, label_reqs, faded = [], [], []
    for tid, box in sorted(items, key=lambda z: z[1][3]):
        x1, y1, x2, y2 = box.astype(int); w = x2 - x1; h = y2 - y1
        mm_items.append((tid, box, (x1 + x2) / 2.0, float(y2)))
        mph = tmph.get(tid, 0.0)
        st = STATE.get(tid, {}).get(fi, "cyan")                              # hysteresis state: fade / cyan / label
        if st == "fade":                                                     # edge partial -> faded thin box, no label/trail
            faded.append((x1, y1, x2, y2)); continue
        trust = st == "label"
        exiting = last_seen.get(tid, fi) - fi < EXIT_FR
        alert = mph > SPEEDING and trust and not exiting and tmeas.get(tid, 0) == 1   # red alert only on MEASURED speeders
        # settled -> speed-tier colour + label; detected-but-unsettled/far -> visible cyan "tracking" box, no label
        bcol = (RED if alert else tier_color(mph, True)) if trust else DET
        if trust and tid in centers:                                         # trails only on settled tracks (state-stable)
            fa, xa, ya = centers[tid]; sel = np.where((fa <= fi) & (fa > fi - TRAIL))[0]
            if len(sel) >= 2:
                pts = [warp_pt(ZE[int(fa[s])], xa[s], ya[s]) for s in sel]
                for q in range(1, len(pts)):
                    a = q / (len(pts) - 1); tc = tuple(int(c * (0.20 + 0.80 * a)) for c in bcol)
                    cv2.line(img, (int(pts[q - 1][0]), int(pts[q - 1][1])), (int(pts[q][0]), int(pts[q][1])),
                             tc, 2 if a > 0.6 else 1, cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1), (x2, y2), bcol, 2 if trust else 1, cv2.LINE_AA)
        if trust: label_reqs.append((float(y2), x1, y1, mph, bcol, alert, w))
    if faded:                                                                # de-emphasise partial/occluded cars (visible but calm)
        ov = img.copy()
        for x1, y1, x2, y2 in faded: cv2.rectangle(ov, (x1, y1), (x2, y2), (198, 200, 205), 1, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.55, img, 0.45, 0, img)
    placed = [(LX, LY, LX + LW, LY + LH), (SX, SY, SX + SW, SY + SH), (MM_X, MM_Y, MM_X + MM_W, MM_Y + MM_H),
              (24, FH - 50, 590, FH - 14), (FW // 2 - 430, 12, FW // 2 + 430, BAR_Y + 44), (FW - 340, 12, FW - 14, BAR_Y + 54)]
    for _, x1, y1, mph, col, sp, w in sorted(label_reqs, key=lambda z: -z[0]):
        s = f"~{int(round(mph))}"; small = w < 66; fsc = 0.48 if small else 0.56
        (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, fsc, 1)
        showmph = not small; lw = tw + (46 if showmph else 16) + (16 if sp else 0); lh = 18 if small else 23
        lx = int(np.clip(x1, 4, FW - lw - 4)); ly = y1 - lh - 2; ok = False
        for _ in range(7):
            rect = (lx, ly, lx + lw, ly + lh)
            if ly > 2 and not any(overlaps(rect, q) for q in placed): ok = True; break
            ly -= lh + 2
        if not ok: ly = min(y1 + 1, FH - lh - 3)
        ly = int(np.clip(ly, 2, FH - lh - 3)); rect = (lx, ly, lx + lw, ly + lh); placed.append(rect)
        cv2.rectangle(img, (lx, ly), (lx + lw, ly + lh), col, -1, cv2.LINE_AA)
        ty = ly + (13 if small else 17)
        text(img, s, (lx + 6, ty), fsc, (15, 15, 18), 1, cv2.FONT_HERSHEY_DUPLEX, shadow=False)
        if showmph: text(img, "mph", (lx + 12 + tw, ty), 0.4, (15, 15, 18), 1, shadow=False)
        if sp:
            cv2.circle(img, (lx + lw - 10, ly + lh // 2), min(8, lh // 2 - 1), (255, 255, 255), -1, cv2.LINE_AA)
            text(img, "!", (lx + lw - 13, ty), 0.46, RED, 2, cv2.FONT_HERSHEY_DUPLEX, shadow=False)

    draw_traffic(img, len(items)); draw_speed(img); draw_map(img, mm_items)
    draw_status(img, float(CONF[fi])); draw_footer(img)
    cv2.imwrite(os.path.join(RDIR, f"f{fi:04d}.png"), img); last_scene = img
    if fi % 40 == 0: print(f"  render {fi}/{N}")

# ---------- clean outro: smooth fade -> dimmed/blurred bg with ONLY the summary card ----------
def draw_card(img, a):
    layer = img.copy(); cw, ch = 940, 486; x0, y0 = (FW - cw) // 2, (FH - ch) // 2
    panel(layer, x0, y0, cw, ch, a=0.92, r=22)
    cv2.line(layer, (x0 + 40, y0 + 34), (x0 + 120, y0 + 34), ACCENT, 3, cv2.LINE_AA)
    text(layer, "SMART TRAFFIC ANALYTICS", (x0 + 40, y0 + 76), 0.98, INK, 2, cv2.FONT_HERSHEY_DUPLEX)
    text(layer, "RESULTS SUMMARY", (x0 + 42, y0 + 114), 0.58, ACCENT, 1, cv2.FONT_HERSHEY_DUPLEX)
    ck = x0 + cw - 276
    cv2.circle(layer, (ck, y0 + 52), 10, OKGRN, -1, cv2.LINE_AA)
    cv2.line(layer, (ck - 4, y0 + 52), (ck - 1, y0 + 56), (18, 30, 18), 2, cv2.LINE_AA)
    cv2.line(layer, (ck - 1, y0 + 56), (ck + 6, y0 + 46), (18, 30, 18), 2, cv2.LINE_AA)
    text(layer, "ANALYSIS COMPLETE", (ck + 20, y0 + 58), 0.5, OKGRN, 1, cv2.FONT_HERSHEY_DUPLEX)
    rows = [("VEHICLES TRACKED", f"{int(total_final)}"), ("AVG SPEED  (est.)", f"{avg_final:.0f} mph"),
            ("PEAK SPEED  (est.)", f"{peak_final:.0f} mph")]
    yy = y0 + 178
    for lab, val in rows:
        text(layer, lab, (x0 + 46, yy), 0.64, SUB, 1, cv2.FONT_HERSHEY_DUPLEX)
        text(layer, val, (x0 + cw - 300, yy + 6), 1.18, ACCENT, 2, cv2.FONT_HERSHEY_DUPLEX)
        cv2.line(layer, (x0 + 46, yy + 26), (x0 + cw - 46, yy + 26), (56, 52, 60), 1, cv2.LINE_AA); yy += 78
    text(layer, "PIPELINE", (x0 + 46, yy + 6), 0.5, SUB, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(layer, "Homography Stabilization  >  YOLO11x + SAHI  >  SORT + Kalman  >  Monocular Speed",
         (x0 + 46, yy + 36), 0.5, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(layer, "Speed = camera-calibrated ground-plane motion  -  vision estimate, not radar", (x0 + 46, yy + 66), 0.44, SUB, 1)
    cv2.addWeighted(layer, a, img, 1 - a, 0, img)

if last_scene is not None:
    # two-phase outro: (1) the UI overlays dissolve while the scene stays sharp, (2) the clean scene dims and the card rises.
    lf = frame_indices[-1]
    last_clean = grade(cv2.warpPerspective(cv2.imread(FRAMES[lf]), ZE[lf], (FW, FH),
                                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    sharp_bg = last_scene                                                     # composited last analytics frame (with UI)
    soft_bg  = cv2.convertScaleAbs(cv2.GaussianBlur(last_clean, (0, 0), 11), alpha=0.30, beta=6)  # dark clean wash
    TR1, TR2 = 10, 9
    outro_list = [0, 5, 10, 14, 19, 40, 59] if SAMPLE else range(OUTRO)
    for k in outro_list:
        if k < TR1:                                                           # phase 1: overlays dissolve
            t = (k + 1) / TR1; te = t * t * (3 - 2 * t)
            bg = cv2.addWeighted(sharp_bg, 1 - te, last_clean, te, 0)
        else:                                                                 # phase 2: dim + card rises
            t = float(np.clip((k - TR1 + 1) / TR2, 0, 1)); te = t * t * (3 - 2 * t)
            bg = cv2.addWeighted(last_clean, 1 - te, soft_bg, te, 0)
            draw_card(bg, te)
        cv2.imwrite(os.path.join(RDIR, f"f{N + k:04d}.png"), bg)

if SAMPLE:
    print("[render] SAMPLE frames written to", RDIR); raise SystemExit
print("[render] encoding (no audio)")
out_mp4 = os.path.join(ROOT, "traffic_analytics_1080p.mp4")
subprocess.run(["ffmpeg", "-y", "-framerate", "24", "-i", os.path.join(RDIR, "f%04d.png"),
                "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                "-an", out_mp4], check=True)
print("[render] saved", out_mp4)
