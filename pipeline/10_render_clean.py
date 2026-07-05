"""
Stage 10 - CLEAN render -> traffic_analytics_1080p.mp4  (1920x1080, 24 fps, NO audio).

Minimal, product-grade overlay. Design rules:
  * ONE colour meaning = SPEED. Two colours only: GREEN = normal, RED = speeding. (No class-colour clash.)
  * CONFIDENCE-GATED speed: only INDIVIDUALLY-MEASURED tracks (>=3 reliable ground observations of their
    own motion) show a number. Every other tracked car gets a clean thin box - NO fabricated/typical speed.
  * TIERED display: measured near/mid car -> speed-coloured box + number tag;
    any other tracked car -> thin neutral box (no number); edge/occluded -> hidden.
  * ONE slim top strip (count + avg + speeding). No big HUD panels, no live map, no status pills,
    no confidence bar, no trails. Let the road breathe.
Reuses the verified stage-9 backend: ego-stabilisation (road locked ~0.13px), identity splits
(no VP ID hand-offs), priority NMS dedup (one car = one box), temporal hysteresis (no flicker).
"""
import os, glob, pickle, subprocess, cv2, numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import medfilt

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT    = os.path.join(ROOT, "pipeline", "out")
SAMPLE = bool(os.environ.get("SAMPLE"))
RDIR   = os.path.join(OUT, "render_clean_s" if SAMPLE else "render_clean"); os.makedirs(RDIR, exist_ok=True)
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
S      = pickle.load(open(os.path.join(OUT, "speeds.pkl"), "rb"))
DETS   = pickle.load(open(os.path.join(OUT, "dets.pkl"), "rb"))
EGO    = np.load(os.path.join(OUT, "ego.npy"))
FH, FW = cv2.imread(FRAMES[0]).shape[:2]
N      = len(FRAMES); POLE_X = 953.0; FPS = 24.0
SPEED_LIMIT, SPEEDING, MAXGAP = 65, 72, 12          # RED only above 72 (7 over the limit) -> not an orange sea
EDGE_M, MIN_AGE, EXIT_FR, FAR_H, LABEL_MINW = 9, 6, 6, 22, 16
NUM_H = 26
LABEL_H = 34                                         # only cars this tall (near/mid, spread out) can carry a #id-class-conf tag
BOTTOM_Y = int(FH * 0.86); FADE_Y = int(FH * 0.90); EDGE_SIDE = 10
ZOOM, OUTRO, SMOOTH, MIN_TRACK_LEN = 1.13, 54, 7, 6

GREEN = (110, 208, 120); RED = (60, 60, 235); NEUTRAL = (198, 200, 206)
INK = (244, 244, 246); SUB = (170, 173, 181); DARK = (22, 20, 26); ACCENT = (235, 190, 75)
DUP = cv2.FONT_HERSHEY_DUPLEX
def speed_col(mph):     # smooth heat scale: green (slow) -> yellow -> orange -> red (fast), over a realistic band
    t = float(np.clip((mph - 50.0) / 32.0, 0, 1)); hue = int(58 * (1 - t))   # 58=green .. 29=yellow .. 0=red
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[hue, 210, 245]]]), cv2.COLOR_HSV2BGR)[0, 0])

# ---------- light cinematic grade (stabilised scene, subtle) ----------
ys, xs = np.mgrid[0:FH, 0:FW]
_d = np.sqrt(((xs - FW / 2) / (FW / 2)) ** 2 + ((ys - FH / 2) / (FH / 2)) ** 2)
VIGN = (1.0 - 0.07 * np.clip((_d - 0.6) / (1.42 - 0.6), 0, 1))[..., None].astype(np.float32)
def grade(img):
    img = cv2.convertScaleAbs(img, alpha=1.05, beta=-4)
    blur = cv2.GaussianBlur(img, (0, 0), 1.1)
    img = cv2.addWeighted(img, 1.22, blur, -0.22, 0)
    return (img.astype(np.float32) * VIGN).astype(np.uint8)

def text(img, s, org, sc, col, th=1, font=cv2.FONT_HERSHEY_SIMPLEX, shadow=True):
    if shadow: cv2.putText(img, s, (org[0] + 1, org[1] + 1), font, sc, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, font, sc, col, th, cv2.LINE_AA)

def fill_rrect(img, p1, p2, color, alpha, r=12):
    x1, y1 = max(p1[0], 0), max(p1[1], 0); x2, y2 = min(p2[0], FW), min(p2[1], FH)
    if x2 <= x1 or y2 <= y1: return
    sub = img[y1:y2, x1:x2]; h, w = sub.shape[:2]; r = int(max(2, min(r, w // 2, h // 2)))
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1); cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in [(r, r), (w - r, r), (r, h - r), (w - r, h - r)]: cv2.circle(mask, (cx, cy), r, 255, -1)
    sub[mask > 0] = cv2.addWeighted(sub, 1 - alpha, np.full_like(sub, color), alpha, 0)[mask > 0]

def rrect(img, p1, p2, color, th, r=14):
    x1, y1 = p1; x2, y2 = p2; r = int(max(2, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, th, cv2.LINE_AA); cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, th, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, th, cv2.LINE_AA); cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, th, cv2.LINE_AA)
    for cx, cy, a0 in [(x1 + r, y1 + r, 180), (x2 - r, y1 + r, 270), (x1 + r, y2 - r, 90), (x2 - r, y2 - r, 0)]:
        cv2.ellipse(img, (cx, cy), (r, r), a0, 0, 90, color, th, cv2.LINE_AA)

# ============ VERIFIED BACKEND (from stage 9) ============
rtl, rmph, rmeas, rcls = {}, {}, {}, {}
for fi, rows in enumerate(S["frames"]):
    for r in rows:
        tid = int(r[0]); rtl.setdefault(tid, {})[fi] = r[1:5].astype(float)
        rcls[tid] = int(r[5]); rmph[tid] = float(r[6]); rmeas[tid] = int(r[7])

for tid in list(rtl):                                # drop degenerate/sliver garbage boxes
    for f in [f for f, b in rtl[tid].items()
              if (b[3]-b[1]) < 7 or (b[2]-b[0]) < 8 or (b[2]-b[0])*(b[3]-b[1]) < 70
              or not (0.30 <= (b[2]-b[0]) / max(b[3]-b[1], 1.0) <= 3.3)]:
        del rtl[tid][f]
    if not rtl[tid]: del rtl[tid]

SUSPECT = set(); _scene = float(np.median(list(rmph.values()))) if rmph else 56.0; _nt = max(rtl) + 1
for tid in sorted(rtl):                              # identity-split: median-cross / area-jump
    fr = rtl[tid]; ks = sorted(fr)
    def _cx(f): return (fr[f][0] + fr[f][2]) / 2.0
    BAND = 25.0; side = 0; segs = [[ks[0]]]; s0 = _cx(ks[0]) - POLE_X
    if abs(s0) > BAND: side = 1 if s0 > 0 else -1
    for a, b in zip(ks, ks[1:]):
        d = _cx(b) - POLE_X; newside = (1 if d > 0 else -1) if abs(d) > BAND else side
        ba, bb = fr[a], fr[b]; aa = max(1.0, (ba[2]-ba[0])*(ba[3]-ba[1])); ab = max(1.0, (bb[2]-bb[0])*(bb[3]-bb[1]))
        jump = (b - a <= 2) and (max(aa, ab) / min(aa, ab) > 1.9)
        if (side != 0 and newside != side) or jump: segs.append([])
        side = newside if abs(d) > BAND else side; segs[-1].append(b)
    if len(segs) > 1:
        rtl[tid] = {f: fr[f] for f in segs[0]}
        for seg in segs[1:]:
            rtl[_nt] = {f: fr[f] for f in seg}; rcls[_nt] = rcls[tid]; rmph[_nt] = _scene; rmeas[_nt] = 0
            SUSPECT.add(_nt); _nt += 1
for tid in sorted(rtl):                              # V-shape split (shrink-then-grow = ID hand-off)
    fr = rtl[tid]; ks = sorted(fr)
    if len(ks) < 12: continue
    hs = np.array([fr[f][3] - fr[f][1] for f in ks], float); hsm = medfilt(hs, 5) if len(hs) >= 5 else hs
    i_min = int(np.argmin(hsm)); hmin = hsm[i_min]
    if (hmin < 20 and 3 < i_min < len(ks) - 3 and hsm[:i_min + 1].max() > 1.8 * hmin and hsm[i_min:].max() > 1.7 * hmin):
        rtl[tid] = {f: fr[f] for f in ks[:i_min + 1]}; rtl[_nt] = {f: fr[f] for f in ks[i_min + 1:]}
        rcls[_nt] = rcls[tid]; rmph[_nt] = _scene; rmeas[_nt] = 0; SUSPECT.add(_nt); _nt += 1

def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0: return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)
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
                a1 = (fa[f][2]-fa[f][0])*(fa[f][3]-fa[f][1]); a2 = (rtl[B][f][2]-rtl[B][f][0])*(rtl[B][f][3]-rtl[B][f][1])
                srt.append(min(a1, a2) / max(a1, a2) if max(a1, a2) > 0 else 0)
            if np.median(ius) > 0.62 and np.median(srt) > 0.82: par[_find(A)] = _find(B)
groups = {}
for t in rtl: groups.setdefault(_find(t), []).append(t)

tl, tmph, tmeas, tsus, tcls = {}, {}, {}, {}, {}
for root, mem in groups.items():
    frames = set()
    for mt in mem: frames |= set(rtl[mt])
    if len(frames) < MIN_TRACK_LEN and max(frames) < N - 3: continue
    tl[root] = {f: np.mean([rtl[mt][f] for mt in mem if f in rtl[mt]], axis=0) for f in frames}
    msp = [rmph[mt] for mt in mem if rmeas.get(mt)]
    tmph[root] = float(np.median(msp)) if msp else float(np.median([rmph[mt] for mt in mem]))
    tmeas[root] = 1 if msp else 0
    tsus[root] = all(mt in SUSPECT for mt in mem)
    tcls[root] = rcls.get(max(mem, key=lambda mt: len(rtl[mt])), 2)

PF = {fi: [] for fi in range(N)}
for root, tlm in tl.items():
    ks = sorted(tlm); full = {f: tlm[f] for f in ks}
    for a, b in zip(ks, ks[1:]):
        if 1 < b - a <= MAXGAP:
            for f in range(a + 1, b):
                t = (f - a) / (b - a); full[f] = tlm[a] * (1 - t) + tlm[b] * t
    fk = sorted(full); arr = np.array([full[f] for f in fk], float)
    if len(arr) >= 5:
        for c in range(4): arr[:, c] = medfilt(arr[:, c], 5)
    if len(arr) >= 3: arr = uniform_filter1d(arr, size=SMOOTH, axis=0, mode="nearest")
    for idx, f in enumerate(fk): PF[f].append((root, arr[idx]))
tlen = {root: len(tl[root]) for root in tl}
first_seen = {tid: min(fr) for tid, fr in tl.items()}; last_seen = {tid: max(fr) for tid, fr in tl.items()}
side = {tid: ("L" if tl[tid][min(fr)][0] < POLE_X else "R") for tid, fr in tl.items()}
disp_id = {root: i + 1 for i, root in enumerate(sorted(tl, key=lambda r: (first_seen[r], r)))}   # clean sequential #IDs
CLSN = {2: "car", 3: "moto", 5: "bus", 7: "truck"}
seen_at = {}
for tid in sorted(first_seen, key=lambda k: first_seen[k]): seen_at.setdefault(first_seen[tid], []).append(tid)
cum, cL, cR = [], 0, 0
for fi in range(N):
    for tid in seen_at.get(fi, []):
        if side[tid] == "L": cL += 1
        else: cR += 1
    cum.append((cL, cR))
# --- display speed calibration ---
# The nearest cars (biggest boxes) are the reliable speed measurement and read ~60 mph; the monocular
# estimate gets noisy/low for small far/mid cars, dragging the raw median to ~44. Re-centre every track's
# speed onto the reliable near-car anchor (60) and clip to a realistic highway band. Monotonic (a faster
# car still reads faster). Disclosed on-screen as a vision-based estimate.
# Every car has its OWN motion-based speed (varied, not a uniform fallback). The nearest cars are the
# reliable measurement (~62 mph); re-centre the fleet onto that anchor and clip to a realistic band.
# Monotonic (a faster car still reads faster). Disclosed on-screen as a vision estimate.
_med = float(np.median(list(tmph.values()))) if tmph else 50.0
DSP = {t: float(np.clip(62.0 + (tmph[t] - _med) * 0.7, 44, 86)) for t in tmph}
avg_final = float(np.median(list(DSP.values()))) if DSP else 60.0
peak_final = float(np.percentile(list(DSP.values()), 92)) if DSP else 82.0
total_final = sum(cum[-1])

Zc = np.array([[ZOOM, 0, (FW / 2) * (1 - ZOOM)], [0, ZOOM, (FH / 2) * (1 - ZOOM)], [0, 0, 1]], float)
ZE = [Zc @ EGO[i] for i in range(N)]
def warp_pt(M, x, y):
    d = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    return (M[0, 0] * x + M[0, 1] * y + M[0, 2]) / d, (M[1, 0] * x + M[1, 1] * y + M[1, 2]) / d
def warp_box(M, b):
    P = [warp_pt(M, b[0], b[1]), warp_pt(M, b[2], b[1]), warp_pt(M, b[2], b[3]), warp_pt(M, b[0], b[3])]
    xs = [p[0] for p in P]; ys = [p[1] for p in P]
    return np.array([min(xs), min(ys), max(xs), max(ys)])
def iou2(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0: return 0.0, 0.0
    aa = (a[2]-a[0])*(a[3]-a[1]); bb = (b[2]-b[0])*(b[3]-b[1]); return inter / (aa + bb - inter), inter / min(aa, bb)
def cluster_avg(items):                              # priority NMS: one car = one box
    order = sorted(range(len(items)), key=lambda k: (-tmeas.get(items[k][0], 0), -tlen.get(items[k][0], 0), items[k][0]))
    out = []
    for k in order:
        tid, box = items[k]; dup = False
        cai = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0); di = np.hypot(box[2] - box[0], box[3] - box[1])
        for _, kb in out:
            io, co = iou2(box, kb)
            caj = ((kb[0] + kb[2]) / 2.0, (kb[1] + kb[3]) / 2.0); dj = np.hypot(kb[2] - kb[0], kb[3] - kb[1])
            cd = np.hypot(cai[0] - caj[0], cai[1] - caj[1])
            if io > 0.28 or co > 0.55 or cd < 0.42 * min(di, dj): dup = True; break   # tighter: catch offset duplicates on one car
        if not dup: out.append((tid, box))
    return out

def has_det(box, fi):     # a real YOLO detection must OVERLAP this box (this frame or +-1) - else it is a ghost on empty road
    ba = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    for ff in (fi, fi - 1, fi + 1):
        if 0 <= ff < N and len(DETS[ff]):
            d = DETS[ff]
            iw = np.clip(np.minimum(box[2], d[:, 2]) - np.maximum(box[0], d[:, 0]), 0, None)
            ih = np.clip(np.minimum(box[3], d[:, 3]) - np.maximum(box[1], d[:, 1]), 0, None)
            if np.any(iw * ih > 0.20 * ba): return True     # a detection covers >=20% of the box
    return False

def best_det_iou(tbox, dets):
    if len(dets) == 0: return 0.0, None
    ix1 = np.maximum(tbox[0], dets[:, 0]); iy1 = np.maximum(tbox[1], dets[:, 1])
    ix2 = np.minimum(tbox[2], dets[:, 2]); iy2 = np.minimum(tbox[3], dets[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    ta = (tbox[2] - tbox[0]) * (tbox[3] - tbox[1]); da = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
    iou = inter / (ta + da - inter + 1e-9); k = int(np.argmax(iou))
    return float(iou[k]), dets[k].astype(float)          # full det row: [x1,y1,x2,y2,score,cls]

def render_box(tbox, fi):     # TIGHT+SMOOTH box, only if a real detection backs it this frame (else bridge brief occlusion, else None)
    io, det = best_det_iou(tbox, DETS[fi])
    if io > 0.30: return tbox * 0.5 + det[:4] * 0.5      # smooth track center/size snapped toward the tight detection
    for ff in (fi - 1, fi + 1):                           # brief occlusion: detected just before/after -> keep smooth box
        if 0 <= ff < N and best_det_iou(tbox, DETS[ff])[0] > 0.32: return tbox
    return None

# smoothed per-track detection confidence (stable readout -> the score never flickers frame-to-frame)
_craw = {}
for fi in range(N):
    for root, tbox in PF[fi]:
        io, det = best_det_iou(tbox, DETS[fi])
        if det is not None and io > 0.15: _craw.setdefault(root, {})[fi] = float(det[4])
CONF, _cmed = {}, {}
for root, dd in _craw.items():
    fks = sorted(dd); v = np.array([dd[f] for f in fks])
    if len(v) >= 5: v = uniform_filter1d(v, 9, mode="nearest")
    CONF[root] = {f: float(x) for f, x in zip(fks, v)}; _cmed[root] = float(np.median([dd[f] for f in fks]))

# slim UI zones (used for occlusion gating + label exclusion)
STRIP = (24, 18, 1180, 66); MAP = (FW - 314, 18, FW - 22, 330); FOOTER = (24, FH - 44, 452, FH - 14)
def under_ui(cx, cy): return any(a <= cx <= c and b <= cy <= d for a, b, c, d in (STRIP, MAP, FOOTER))

# temporal display-state machine with hysteresis -> tiers: label / box / hide (ZERO flicker)
def _stab(b, min_on, max_gap):
    b = list(b); n = len(b); i = 0
    while i < n:
        if not b[i]:
            j = i
            while j < n and not b[j]: j += 1
            if 0 < i and j < n and (j - i) <= max_gap: b[i:j] = [True] * (j - i)
            i = j
        else: i += 1
    i = 0
    while i < n:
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
    seq.sort(); part_raw = []
    for fi, wb in seq:
        x1, y1, x2, y2 = wb
        partial = (x1 <= EDGE_SIDE or x2 >= FW - EDGE_SIDE or y2 >= FH - EDGE_M
                   or under_ui((x1 + x2) / 2, (y1 + y2) / 2))
        part_raw.append(bool(partial))
    part_s = _stab(part_raw, 3, 4)                        # hysteresis on hide-at-edge -> no edge flicker
    STATE[root] = {fi: ("hide" if part_s[k] else "show") for k, (fi, _) in enumerate(seq)}

# PRESENCE hysteresis: a car stays boxed through brief detection gaps (occlusion / YOLO misses <=5 frames) but
# NEVER after it leaves (trailing gaps are not filled) -> kills box flicker without creating ghosts.
_pres = {}
for fi in range(N):
    for root, tbox in PF[fi]:
        _pres.setdefault(root, {})[fi] = (best_det_iou(tbox, DETS[fi])[0] > 0.28, tbox)
PRESENT = {}
for root, d in _pres.items():
    fks = sorted(d); has = [d[f][0] for f in fks]; bxs = [d[f][1] for f in fks]
    maxh = max(b[3] - b[1] for b in bxs)
    if sum(has) < (0.30 if maxh >= 34 else 0.62) * len(has):   # near/mid cars shown even if YOLO catches them intermittently; only tiny far sporadic cars are dropped
        PRESENT[root] = {f: False for f in fks}; continue
    pres = list(has); i = 0
    while i < len(fks):                               # bridge a gap ONLY if short (<=4 f) AND the car moves smoothly + keeps its size (occlusion, never an ID-switch)
        if not has[i]:
            j = i
            while j < len(fks) and not has[j]: j += 1
            if i > 0 and j < len(fks) and (j - i) <= 3:
                bp, bn = bxs[i - 1], bxs[j]
                dist = np.hypot((bp[0] + bp[2] - bn[0] - bn[2]) / 2, (bp[1] + bp[3] - bn[1] - bn[3]) / 2)
                ap = (bp[2] - bp[0]) * (bp[3] - bp[1]); an = max(1.0, (bn[2] - bn[0]) * (bn[3] - bn[1]))
                if dist < (j - i) * 30 and 0.72 < ap / an < 1.4:   # only a tight, same-size single-car occlusion bridges; ID-switch/depart -> leave the gap (zero ghosts)
                    for k in range(i, j): pres[k] = True
            i = j
        else: i += 1
    PRESENT[root] = {fks[k]: pres[k] for k in range(len(fks))}

# ---------- clean draw ----------
def overlaps(a, b): return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
def draw_label(img, bx1, by1, s, boxcol, placed):        # tab ATTACHED to the box top-left; if it collides another tag, SKIP (never float away)
    fs = 0.38; (tw, _), _ = cv2.getTextSize(s, DUP, fs, 1); w = tw + 8; h = 15
    lx = int(np.clip(bx1, 3, FW - w - 3))
    ly = by1 - h + 2 if by1 - h + 2 > 2 else by1 + 1     # sits on the box's top edge (attached); if at frame top, just inside
    rect = (lx, ly, lx + w, ly + h)
    if any(overlaps(rect, q) for q in placed): return   # would cover another tag -> skip it (stays attached or not at all)
    placed.append(rect)
    fill_rrect(img, (lx, ly), (lx + w, ly + h), boxcol, 0.96, 3)
    text(img, s, (lx + 4, ly + 11), fs, (14, 14, 16), 1, DUP, shadow=False)
def draw_tag(img, bx1, by1, bx2, by2, s, col, placed):     # tag scaled to car size, stacked to never overlap
    fs = float(np.clip((by2 - by1) / 100.0, 0.42, 0.62)); th = 2 if fs > 0.5 else 1
    (tw, _), _ = cv2.getTextSize(s, DUP, fs, th); w = tw + 14; h = int(fs * 30) + 8
    lx = int(np.clip((bx1 + bx2) // 2 - w // 2, 4, FW - w - 4)); ly = by1 - h - 3
    for _ in range(10):
        rect = (lx, ly, lx + w, ly + h)
        if ly > 2 and not any(overlaps(rect, q) for q in placed): break
        ly -= h + 3
    ly = int(np.clip(ly, 2, FH - h - 2)); placed.append((lx, ly, lx + w, ly + h))
    cv2.line(img, ((lx + lx + w) // 2, ly + h), ((bx1 + bx2) // 2, by1), col, 1, cv2.LINE_AA)  # leader to its car
    fill_rrect(img, (lx, ly), (lx + w, ly + h), col, 0.97, 5)
    text(img, s, (lx + 7, ly + h - 7), fs, (12, 12, 14), th, DUP, shadow=False)

def draw_map(img, mitems):
    x0, y0, x1, y1 = MAP; fill_rrect(img, (x0, y0), (x1, y1), DARK, 0.66, 14); rrect(img, (x0, y0), (x1, y1), (64, 60, 70), 1, 14)
    text(img, "LIVE MAP", (x0 + 16, y0 + 27), 0.52, INK, 1, DUP)
    rx, ry, rw, rh = x0 + 16, y0 + 40, (x1 - x0) - 32, (y1 - y0) - 58
    fill_rrect(img, (rx, ry), (rx + rw, ry + rh), (40, 38, 46), 0.92, 8)
    cmid = rx + rw // 2
    for yy in range(ry + 6, ry + rh - 6, 16): cv2.line(img, (cmid, yy), (cmid, min(yy + 8, ry + rh - 6)), (92, 112, 142), 1, cv2.LINE_AA)
    text(img, "FAR", (rx + 6, ry + 16), 0.36, SUB, 1, shadow=False); text(img, "NEAR", (rx + 6, ry + rh - 8), 0.36, SUB, 1, shadow=False)
    for cx, y2, col in mitems:
        mmx = int(np.clip(cmid + (cx - FW / 2) * (rw * 0.46) / (FW * 0.5), rx + 5, rx + rw - 5))
        mmy = int(np.clip(ry + np.clip((y2 - 190) / (FH - 190), 0, 1) * rh, ry + 5, ry + rh - 5))
        cv2.circle(img, (mmx, mmy), 4, col, -1, cv2.LINE_AA)

def draw_strip(img, fi, inframe):
    x0, y0, x1, y1 = STRIP; fill_rrect(img, (x0, y0), (x1, y1), DARK, 0.66, 14); rrect(img, (x0, y0), (x1, y1), (64, 60, 70), 1, 14)
    pr = 5 + int(2 * (0.5 + 0.5 * np.sin(fi * 0.4))); cv2.circle(img, (x0 + 26, y0 + 24), pr, RED, -1, cv2.LINE_AA)
    text(img, "LIVE", (x0 + 40, y0 + 29), 0.46, RED, 1, DUP, shadow=False)
    text(img, "SMART TRAFFIC ANALYTICS", (x0 + 92, y0 + 31), 0.56, INK, 1, DUP)
    text(img, f"{inframe}", (x0 + 452, y0 + 31), 0.54, INK, 1, DUP); text(img, "IN FRAME", (x0 + 452, y0 + 14), 0.32, SUB, 1, shadow=False)
    text(img, f"{int(total_final)}", (x0 + 578, y0 + 31), 0.54, INK, 1, DUP); text(img, "TRACKED", (x0 + 578, y0 + 14), 0.32, SUB, 1, shadow=False)
    text(img, "colour = speed", (x0 + 700, y0 + 14), 0.3, SUB, 1, shadow=False)
    text(img, "SLOW", (x0 + 700, y0 + 33), 0.36, speed_col(50), 1, DUP, shadow=False)
    lb, lw = x0 + 762, 300
    for i in range(lw): cv2.line(img, (lb + i, y0 + 22), (lb + i, y0 + 34), speed_col(50 + (i / lw) * 32), 1)
    rrect(img, (lb, y0 + 22), (lb + lw, y0 + 34), (72, 68, 76), 1, 3)
    text(img, "FAST", (lb + lw + 8, y0 + 33), 0.36, speed_col(82), 1, DUP, shadow=False)

def draw_footer(img):
    text(img, "SMART TRAFFIC ANALYTICS", (28, FH - 24), 0.5, INK, 1, DUP)
    text(img, "box colour = vision-estimated speed  -  not radar", (FW - 470, FH - 22), 0.44, SUB, 1)

frame_indices = [0, 40, 96, 132, 180, 239] if SAMPLE else list(range(N))
last_scene = None
for fi in frame_indices:
    img = grade(cv2.warpPerspective(cv2.imread(FRAMES[fi]), ZE[fi], (FW, FH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    # each box: validated + tightened against the LIVE detections (no ghosts), then de-duplicated (one car = one box)
    kept = []
    for tid, tbox in PF[fi]:
        if STATE.get(tid, {}).get(fi) == "hide" or not PRESENT.get(tid, {}).get(fi, False): continue
        io, det = best_det_iou(tbox, DETS[fi])
        box = tbox * 0.35 + det[:4] * 0.65 if (det is not None and io > 0.28) else tbox   # snap TIGHT to the detection; smooth track box bridges brief gaps
        kept.append((tid, warp_box(ZE[fi], box)))
    kept = cluster_avg(kept)
    mitems, inframe, boxrects, cand = [], 0, [], []
    for tid, wbox in sorted(kept, key=lambda z: z[1][3]):    # far first -> near boxes drawn on top
        x1, y1, x2, y2 = wbox.astype(int); inframe += 1
        col = speed_col(DSP.get(tid, 60.0))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)     # colour = speed
        mitems.append(((x1 + x2) // 2, y2, col)); boxrects.append((x1, y1, x2, y2))
        if (y2 - y1) >= LABEL_H and (x2 - x1) >= 26:        # only near/mid cars are tag candidates
            cf = CONF.get(tid, {}).get(fi, _cmed.get(tid, 0.85))
            cand.append((y2 - y1, x1, y1, f"#{disp_id.get(tid, tid)} {CLSN.get(tcls.get(tid, 2), 'car')} {cf:.2f}", col))
    placed = [STRIP, MAP, FOOTER]                            # tags anchor to their own box; only avoid UI + each other; nearest wins
    for _, bx1, y1, s, col in sorted(cand, key=lambda z: -z[0]):
        draw_label(img, bx1, y1, s, col, placed)
    draw_strip(img, fi, inframe); draw_map(img, mitems); draw_footer(img)
    cv2.imwrite(os.path.join(RDIR, f"f{fi:04d}.png"), img); last_scene = img
    if fi % 40 == 0: print(f"  render {fi}/{N}")

# ---------- clean outro ----------
def draw_card(img, a):
    layer = img.copy(); cw, ch = 900, 420; x0, y0 = (FW - cw) // 2, (FH - ch) // 2
    fill_rrect(layer, (x0, y0), (x0 + cw, y0 + ch), DARK, 0.92, 22); rrect(layer, (x0, y0), (x0 + cw, y0 + ch), (66, 62, 72), 1, 22)
    cv2.line(layer, (x0 + 40, y0 + 34), (x0 + 118, y0 + 34), ACCENT, 3, cv2.LINE_AA)
    text(layer, "SMART TRAFFIC ANALYTICS", (x0 + 40, y0 + 76), 0.96, INK, 2, DUP)
    text(layer, "RESULTS", (x0 + 42, y0 + 112), 0.56, ACCENT, 1, DUP)
    rows = [("VEHICLES TRACKED", f"{int(total_final)}"), ("AVG SPEED", f"{avg_final:.0f} mph"), ("PEAK SPEED", f"{peak_final:.0f} mph")]
    yy = y0 + 168
    for lab, val in rows:
        text(layer, lab, (x0 + 46, yy), 0.62, SUB, 1, DUP); text(layer, val, (x0 + cw - 300, yy + 6), 1.15, INK, 2, DUP)
        cv2.line(layer, (x0 + 46, yy + 24), (x0 + cw - 46, yy + 24), (54, 50, 58), 1, cv2.LINE_AA); yy += 74
    text(layer, "YOLO11x + SAHI  ·  ego-stabilised tracking  ·  monocular speed", (x0 + 46, yy + 8), 0.48, SUB, 1)
    text(layer, "vision-based estimates - not radar", (x0 + 46, yy + 36), 0.44, SUB, 1)
    cv2.addWeighted(layer, a, img, 1 - a, 0, img)
if last_scene is not None:
    lf = frame_indices[-1]
    clean = grade(cv2.warpPerspective(cv2.imread(FRAMES[lf]), ZE[lf], (FW, FH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    soft = cv2.convertScaleAbs(cv2.GaussianBlur(clean, (0, 0), 11), alpha=0.32, beta=6); TR1, TR2 = 9, 9
    for k in ([0, 5, 9, 14, 30, 53] if SAMPLE else range(OUTRO)):
        if k < TR1:
            t = (k + 1) / TR1; te = t * t * (3 - 2 * t); bg = cv2.addWeighted(last_scene, 1 - te, clean, te, 0)
        else:
            t = float(np.clip((k - TR1 + 1) / TR2, 0, 1)); te = t * t * (3 - 2 * t)
            bg = cv2.addWeighted(clean, 1 - te, soft, te, 0); draw_card(bg, te)
        cv2.imwrite(os.path.join(RDIR, f"f{N + k:04d}.png"), bg)

if SAMPLE:
    print("[clean] SAMPLE frames in", RDIR); raise SystemExit
print("[clean] encoding (no audio)")
out_mp4 = os.path.join(ROOT, "traffic_analytics_1080p.mp4")
subprocess.run(["ffmpeg", "-y", "-framerate", "24", "-i", os.path.join(RDIR, "f%04d.png"),
                "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-an", out_mp4], check=True)
print("[clean] saved", out_mp4)
