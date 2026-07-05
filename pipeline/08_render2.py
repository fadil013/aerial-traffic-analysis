"""
Stage 8 - render v2  ->  traffic_analytics_2.mp4   (does NOT touch v1 / 06_render.py)

Everything v1 has (gap-filled boxes, per-car speed, speeding alerts, HUD, live map,
display-confidence gating) PLUS:
  * 48 fps  - motion-interpolated backgrounds (ffmpeg minterpolate) + time-continuous
              track interpolation, so motion is genuinely smoother (not duped frames).
  * ALPR    - real plate reads from stage 7 shown as tags on the car (only where the
              OCR actually read them - never fabricated) + a live "PLATE ENHANCE"
              panel that zooms the actual plate pixels with the recognised string.
Backgrounds are read from the bg48/ dir produced by minterpolate.
"""
import os, glob, pickle, subprocess, cv2, numpy as np
from scipy.ndimage import uniform_filter1d

ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT   = os.path.join(ROOT, "pipeline", "out")
RDIR  = os.path.join(OUT, "render2"); os.makedirs(RDIR, exist_ok=True)
BGDIR = r"C:\Users\MUHAMM~1\AppData\Local\Temp\claude\C--Users-Muhammad-Fadil-Falak-Desktop-Remote-Cars\369eaffd-b8fd-4306-ac18-8e0ef176f9b8\scratchpad\bg48"
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
BG     = sorted(glob.glob(os.path.join(BGDIR, "bg_*.png")))
S      = pickle.load(open(os.path.join(OUT, "speeds.pkl"), "rb"))
PLATES = pickle.load(open(os.path.join(OUT, "plates.pkl"), "rb"))
meta   = S["meta"]; p, G, vh, kX = meta["p"], meta["G"], meta["vh"], meta["kX"]
DIR    = meta.get("dir", {})
FH, FW = cv2.imread(FRAMES[0]).shape[:2]
N      = len(FRAMES); POLE_X = 953.0; OUT_FPS = 48.0
SPEED_LIMIT, SPEEDING, MAXGAP = 65, 70, 12
EDGE_M, MIN_AGE, EXIT_FR, FAR_H, LABEL_MINW = 9, 12, 8, 22, 18
BOTTOM_Y = int(FH * 0.86)
HUD_X, HUD_Y, HUD_W, HUD_H = 26, 96, 372, 326

ACCENT = (235, 190, 75); INK = (240, 240, 242); SUB = (168, 170, 178)
DARK   = (30, 27, 33); REDA = (66, 66, 240); NEUTRAL = (205, 207, 212)
PLT_FILL = (52, 36, 18); PLT_EDGE = (235, 205, 95); PLT_TXT = (255, 255, 255)

def spd_color(mph):
    t = float(np.clip(mph / 85.0, 0, 1))
    hsv = np.uint8([[[int((1 - t) * 60), 225, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])

def grade(img):
    img = cv2.convertScaleAbs(img, alpha=1.06, beta=-6)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.10, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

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

def panel(img, x, y, w, h, a=0.62, r=16):
    fill_rrect(img, (x, y), (x + w, y + h), DARK, a, r); rrect(img, (x, y), (x + w, y + h), (66, 62, 70), 1, r)
    cv2.line(img, (x + 16, y), (x + 60, y), ACCENT, 2, cv2.LINE_AA)

def tri(img, cx, cy, s, up, color):
    pts = (np.array([[0, -s], [s, s], [-s, s]]) if up else np.array([[0, s], [s, -s], [-s, -s]]))
    cv2.fillConvexPoly(img, (pts + [cx, cy]).astype(np.int32), color, cv2.LINE_AA)

# ---------- merge fragmented/duplicate tracks -> gap-fill -> temporal-smooth ----------
rtl, rmph, rmeas, rcls = {}, {}, {}, {}
for fi, rows in enumerate(S["frames"]):
    for r in rows:
        tid = int(r[0]); rtl.setdefault(tid, {})[fi] = r[1:5].astype(float)
        rcls[tid] = int(r[5]); rmph[tid] = float(r[6]); rmeas[tid] = int(r[7])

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
            if np.median(ius) > 0.38 and np.median(srt) > 0.7:
                par[_find(A)] = _find(B)
groups = {}
for t in rtl: groups.setdefault(_find(t), []).append(t)

tl, tmph, tmeas, tcls, tplate = {}, {}, {}, {}, {}
for root, mem in groups.items():
    frames = set()
    for mt in mem: frames |= set(rtl[mt])
    tlm = {f: np.mean([rtl[mt][f] for mt in mem if f in rtl[mt]], axis=0) for f in frames}
    tl[root] = tlm
    msp = [rmph[mt] for mt in mem if rmeas.get(mt)]
    tmph[root] = float(np.median(msp)) if msp else float(np.median([rmph[mt] for mt in mem]))
    tmeas[root] = 1 if msp else 0
    tcls[root] = rcls[max(mem, key=lambda mt: len(rtl[mt]))]
    # carry the best plate read among the merged members
    best = None
    for mt in mem:
        pr = PLATES.get(mt)
        if pr and pr.get("text"):
            if best is None or pr["conf"] > best["conf"]: best = pr
    tplate[root] = best   # dict or None

# per-track CONTINUOUS timeline (gap-filled + smoothed) for sub-frame interpolation
track_tl = {}
for root, tlm in tl.items():
    ks = sorted(tlm); full = {f: tlm[f] for f in ks}
    for a, b in zip(ks, ks[1:]):
        if 1 < b - a <= MAXGAP:
            for f in range(a + 1, b):
                t = (f - a) / (b - a); full[f] = tlm[a] * (1 - t) + tlm[b] * t
    fk = sorted(full); arr = np.array([full[f] for f in fk], float)
    if len(arr) >= 3: arr = uniform_filter1d(arr, size=5, axis=0, mode="nearest")
    track_tl[root] = (np.array(fk, float), arr)
tlen = {root: len(tl[root]) for root in tl}
first_seen = {tid: fk[0] for tid, (fk, _) in track_tl.items()}
last_seen  = {tid: fk[-1] for tid, (fk, _) in track_tl.items()}
side = {tid: ("L" if track_tl[tid][1][0][0] < POLE_X else "R") for tid in track_tl}

def items_at(fc):
    out = []
    for tid, (fk, arr) in track_tl.items():
        if fk[0] - 1e-6 <= fc <= fk[-1] + 1e-6:
            box = np.array([np.interp(fc, fk, arr[:, c]) for c in range(4)])
            out.append((tid, box))
    return out

# ---------- cumulative counts + running avg/peak (integer frames) ----------
seen_at = {}
for tid in sorted(first_seen, key=lambda k: first_seen[k]):
    seen_at.setdefault(int(first_seen[tid]), []).append(tid)
cum, cL, cR, cc = [], 0, 0, {2: 0, 3: 0, 5: 0, 7: 0}
for fi in range(N):
    for tid in seen_at.get(fi, []):
        if side[tid] == "L": cL += 1
        else: cR += 1
        cc[tcls[tid]] = cc.get(tcls[tid], 0) + 1
    cum.append((cL, cR, dict(cc)))
AVG, s_, n_, pk_ = [], 0.0, 0, 0.0
for fi in range(N):
    for tid, _ in [(t, 0) for t in track_tl if first_seen[t] <= fi <= last_seen[t]]:
        s_ += tmph[tid]; n_ += 1; pk_ = max(pk_, tmph[tid])
    AVG.append((s_ / n_ if n_ else 0.0, pk_))
N_PLATES = sum(1 for r in PLATES.values() if r.get("text") and r.get("state") == "confirmed")

# ---------- minimap ----------
DV_NEAR, DV_FAR = 900.0, 130.0; DP_LO, DP_HI = 1.0 / DV_NEAR, 1.0 / DV_FAR
def dnorm(gy):
    dp = 1.0 / np.clip(gy - vh, DV_FAR, DV_NEAR); return float(np.clip((dp - DP_LO) / (DP_HI - DP_LO), 0, 1))
MM_W, MM_H = 262, 380; MM_X, MM_Y = FW - MM_W - 26, 96
def draw_minimap(img, items):
    panel(img, MM_X, MM_Y, MM_W, MM_H, a=0.66)
    text(img, "LIVE MAP", (MM_X + 18, MM_Y + 28), 0.56, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    rx, ry, rw, rh = MM_X + 22, MM_Y + 46, MM_W - 44, MM_H - 66
    fill_rrect(img, (rx, ry), (rx + rw, ry + rh), (40, 37, 44), 0.9, 10)
    cmid = rx + rw // 2
    cv2.line(img, (cmid, ry + 4), (cmid, ry + rh - 4), (78, 150, 200), 1, cv2.LINE_AA)
    text(img, "near", (rx + 6, ry + rh - 6), 0.38, SUB, 1, shadow=False); text(img, "far", (rx + 6, ry + 15), 0.38, SUB, 1, shadow=False)
    for tid, box, gx, gy in items:
        mmx = int(np.clip(cmid + (gx - POLE_X) * (rw * 0.5) / 980.0, rx + 4, rx + rw - 4))
        mmy = int(np.clip(ry + (1 - dnorm(gy)) * rh, ry + 4, ry + rh - 4))
        col = REDA if tmph.get(tid, 0) > SPEEDING else spd_color(tmph.get(tid, 0))
        tri(img, mmx, mmy, 5, DIR.get(tid, 1) > 0, col)

def draw_hud(img, fi, ncars, t):
    cLn, cRn, cmix = cum[fi]; avg, peak = AVG[fi]
    speeding_now = sum(1 for tid, _ in [(x, 0) for x in track_tl if first_seen[x] <= fi <= last_seen[x]] if tmph.get(tid, 0) > SPEEDING)
    HX, HY, HW, HH = HUD_X, HUD_Y, HUD_W, HUD_H; panel(img, HX, HY, HW, HH, a=0.64)
    pr = 5 + int(2 * (0.5 + 0.5 * np.sin(t * 0.5))); cv2.circle(img, (HX + 24, HY + 24), pr, REDA, -1, cv2.LINE_AA)
    text(img, "LIVE", (HX + 36, HY + 29), 0.5, REDA, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "SMART TRAFFIC ANALYTICS", (HX + 92, HY + 29), 0.56, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    cv2.line(img, (HX + 18, HY + 42), (HX + HW - 18, HY + 42), (70, 66, 74), 1)
    text(img, f"{cLn + cRn}", (HX + 18, HY + 96), 1.5, ACCENT, 2, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "VEHICLES TRACKED", (HX + 150, HY + 78), 0.42, SUB, 1); text(img, f"in frame: {ncars}", (HX + 150, HY + 100), 0.46, INK, 1)
    acol = REDA if avg > SPEEDING else spd_color(avg)
    text(img, (f"{avg:4.0f}" if avg >= 1 else "  --"), (HX + 18, HY + 152), 1.2, acol, 2, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "mph  AVG SPEED", (HX + 140, HY + 138), 0.46, SUB, 1); text(img, f"speed limit  {SPEED_LIMIT}", (HX + 140, HY + 160), 0.44, INK, 1)
    sc = REDA if speeding_now else INK
    text(img, "SPEEDING NOW", (HX + 18, HY + 192), 0.42, SUB, 1); text(img, f"{speeding_now}", (HX + 152, HY + 196), 0.62, sc, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "PEAK", (HX + 210, HY + 192), 0.42, SUB, 1); text(img, f"{peak:.0f} mph", (HX + 262, HY + 196), 0.5, ACCENT, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "DIRECTION", (HX + 18, HY + 228), 0.42, SUB, 1)
    text(img, f"<  {cLn}", (HX + 130, HY + 232), 0.62, (235, 200, 120), 1, cv2.FONT_HERSHEY_DUPLEX); text(img, f"{cRn}  >", (HX + 248, HY + 232), 0.62, (150, 235, 170), 1, cv2.FONT_HERSHEY_DUPLEX)
    cx = HX + 18
    for cid, lab, col in [(2, "CARS", (120, 235, 120)), (7, "TRUCKS", (60, 175, 255)), (5, "BUS", (70, 70, 240))]:
        cv2.rectangle(img, (cx, HY + 258), (cx + 12, HY + 270), col, -1); text(img, f"{lab} {cmix.get(cid, 0)}", (cx + 18, HY + 269), 0.42, INK, 1); cx += 118
    cv2.line(img, (HX + 18, HY + 284), (HX + HW - 18, HY + 284), (70, 66, 74), 1)
    cv2.rectangle(img, (HX + 18, HY + 296), (HX + 30, HY + 308), PLT_EDGE, -1)
    text(img, "PLATES READ (ALPR)", (HX + 38, HY + 307), 0.42, SUB, 1); text(img, f"{N_PLATES}", (HX + 250, HY + 308), 0.6, PLT_EDGE, 1, cv2.FONT_HERSHEY_DUPLEX)

def overlaps(a, b): return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

def iou2(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0: return 0.0, 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter), inter / min(aa, bb)

def cluster_avg(items):
    n = len(items); used = [False] * n; out = []
    for i in range(n):
        if used[i]: continue
        grp = [i]; used[i] = True
        bi = items[i][1]; cai = ((bi[0] + bi[2]) / 2.0, (bi[1] + bi[3]) / 2.0)
        diai = np.hypot(bi[2] - bi[0], bi[3] - bi[1])
        for j in range(i + 1, n):
            if used[j]: continue
            bj = items[j][1]; io, co = iou2(bi, bj)
            caj = ((bj[0] + bj[2]) / 2.0, (bj[1] + bj[3]) / 2.0)
            cd = np.hypot(cai[0] - caj[0], cai[1] - caj[1]); dia = (diai + np.hypot(bj[2] - bj[0], bj[3] - bj[1])) / 2.0
            if io > 0.45 or co > 0.70 or (dia > 0 and cd < 0.32 * dia):
                grp.append(j); used[j] = True
        boxes = np.array([items[k][1] for k in grp]); tids = [items[k][0] for k in grp]
        rep = max(tids, key=lambda t: (tmeas.get(t, 0), tlen.get(t, 0), -t))
        out.append((rep, boxes.mean(axis=0)))
    return out

def plate_box(box, frac):
    x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1; a, b, c, d = frac
    return [x1 + a * w, y1 + b * h, x1 + c * w, y1 + d * h]

def draw_plate_tag(img, box, pr, placed):
    x1, y1, x2, y2 = box.astype(int); txt = pr["text"]; conf = pr["conf"]; tent = pr["state"] == "tentative"
    show = txt + ("?" if tent else "")
    fsc = 0.5; (tw, th), _ = cv2.getTextSize(show, cv2.FONT_HERSHEY_DUPLEX, fsc, 1)
    lw = tw + 18; lh = 22; cxm = (x1 + x2) // 2
    lx = int(np.clip(cxm - lw // 2, 4, FW - lw - 4)); ly = int(np.clip(y2 + 4, 2, FH - lh - 3))
    for _ in range(5):
        if not any(overlaps((lx, ly, lx + lw, ly + lh), q) for q in placed): break
        ly += lh + 3
    ly = int(np.clip(ly, 2, FH - lh - 3)); placed.append((lx, ly, lx + lw, ly + lh))
    fill_rrect(img, (lx, ly), (lx + lw, ly + lh), PLT_FILL, 0.86 if not tent else 0.7, 6)
    rrect(img, (lx, ly), (lx + lw, ly + lh), PLT_EDGE if not tent else (120, 150, 170), 1, 6)
    text(img, show, (lx + 9, ly + 16), fsc, PLT_TXT, 1, cv2.FONT_HERSHEY_DUPLEX, shadow=False)

# featured-plate ENHANCE panel
EP_W, EP_H = 338, 188; EP_X, EP_Y = FW - EP_W - 26, FH - EP_H - 60
def draw_enhance(img, featured, t):
    panel(img, EP_X, EP_Y, EP_W, EP_H, a=0.7)
    text(img, "PLATE ENHANCE", (EP_X + 18, EP_Y + 28), 0.56, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "ALPR", (EP_X + EP_W - 70, EP_Y + 28), 0.5, PLT_EDGE, 1, cv2.FONT_HERSHEY_DUPLEX)
    vx, vy, vw, vh2 = EP_X + 18, EP_Y + 40, 150, EP_H - 58
    fill_rrect(img, (vx, vy), (vx + vw, vy + vh2), (18, 16, 20), 0.95, 8)
    if featured is not None:
        patch, txt, conf, tent = featured
        ph, pw = patch.shape[:2]; scale = min(vw / pw, vh2 / ph)
        rp = cv2.resize(patch, (max(1, int(pw * scale)), max(1, int(ph * scale))), interpolation=cv2.INTER_NEAREST)
        oy = vy + (vh2 - rp.shape[0]) // 2; ox = vx + (vw - rp.shape[1]) // 2
        img[oy:oy + rp.shape[0], ox:ox + rp.shape[1]] = rp
        sy = vy + int((vh2 - 2) * (0.5 + 0.5 * np.sin(t * 2.2)))   # live scan line
        cv2.line(img, (vx + 2, sy), (vx + vw - 2, sy), (90, 220, 120), 1, cv2.LINE_AA)
        rrect(img, (vx, vy), (vx + vw, vy + vh2), PLT_EDGE, 1, 8)
        dx = vx + vw + 16
        text(img, "READ", (dx, vy + 18), 0.44, SUB, 1)
        text(img, (txt if txt else "- - - -"), (dx, vy + 52), 0.82, PLT_TXT if txt else SUB, 2, cv2.FONT_HERSHEY_DUPLEX)
        bw = EP_X + EP_W - 18 - dx; bx2 = dx + int(bw * float(np.clip(conf, 0, 1)))
        text(img, "CONFIDENCE", (dx, vy + 78), 0.4, SUB, 1)
        fill_rrect(img, (dx, vy + 86), (EP_X + EP_W - 18, vy + 96), (60, 56, 64), 0.9, 4)
        if txt: fill_rrect(img, (dx, vy + 86), (bx2, vy + 96), (90, 200, 110) if not tent else (60, 165, 230), 0.95, 4)
        st = ("CONFIRMED" if not tent else "LOW CONFIDENCE") if txt else "ANALYZING ROI..."
        scol = ((120, 235, 140) if not tent else (80, 180, 235)) if txt else SUB
        text(img, st, (dx, vy + 118), 0.44, scol, 1, cv2.FONT_HERSHEY_DUPLEX)
    else:
        text(img, "SCANNING...", (vx + vw + 16, vy + 40), 0.5, SUB, 1, cv2.FONT_HERSHEY_DUPLEX)
        sy = vy + int((vh2 - 2) * (0.5 + 0.5 * np.sin(t * 2.2)))
        cv2.line(img, (vx + 2, sy), (vx + vw - 2, sy), (90, 160, 120), 1, cv2.LINE_AA)

# ---------- render loop (48 fps, time-continuous) ----------
K = len(BG)
for k in range(K):
    fc = min(k / 2.0, N - 1.0); fi = int(round(fc)); fi = min(fi, N - 1)
    bg = cv2.imread(BG[k])
    if bg is None: continue
    img = grade(bg)
    items = cluster_avg(items_at(fc))
    mm_items, label_reqs, plate_draw = [], [], []
    featured = None; feat_key = (-1, -1.0)
    for tid, box in sorted(items, key=lambda z: z[1][3]):
        x1, y1, x2, y2 = box.astype(int); w = x2 - x1; h = y2 - y1
        gx = (x1 + x2) / 2.0; gy = float(y2)
        mm_items.append((tid, box, gx, gy))
        mph = tmph.get(tid, 0.0)
        age = fc - first_seen.get(tid, fc); remaining = last_seen.get(tid, fc) - fc
        touch = x1 <= EDGE_M or x2 >= FW - EDGE_M or y1 <= EDGE_M or y2 >= FH - EDGE_M
        far = h < FAR_H; entering = age < MIN_AGE; exiting = remaining < EXIT_FR
        trust = (not far) and (not entering) and (not touch) and w >= LABEL_MINW
        if y2 > BOTTOM_Y and (entering or touch): trust = False
        speeding = mph > SPEEDING
        alert = speeding and trust and not exiting
        col = REDA if alert else spd_color(mph if trust else min(mph, 66))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 1 if far else 2, cv2.LINE_AA)
        if trust:
            label_reqs.append((gy, x1, y1, mph, col, alert, w))
        pr = tplate.get(tid)
        has_read = bool(pr and pr.get("text"))
        if w >= 110 and not touch and not far:                       # near car -> ALPR scans its plate ROI
            frac = pr["frac"] if has_read else (0.14, 0.60, 0.86, 1.0)
            pb = np.array(plate_box(box, frac)).astype(int)
            cv2.rectangle(img, (pb[0], pb[1]), (pb[2], pb[3]), PLT_EDGE if has_read else (150, 140, 90), 1, cv2.LINE_AA)
            if has_read:
                plate_draw.append((tid, box, pr))
            key = (1 if has_read else 0, float(w * h))     # prefer a car with a real read, then nearest
            if key > feat_key:
                cx1, cy1 = max(0, pb[0]), max(0, pb[1]); cx2, cy2 = min(FW, pb[2]), min(FH, pb[3])
                if cx2 - cx1 > 6 and cy2 - cy1 > 4:
                    patch = bg[cy1:cy2, cx1:cx2].copy()
                    featured = (patch, pr["text"] if has_read else None,
                                pr["conf"] if has_read else 0.0,
                                bool(has_read and pr["state"] == "tentative")); feat_key = key
    # speed labels (top), clamped, avoiding HUD / minimap / footer / enhance panel
    placed = [(HUD_X, HUD_Y, HUD_X + HUD_W, HUD_Y + HUD_H), (MM_X, MM_Y, MM_X + MM_W, MM_Y + MM_H),
              (26, FH - 64, 586, FH - 24), (EP_X, EP_Y, EP_X + EP_W, EP_Y + EP_H)]
    for _, x1, y1, mph, col, sp, w in sorted(label_reqs, key=lambda z: -z[0]):
        s = f"{int(round(mph))}"; small = w < 64; fsc = 0.42 if small else 0.5
        (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, fsc, 1); showmph = not small
        lw = tw + (40 if showmph else 16) + (14 if sp else 0); lh = 16 if small else 20
        lx = int(np.clip(x1, 4, FW - lw - 4)); ly = y1 - lh - 2; ok = False
        for _ in range(7):
            rect = (lx, ly, lx + lw, ly + lh)
            if ly > 2 and not any(overlaps(rect, q) for q in placed): ok = True; break
            ly -= lh + 2
        if not ok: ly = min(y1 + 1, FH - lh - 3)
        ly = int(np.clip(ly, 2, FH - lh - 3)); placed.append((lx, ly, lx + lw, ly + lh))
        cv2.rectangle(img, (lx, ly), (lx + lw, ly + lh), col, -1, cv2.LINE_AA)
        ty = ly + (12 if small else 15)
        text(img, s, (lx + 5, ty), fsc, (15, 15, 18), 1, cv2.FONT_HERSHEY_DUPLEX, shadow=False)
        if showmph: text(img, "mph", (lx + 10 + tw, ty), 0.36, (15, 15, 18), 1, shadow=False)
        if sp:
            cv2.circle(img, (lx + lw - 9, ly + lh // 2), min(7, lh // 2 - 1), (255, 255, 255), -1, cv2.LINE_AA)
            text(img, "!", (lx + lw - 12, ty), 0.42, REDA, 2, cv2.FONT_HERSHEY_DUPLEX, shadow=False)
    # plate tags (bottom of car)
    for tid, box, pr in plate_draw:
        draw_plate_tag(img, box, pr, placed)

    draw_hud(img, fi, len(items), k * 0.5)
    draw_minimap(img, mm_items)
    draw_enhance(img, featured, k * 0.5)
    panel(img, 26, FH - 64, 560, 40, a=0.5, r=12)
    text(img, "SMART TRAFFIC ANALYTICS", (44, FH - 38), 0.6, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "YOLO11x + SAHI + Tracking + Speed + ALPR", (300, FH - 38), 0.42, SUB, 1)
    text(img, "48 fps  -  Python - Ultralytics - OpenCV - EasyOCR", (FW - 430, FH - 14), 0.42, (150, 152, 160), 1)
    cv2.imwrite(os.path.join(RDIR, f"f{k:04d}.png"), img)
    if k % 60 == 0: print(f"  render2 {k}/{K}")

print("[render2] encoding 48fps")
out_mp4 = os.path.join(ROOT, "traffic_analytics_2.mp4")
subprocess.run(["ffmpeg", "-y", "-framerate", "48", "-i", os.path.join(RDIR, "f%04d.png"),
                "-i", os.path.join(ROOT, "input.mov"), "-map", "0:v", "-map", "1:a?",
                "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4], check=True)
print("[render2] saved", out_mp4)
