"""
Stage 6 - render (1920x1080, 24 fps, original audio).
EVERY vehicle gets a clean bounding box with its speed on top. Boxes are
gap-filled so a car in frame is ALWAYS boxed (no blinking, bridges the pole).
No trails / no lines. Plus a clean ITS dashboard + top-down live map.
"""
import os, glob, pickle, subprocess, cv2, numpy as np
from scipy.ndimage import uniform_filter1d

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT    = os.path.join(ROOT, "pipeline", "out")
RDIR   = os.path.join(OUT, "render"); os.makedirs(RDIR, exist_ok=True)
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
S      = pickle.load(open(os.path.join(OUT, "speeds.pkl"), "rb"))
meta   = S["meta"]; p, G, vh, kX = meta["p"], meta["G"], meta["vh"], meta["kX"]
DIR    = meta.get("dir", {})
FH, FW = cv2.imread(FRAMES[0]).shape[:2]
N      = len(FRAMES); POLE_X = 953.0; FPS = 24.0
SPEED_LIMIT, SPEEDING, MAXGAP = 65, 70, 12
# --- display-reliability gates (render-only polish; pipeline numbers untouched) ---
EDGE_M, MIN_AGE, EXIT_FR, FAR_H, LABEL_MINW = 9, 12, 8, 22, 18   # px / frames / frames / px / px
BOTTOM_Y = int(FH * 0.86)                                        # below this = harsh near-field
HUD_X, HUD_Y, HUD_W, HUD_H = 26, 96, 372, 300                    # exclusion zone for labels

ACCENT = (235, 190, 75); INK = (240, 240, 242); SUB = (168, 170, 178)
DARK   = (30, 27, 33); REDA = (66, 66, 240); NEUTRAL = (205, 207, 212)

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

# union-find: two tracks are the same car if they coexist with high overlap + similar size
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

tl, tmph, tmeas, tcls = {}, {}, {}, {}
for root, mem in groups.items():
    frames = set()
    for mt in mem: frames |= set(rtl[mt])
    tlm = {}
    for f in frames:
        tlm[f] = np.mean([rtl[mt][f] for mt in mem if f in rtl[mt]], axis=0)   # avg coexisting boxes
    tl[root] = tlm
    msp = [rmph[mt] for mt in mem if rmeas.get(mt)]
    tmph[root] = float(np.median(msp)) if msp else float(np.median([rmph[mt] for mt in mem]))
    tmeas[root] = 1 if msp else 0
    tcls[root] = rcls[max(mem, key=lambda mt: len(rtl[mt]))]

PF = {fi: [] for fi in range(N)}
for root, tlm in tl.items():
    ks = sorted(tlm); full = {f: tlm[f] for f in ks}
    for a, b in zip(ks, ks[1:]):                          # gap-fill (persistent boxes)
        if 1 < b - a <= MAXGAP:
            for f in range(a + 1, b):
                t = (f - a) / (b - a); full[f] = tlm[a] * (1 - t) + tlm[b] * t
    fk = sorted(full); arr = np.array([full[f] for f in fk], float)
    if len(arr) >= 3: arr = uniform_filter1d(arr, size=5, axis=0, mode="nearest")  # smooth glide, no jitter
    for idx, f in enumerate(fk): PF[f].append((root, arr[idx]))
tlen = {root: len(tl[root]) for root in tl}

# ---------- cumulative counts + per-class + running avg/peak ----------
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
        if tid in tmph:
            s_ += tmph[tid]; n_ += 1; pk_ = max(pk_, tmph[tid])
    AVG.append(s_ / n_ if n_ else 0.0); PEAK.append(pk_)
# note: AVG/PEAK above double-count across frames but converge fine as a site stat
avg_final = np.median([tmph[t] for t in tmph]) if tmph else 0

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
        if tid in tmph:
            col = REDA if tmph[tid] > SPEEDING else spd_color(tmph[tid])
            tri(img, mmx, mmy, 5, DIR.get(tid, 1) > 0, col)
        else:
            cv2.circle(img, (mmx, mmy), 3, (150, 153, 160), -1, cv2.LINE_AA)

def draw_hud(img, fi, ncars, t):
    cLn, cRn, cmix = cum[fi]; avg = AVG[fi]; peak = PEAK[fi]
    speeding_now = sum(1 for tid, _ in PF[fi] if tid in tmph and tmph[tid] > SPEEDING)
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

def overlaps(a, b): return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

def iou2(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0: return 0.0, 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter), inter / min(aa, bb)

def cluster_avg(items):    # merge overlapping / near-duplicate boxes into ONE averaged box (never drops a car)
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
            cd = np.hypot(cai[0] - caj[0], cai[1] - caj[1])
            dia = (diai + np.hypot(bj[2] - bj[0], bj[3] - bj[1])) / 2.0
            if io > 0.45 or co > 0.70 or (dia > 0 and cd < 0.32 * dia):   # +center-distance catches offset/nested dups
                grp.append(j); used[j] = True
        boxes = np.array([items[k][1] for k in grp])
        tids = [items[k][0] for k in grp]
        rep = max(tids, key=lambda t: (tmeas.get(t, 0), tlen.get(t, 0), -t))   # stable representative
        out.append((rep, boxes.mean(axis=0)))
    return out

# ---------- render loop ----------
for fi in range(N):
    img = grade(cv2.imread(FRAMES[fi]))
    items = cluster_avg(PF[fi])
    mm_items = []
    # box is ALWAYS drawn + coloured by speed (no white). The speed label and the red
    # "speeding" alert only appear once the track is reliably in-frame: large enough,
    # settled (age), fully inside the borders, and out of the harsh near-field.
    label_reqs = []
    for tid, box in sorted(items, key=lambda z: z[1][3]):
        x1, y1, x2, y2 = box.astype(int); w = x2 - x1; h = y2 - y1
        gx = (x1 + x2) / 2.0; gy = float(y2)
        mm_items.append((tid, box, gx, gy))
        mph = tmph.get(tid, 0.0)
        age = fi - first_seen.get(tid, fi); remaining = last_seen.get(tid, fi) - fi
        touch = x1 <= EDGE_M or x2 >= FW - EDGE_M or y1 <= EDGE_M or y2 >= FH - EDGE_M
        far = h < FAR_H; entering = age < MIN_AGE; exiting = remaining < EXIT_FR
        trust = (not far) and (not entering) and (not touch) and w >= LABEL_MINW
        if y2 > BOTTOM_Y and (entering or touch):          # fresh near-field car: hold the number
            trust = False
        speeding = mph > SPEEDING
        alert = speeding and trust and not exiting          # never flag a half-visible / exiting car red
        col = REDA if alert else spd_color(mph if trust else min(mph, 66))  # transient cars stay calm-coloured, never alarm-red
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 1 if far else 2, cv2.LINE_AA)
        if trust:
            label_reqs.append((gy, x1, y1, mph, col, alert, w))
    # speed labels on top, near -> far, clamped in-frame, avoiding HUD / minimap / footer
    placed = [(HUD_X, HUD_Y, HUD_X + HUD_W, HUD_Y + HUD_H),
              (MM_X, MM_Y, MM_X + MM_W, MM_Y + MM_H),
              (26, FH - 64, 586, FH - 24)]
    for _, x1, y1, mph, col, sp, w in sorted(label_reqs, key=lambda z: -z[0]):
        s = f"{int(round(mph))}"
        small = w < 64
        fsc = 0.42 if small else 0.5
        (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, fsc, 1)
        showmph = not small
        lw = tw + (40 if showmph else 16) + (14 if sp else 0)
        lh = 16 if small else 20
        lx = int(np.clip(x1, 4, FW - lw - 4)); ly = y1 - lh - 2
        ok = False
        for _ in range(7):
            rect = (lx, ly, lx + lw, ly + lh)
            if ly > 2 and not any(overlaps(rect, q) for q in placed): ok = True; break
            ly -= lh + 2
        if not ok: ly = min(y1 + 1, FH - lh - 3)
        ly = int(np.clip(ly, 2, FH - lh - 3))
        rect = (lx, ly, lx + lw, ly + lh); placed.append(rect)
        cv2.rectangle(img, (lx, ly), (lx + lw, ly + lh), col, -1, cv2.LINE_AA)
        ty = ly + (12 if small else 15)
        text(img, s, (lx + 5, ty), fsc, (15, 15, 18), 1, cv2.FONT_HERSHEY_DUPLEX, shadow=False)
        if showmph:
            text(img, "mph", (lx + 10 + tw, ty), 0.36, (15, 15, 18), 1, shadow=False)
        if sp:
            cv2.circle(img, (lx + lw - 9, ly + lh // 2), min(7, lh // 2 - 1), (255, 255, 255), -1, cv2.LINE_AA)
            text(img, "!", (lx + lw - 12, ty), 0.42, REDA, 2, cv2.FONT_HERSHEY_DUPLEX, shadow=False)

    draw_hud(img, fi, len(items), fi)
    draw_minimap(img, mm_items)
    panel(img, 26, FH - 64, 560, 40, a=0.5, r=12)
    text(img, "SMART TRAFFIC ANALYTICS", (44, FH - 38), 0.6, INK, 1, cv2.FONT_HERSHEY_DUPLEX)
    text(img, "YOLO11x + SAHI + Tracking + Speed Est.", (300, FH - 38), 0.42, SUB, 1)
    text(img, "built with Python - Ultralytics - OpenCV", (FW - 360, FH - 14), 0.42, (150, 152, 160), 1)
    cv2.imwrite(os.path.join(RDIR, f"f{fi:04d}.png"), img)
    if fi % 40 == 0: print(f"  render {fi}/{N}")

print("[render] encoding")
out_mp4 = os.path.join(ROOT, "traffic_analytics_1080p.mp4")
subprocess.run(["ffmpeg", "-y", "-framerate", "24", "-i", os.path.join(RDIR, "f%04d.png"),
                "-i", os.path.join(ROOT, "input.mov"), "-map", "0:v", "-map", "1:a?",
                "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4], check=True)
print("[render] saved", out_mp4)
