"""
Stage E - Polished 1080p overlay renderer.
Boxes (speed-colored), speed pills, fading motion trails glued to the moving
ground, HUD (live count / avg speed / cumulative tracked), title + footer bars,
speed legend. Outputs annotated frames; encode.py muxes to MP4 with audio.
Usage:  python render.py            -> render all frames
        python render.py --one 95   -> preview a single frame to out/preview.jpg
"""
import os, sys, glob, pickle, numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "pipeline", "out")
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
RENDER_DIR = os.path.join(OUT, "render"); os.makedirs(RENDER_DIR, exist_ok=True)
UP = 1.5                                   # 1280x720 -> 1920x1080
W, H = 1920, 1080
TRAIL = 14

homs  = np.load(os.path.join(OUT, "homs.npy"))
invh  = [np.linalg.inv(homs[i]) for i in range(len(homs))]
data  = pickle.load(open(os.path.join(OUT, "speeds.pkl"), "rb"))
trk   = pickle.load(open(os.path.join(OUT, "tracks2.pkl"), "rb"))
rpay  = data["render"]          # per frame: [id,x1,y1,x2,y2,cls,kmh,reliable]

# per-track stabilized trail points
trails = {}
for fi, rows in enumerate(trk):
    for r in rows.reshape(-1, 9):
        tid = int(r[0])
        if tid > 0:
            trails.setdefault(tid, []).append((fi, r[7], r[8]))

ACCENT = (60, 180, 255)     # amber (BGR)
WHITE  = (240, 240, 240)
DIM    = (170, 170, 170)
FONT   = cv2.FONT_HERSHEY_SIMPLEX
FONT2  = cv2.FONT_HERSHEY_DUPLEX

def spd_color(k):
    t = max(0.0, min(1.0, k / 80.0))
    hsv = np.uint8([[[int(120*(1-t)), 210, 255]]])
    b = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0,0]
    return int(b[0]), int(b[1]), int(b[2])

def text(img, s, org, scale=0.6, color=WHITE, thick=1, font=FONT, shadow=True):
    if shadow:
        cv2.putText(img, s, (org[0]+1, org[1]+1), font, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)

def panel(img, x, y, w, h, alpha=0.5, col=(22,22,26)):
    x2, y2 = x+w, y+h
    sub = img[y:y2, x:x2]
    rect = np.full_like(sub, col)
    img[y:y2, x:x2] = cv2.addWeighted(sub, 1-alpha, rect, alpha, 0)
    cv2.rectangle(img, (x,y), (x2,y2), (70,70,80), 1, cv2.LINE_AA)

def rrect(img, p1, p2, color, thick, r=6):
    x1,y1 = p1; x2,y2 = p2
    cv2.line(img,(x1+r,y1),(x2-r,y1),color,thick,cv2.LINE_AA)
    cv2.line(img,(x1+r,y2),(x2-r,y2),color,thick,cv2.LINE_AA)
    cv2.line(img,(x1,y1+r),(x1,y2-r),color,thick,cv2.LINE_AA)
    cv2.line(img,(x2,y1+r),(x2,y2-r),color,thick,cv2.LINE_AA)
    cv2.ellipse(img,(x1+r,y1+r),(r,r),180,0,90,color,thick,cv2.LINE_AA)
    cv2.ellipse(img,(x2-r,y1+r),(r,r),270,0,90,color,thick,cv2.LINE_AA)
    cv2.ellipse(img,(x1+r,y2-r),(r,r),90,0,90,color,thick,cv2.LINE_AA)
    cv2.ellipse(img,(x2-r,y2-r),(r,r),0,0,90,color,thick,cv2.LINE_AA)

# cumulative unique tracked ids over time
seen = set(); cum = []
for fi, rows in enumerate(rpay):
    for r in rows.reshape(-1, 8):
        if int(r[0]) > 0: seen.add(int(r[0]))
    cum.append(len(seen))

def render_frame(fi):
    img = cv2.resize(cv2.imread(FRAMES[fi]), (W, H), interpolation=cv2.INTER_CUBIC)
    rows = rpay[fi].reshape(-1, 8)
    IH = invh[fi]

    # ---- trails (reliable moving only) ----
    for r in rows:
        tid, kmh, rel = int(r[0]), r[6], int(r[7])
        if tid <= 0 or not rel or kmh < 6: continue
        pts = [p for p in trails.get(tid, []) if fi-TRAIL <= p[0] <= fi]
        if len(pts) < 3: continue
        col = spd_color(kmh)
        for j in range(1, len(pts)):
            (_, sx0, sy0), (_, sx1, sy1) = pts[j-1], pts[j]
            if np.hypot(sx1-sx0, sy1-sy0) > 45:        # teleport -> skip segment
                continue
            q0 = IH @ np.array([sx0, sy0, 1.0]); q0 = q0[:2]/q0[2]
            q1 = IH @ np.array([sx1, sy1, 1.0]); q1 = q1[:2]/q1[2]
            a = j / len(pts)
            cv2.line(img, (int(q0[0]*UP), int(q0[1]*UP)),
                     (int(q1[0]*UP), int(q1[1]*UP)),
                     tuple(int(c*a) for c in col), max(1, int(3*a)), cv2.LINE_AA)

    # ---- boxes + speed pills ----
    nveh = len(rows); mv = []
    for r in rows:
        tid = int(r[0]); x1,y1,x2,y2 = (r[1]*UP, r[2]*UP, r[3]*UP, r[4]*UP)
        kmh, rel = r[6], int(r[7])
        x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
        if rel and kmh >= 6:
            col = spd_color(kmh); mv.append(kmh)
            rrect(img, (x1,y1), (x2,y2), col, 2, r=5)
            lbl = f"{kmh:.0f}"
            (tw, th), _ = cv2.getTextSize(lbl, FONT, 0.48, 1)
            px, py = x1, max(0, y1-th-6)
            cv2.rectangle(img, (px, py), (px+tw+8, py+th+5), col, -1)
            cv2.putText(img, lbl, (px+4, py+th+2), FONT, 0.48, (0,0,0), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (x1,y1), (x2,y2), (180,180,185), 1, cv2.LINE_AA)

    # ---- top title bar ----
    panel(img, 0, 0, W, 64, alpha=0.55, col=(14,14,18))
    text(img, "AI TRAFFIC ANALYSIS", (24, 42), 0.95, WHITE, 1, FONT2)
    text(img, "Islamabad  -  Blue Area Expressway", (430, 40), 0.6, ACCENT, 1)

    # ---- HUD (top-right) ----
    hx, hy, hw, hh = W-330, 80, 310, 122
    panel(img, hx, hy, hw, hh, alpha=0.5)
    avg = np.mean(mv) if mv else 0.0
    text(img, "LIVE METRICS", (hx+14, hy+24), 0.5, ACCENT, 1)
    text(img, f"Vehicles in frame", (hx+14, hy+50), 0.5, DIM, 1)
    text(img, f"{nveh}",            (hx+220, hy+50), 0.6, WHITE, 1)
    text(img, f"Avg speed",         (hx+14, hy+76), 0.5, DIM, 1)
    text(img, f"{avg:.0f} km/h",    (hx+220, hy+76), 0.6, WHITE, 1)
    text(img, f"Total tracked",     (hx+14, hy+102), 0.5, DIM, 1)
    text(img, f"{cum[fi]}",         (hx+220, hy+102), 0.6, WHITE, 1)

    # ---- speed legend (bottom-left) ----
    lx, ly, lw = 24, H-70, 220
    for i in range(lw):
        cv2.line(img, (lx+i, ly), (lx+i, ly+12), spd_color(i/lw*80), 1)
    cv2.rectangle(img, (lx,ly), (lx+lw,ly+12), (80,80,80), 1)
    text(img, "0", (lx-2, ly+30), 0.42, DIM, 1)
    text(img, "40", (lx+lw//2-8, ly+30), 0.42, DIM, 1)
    text(img, "80+ km/h", (lx+lw-46, ly+30), 0.42, DIM, 1)

    # ---- footer credit ----
    panel(img, 0, H-26, W, 26, alpha=0.5, col=(14,14,18))
    text(img, "VisDrone-YOLOv8l + SAHI  -  Kalman/SORT tracking  -  ego-motion homography speed (estimates +/-15%)",
         (24, H-9), 0.42, DIM, 1)
    return img

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--one":
        fi = int(sys.argv[2])
        cv2.imwrite(os.path.join(OUT, "preview.jpg"), render_frame(fi))
        print("wrote preview.jpg for frame", fi)
    else:
        for fi in range(len(FRAMES)):
            cv2.imwrite(os.path.join(RENDER_DIR, f"anno_{fi:04d}.png"), render_frame(fi))
            if fi % 30 == 0: print("rendered", fi)
        print("done rendering", len(FRAMES), "frames")
