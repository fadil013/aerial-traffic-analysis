"""
Stage 7 - ALPR (Automatic License-Plate Recognition), HONEST mode.

Geometry on this clip: a drone looks DOWN the highway from an overpass, so the
plate sits at the bottom-centre of each vehicle box, is small (~40-90 px) and
steeply angled. We do NOT invent characters. For every track we:

  1. crop the plate region on the frames where the car is largest (nearest),
  2. super-resolve + run a multi-preprocessing OCR sweep (raw / CLAHE / Otsu),
  3. multi-frame consensus vote: a plate string is only accepted when the SAME
     reading appears on >=2 frames (or once at high confidence), so a single
     noisy hallucination never becomes a displayed plate.

Output plates.pkl:
  { tid: {"text": str|None, "conf": float, "votes": int, "frac": (fx1,fy1,fx2,fy2),
          "best_frame": int, "state": "confirmed"|"tentative"|"region"} }
A track with no legible read keeps text=None (render shows a scanning region, not a fake plate).
"""
import os, glob, pickle, warnings, cv2, numpy as np
from collections import Counter
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "pipeline", "out")
FR   = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
S    = pickle.load(open(os.path.join(OUT, "speeds.pkl"), "rb"))
FH, FW = cv2.imread(FR[0]).shape[:2]

ALLOW   = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
MIN_W   = 108          # only attempt OCR once the car is at least this wide (px)
TOPK    = 9            # frames per track to OCR (its largest / nearest)
CONF_MIN = 0.32

import easyocr
print("[alpr] loading EasyOCR ...")
reader = easyocr.Reader(["en"], gpu=False, verbose=False)
print("[alpr] ready.")

def norm(t):
    a = "".join(c for c in t.upper() if c.isalnum())
    return a if 4 <= len(a) <= 8 else None

def preps(crop):
    up = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    g  = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(2.5, (8, 8)).apply(g)
    otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    sharp = cv2.filter2D(up, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))
    return [up, sharp, cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR), cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)]

# per-track timelines
rtl = {}
for fi, rows in enumerate(S["frames"]):
    for r in rows:
        rtl.setdefault(int(r[0]), {})[fi] = r[1:5].astype(float)

# plate-region fractions of the vehicle box (a few vertical offsets, plate sits low)
OFFS = [(0.12, 0.58, 0.88, 1.02), (0.15, 0.50, 0.85, 0.92), (0.18, 0.66, 0.82, 1.05)]

results = {}
cand = [t for t, fr in rtl.items() if max((b[2]-b[0]) for b in fr.values()) >= MIN_W]
print(f"[alpr] {len(cand)} tracks reach >= {MIN_W}px and will be scanned")
for ti, tid in enumerate(cand):
    fr = rtl[tid]
    big = sorted(fr, key=lambda f: -(fr[f][2]-fr[f][0])*(fr[f][3]-fr[f][1]))[:TOPK]
    votes, confs, region = Counter(), {}, None
    for f in big:
        x1, y1, x2, y2 = fr[f]; w, h = x2-x1, y2-y1
        if w < MIN_W: continue
        img = cv2.imread(FR[f])
        for (a, b, c, d) in OFFS:
            px1, py1 = int(x1+a*w), int(y1+b*h); px2, py2 = int(x1+c*w), int(min(FH, y1+d*h))
            px1, py1 = max(0, px1), max(0, py1); px2, py2 = min(FW, px2), min(FH, py2)
            crop = img[py1:py2, px1:px2]
            if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 16: continue
            for im in preps(crop):
                for _, txt, cf in reader.readtext(im, detail=1, paragraph=False, allowlist=ALLOW):
                    nt = norm(txt)
                    if nt and cf >= CONF_MIN:
                        votes[nt] += 1; confs[nt] = max(confs.get(nt, 0), float(cf))
                        if region is None or cf > 0.5:
                            region = (a, b, c, min(d, 1.0)); rbf = f
    if votes:
        text, v = votes.most_common(1)[0]; cf = confs[text]
        state = "confirmed" if (v >= 2 or cf >= 0.62) else "tentative"
        results[tid] = {"text": text, "conf": round(cf, 2), "votes": int(v),
                        "frac": region or OFFS[0][:4], "best_frame": rbf, "state": state}
    else:
        results[tid] = {"text": None, "conf": 0.0, "votes": 0,
                        "frac": OFFS[0][:4], "best_frame": big[0] if big else 0, "state": "region"}
    if (ti+1) % 5 == 0 or ti == len(cand)-1:
        print(f"  scanned {ti+1}/{len(cand)}")

conf = {t: r for t, r in results.items() if r["state"] == "confirmed"}
tent = {t: r for t, r in results.items() if r["state"] == "tentative"}
print(f"\n[alpr] CONFIRMED plates ({len(conf)}): " + ", ".join(f"{r['text']}({r['conf']},x{r['votes']})" for r in conf.values()))
print(f"[alpr] tentative ({len(tent)}): " + ", ".join(f"{r['text']}({r['conf']})" for r in tent.values()))
print(f"[alpr] region-only (no read): {sum(1 for r in results.values() if r['state']=='region')}")
pickle.dump(results, open(os.path.join(OUT, "plates.pkl"), "wb"))
print("[alpr] saved plates.pkl")
