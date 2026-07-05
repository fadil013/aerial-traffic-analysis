"""
Automated lane-line detection on the clean plate. Detect white + yellow road
markings, run probabilistic Hough, merge colinear segments into the major lane
lines, estimate the vanishing point. Prints line equations so the metric
homography trapezoid can be built from real numbers (no eyeballing).
"""
import os, cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "pipeline", "out")
SP   = r"C:\Users\MUHAMM~1\AppData\Local\Temp\claude\C--Users-Muhammad-Fadil-Falak-Desktop-Remote-Cars\369eaffd-b8fd-4306-ac18-8e0ef176f9b8\scratchpad"
img  = cv2.imread(os.path.join(OUT, "plate.png")); H, W = img.shape[:2]
hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

white  = cv2.inRange(hsv, (0, 0, 165), (180, 60, 255))
yellow = cv2.inRange(hsv, (15, 60, 120), (40, 255, 255))
mask   = cv2.bitwise_or(white, yellow)
roi    = np.zeros((H, W), np.uint8)
cv2.fillPoly(roi, [np.array([(20, H), (710, 92), (1230, 92), (1900, H)])], 255)
mask   = cv2.bitwise_and(mask, roi)
mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

seg = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=40,
                      minLineLength=55, maxLineGap=45)
seg = [] if seg is None else seg[:, 0, :]

# keep road-direction segments (steep-ish), drop near-horizontal
def ang(s):
    x1, y1, x2, y2 = s; return np.degrees(np.arctan2(y2 - y1, x2 - x1))
lines = [s for s in seg if 20 < abs(ang(s)) < 88]

# represent each as (a,b,c): a*x+b*y+c=0, normalized; cluster by angle+midpoint
def homog(s):
    x1, y1, x2, y2 = s; p = np.cross([x1, y1, 1], [x2, y2, 1]); return p / np.hypot(p[0], p[1])
H_lines = [homog(s) for s in lines]

# merge: group segments whose lines are close (angle<4deg and endpoint dist small)
used = [False] * len(lines); groups = []
for i in range(len(lines)):
    if used[i]:
        continue
    g = [i]; used[i] = True
    ai = np.degrees(np.arctan2(*homog(lines[i])[:2]))
    for j in range(i + 1, len(lines)):
        if used[j]:
            continue
        aj = np.degrees(np.arctan2(*homog(lines[j])[:2]))
        # colinear test: endpoints of j close to line i
        d = abs(H_lines[i] @ [lines[j][0], lines[j][1], 1]) + abs(H_lines[i] @ [lines[j][2], lines[j][3], 1])
        if abs((ai - aj + 90) % 180 - 90) < 5 and d < 40:
            g.append(j); used[j] = True
    groups.append(g)

merged = []
for g in groups:
    pts = np.array([[lines[k][0], lines[k][1]] for k in g] + [[lines[k][2], lines[k][3]] for k in g], np.float32)
    if len(pts) < 4:
        continue
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    span = pts @ np.array([vx, vy])
    t0, t1 = span.min() - float(pts @ np.array([vx, vy]) @ 0 if False else 0), span.max()
    p0 = np.array([x0, y0]) + (span.min() - (x0 * vx + y0 * vy)) * np.array([vx, vy])
    p1 = np.array([x0, y0]) + (span.max() - (x0 * vx + y0 * vy)) * np.array([vx, vy])
    length = np.hypot(*(p1 - p0))
    merged.append((length, p0, p1, (vx, vy), len(g)))
merged.sort(reverse=True)

vis = img.copy()
print("major lane lines (long->short):")
for n, (ln, p0, p1, d, k) in enumerate(merged[:10]):
    c = tuple(int(v) for v in np.random.randint(60, 255, 3))
    cv2.line(vis, tuple(p0.astype(int)), tuple(p1.astype(int)), c, 2, cv2.LINE_AA)
    cv2.putText(vis, str(n), tuple(p0.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
    print(f"  L{n}: ({p0[0]:6.1f},{p0[1]:6.1f}) -> ({p1[0]:6.1f},{p1[1]:6.1f})  len={ln:6.1f}  seg={k}")

# vanishing point = least-squares intersection of the top lines
def homog2(p0, p1):
    return np.cross([*p0, 1], [*p1, 1])
A = np.array([homog2(p0, p1)[:2] for _, p0, p1, _, _ in merged[:6]])
bb = -np.array([homog2(p0, p1)[2] for _, p0, p1, _, _ in merged[:6]])
vp, *_ = np.linalg.lstsq(A, bb, rcond=None)
print(f"vanishing point ~ ({vp[0]:.1f},{vp[1]:.1f})")
cv2.circle(vis, tuple(vp.astype(int)), 7, (0, 0, 255), -1)
cv2.imwrite(os.path.join(SP, "calib_lines.png"), vis)
cv2.imwrite(os.path.join(SP, "calib_mask.png"), mask)
print("saved calib_lines.png / calib_mask.png")
