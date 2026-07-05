"""
Calibration probe on the CLEAN plate (cars removed): detect white dashed lane
markings, overlay numbered centroids + grid for reading homography reference
points. Much cleaner than on a raw frame.
"""
import os, cv2, numpy as np

ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT   = os.path.join(ROOT, "pipeline", "out")
SP    = r"C:\Users\MUHAMM~1\AppData\Local\Temp\claude\C--Users-Muhammad-Fadil-Falak-Desktop-Remote-Cars\369eaffd-b8fd-4306-ac18-8e0ef176f9b8\scratchpad"
img   = cv2.imread(os.path.join(OUT, "plate.png")); H, W = img.shape[:2]

hsv   = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
white = cv2.inRange(hsv, (0, 0, 170), (180, 55, 255))
roi   = np.zeros((H, W), np.uint8)
cv2.fillPoly(roi, [np.array([(30, H), (700, 95), (1240, 95), (1910, H)])], 255)
white = cv2.bitwise_and(white, roi)
white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

n, lab, stats, cent = cv2.connectedComponentsWithStats(white)
vis = img.copy()
for x in range(0, W, 100):
    cv2.line(vis, (x, 0), (x, H), (70, 70, 70), 1); cv2.putText(vis, str(x), (x + 2, 16), cv2.FONT_HERSHEY_PLAIN, 0.9, (200, 200, 200), 1)
for y in range(0, H, 100):
    cv2.line(vis, (0, y), (W, y), (70, 70, 70), 1); cv2.putText(vis, str(y), (2, y + 13), cv2.FONT_HERSHEY_PLAIN, 0.9, (200, 200, 200), 1)

dn = []
for i in range(1, n):
    a = stats[i, cv2.CC_STAT_AREA]; w = stats[i, cv2.CC_STAT_WIDTH]; h = stats[i, cv2.CC_STAT_HEIGHT]
    if 6 <= a <= 2500 and h <= 120 and w <= 110:
        dn.append((cent[i][0], cent[i][1], a))
dn.sort(key=lambda d: d[1])
for idx, (cx, cy, a) in enumerate(dn):
    cv2.circle(vis, (int(cx), int(cy)), 4, (0, 0, 255), -1)
    cv2.putText(vis, str(idx), (int(cx) + 5, int(cy) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    print(f"{idx:2d}  ({cx:7.1f},{cy:7.1f})  area={a:.0f}")
cv2.imwrite(os.path.join(SP, "calib_probe2.png"), vis)
print("dashes:", len(dn))
