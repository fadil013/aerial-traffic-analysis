"""
Build a clean empty-road plate: warp frames into the reference frame using the
ego-motion homographies and take the per-pixel median. Moving vehicles are
transient, so they disappear -> crisp lane markings for calibration + a reusable
background plate for the bird's-eye view.
"""
import os, glob, cv2, numpy as np

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
OUT    = os.path.join(ROOT, "pipeline", "out")
SP     = r"C:\Users\MUHAMM~1\AppData\Local\Temp\claude\C--Users-Muhammad-Fadil-Falak-Desktop-Remote-Cars\369eaffd-b8fd-4306-ac18-8e0ef176f9b8\scratchpad"
H = np.load(os.path.join(OUT, "ego.npy"))
hh, ww = cv2.imread(FRAMES[0]).shape[:2]

idx = np.linspace(0, len(FRAMES) - 1, 90).astype(int)
stack = np.empty((len(idx), hh, ww, 3), np.uint8)
for j, i in enumerate(idx):
    f = cv2.imread(FRAMES[i])
    stack[j] = cv2.warpPerspective(f, H[i], (ww, hh), flags=cv2.INTER_LINEAR)
plate = np.median(stack, axis=0).astype(np.uint8)
cv2.imwrite(os.path.join(OUT, "plate.png"), plate)
cv2.imwrite(os.path.join(SP, "plate.png"), plate)
print("saved clean plate from", len(idx), "warped frames")
