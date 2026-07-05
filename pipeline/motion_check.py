"""
Measure true camera motion. ORB + RANSAC homography from frame 0 to later
frames (vehicles are outliers, rejected by RANSAC). Report how far the image
corners move -> tells us if the camera is static or needs stabilisation.
"""
import os, glob, cv2, numpy as np

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
H, W   = cv2.imread(FRAMES[0]).shape[:2]

orb = cv2.ORB_create(4000)
bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

g0 = cv2.cvtColor(cv2.imread(FRAMES[0]), cv2.COLOR_BGR2GRAY)
k0, d0 = orb.detectAndCompute(g0, None)
corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]]).reshape(-1, 1, 2)

print(f"frames={len(FRAMES)}  size={W}x{H}")
for fi in [30, 60, 120, 180, 239]:
    g = cv2.cvtColor(cv2.imread(FRAMES[fi]), cv2.COLOR_BGR2GRAY)
    k, d = orb.detectAndCompute(g, None)
    m = sorted(bf.match(d0, d), key=lambda x: x.distance)[:600]
    src = np.float32([k0[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)
    dst = np.float32([k[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
    Hmat, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    warp = cv2.perspectiveTransform(corners, Hmat)
    disp = np.linalg.norm((warp - corners).reshape(-1, 2), axis=1)
    print(f"frame0 -> {fi+1:4d}: inliers={int(mask.sum()):3d}/{len(m)}  "
          f"corner move  max={disp.max():5.2f}px  mean={disp.mean():5.2f}px")
