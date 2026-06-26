"""
Stage A - Ego-motion compensation (cancels the drone push-in/zoom).
For each frame i, estimate a homography H_{i->0} mapping frame i's pixels into
the reference frame (frame 0) coordinate system, by chaining robust
frame-to-frame ORB homographies. Saves homs.npy and validation blends.
"""
import os, glob, numpy as np, cv2

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = sorted(glob.glob(os.path.join(ROOT, "frames", "frame_*.png")))
OUTDIR = os.path.join(ROOT, "pipeline", "out")
os.makedirs(OUTDIR, exist_ok=True)

orb = cv2.ORB_create(nfeatures=6000)
bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

def feats(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return orb.detectAndCompute(g, None)

def pair_homography(kp1, des1, kp2, des2):
    """Homography mapping image-1 points -> image-2 points."""
    if des1 is None or des2 is None:
        return None, 0
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda m: m.distance)[:400]
    if len(matches) < 20:
        return None, len(matches)
    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    inl = int(mask.sum()) if mask is not None else 0
    return H, inl

def main():
    print(f"{len(FRAMES)} frames")
    imgs0 = cv2.imread(FRAMES[0])
    h, w = imgs0.shape[:2]
    kp_prev, des_prev = feats(imgs0)

    homs = [np.eye(3, dtype=np.float64)]      # H_{0->0} = I
    H_cum = np.eye(3, dtype=np.float64)
    inliers = []
    prev_img = imgs0
    for i in range(1, len(FRAMES)):
        img = cv2.imread(FRAMES[i])
        kp, des = feats(img)
        A, inl = pair_homography(kp, des, kp_prev, des_prev)   # maps i -> i-1
        if A is None:
            A = np.eye(3)                                       # fallback: assume no motion
        H_cum = H_cum @ A                                       # H_{i->0}
        homs.append(H_cum.copy())
        inliers.append(inl)
        kp_prev, des_prev = kp, des
        prev_img = img
    homs = np.stack(homs)
    np.save(os.path.join(OUTDIR, "homs.npy"), homs)
    print(f"saved homs.npy {homs.shape} | median inliers/frame: {np.median(inliers):.0f} | min: {np.min(inliers)}")

    # ---- validation: warp late frames back into frame-0 coords and blend ----
    for idx in [60, 120, 188]:
        img = cv2.imread(FRAMES[idx])
        warped = cv2.warpPerspective(img, homs[idx], (w, h))
        blend = cv2.addWeighted(imgs0, 0.5, warped, 0.5, 0)
        cv2.imwrite(os.path.join(OUTDIR, f"align_blend_{idx:03d}.jpg"), blend)
    print("wrote alignment blends (sharp=good registration, ghosting=drift)")

if __name__ == "__main__":
    main()
