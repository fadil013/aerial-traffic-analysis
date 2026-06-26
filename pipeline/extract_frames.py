"""Step 0 - extract every frame from input.mp4 into frames/ (run this first)."""
import os, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src  = os.path.join(ROOT, "input.mp4")
dst  = os.path.join(ROOT, "frames")
os.makedirs(dst, exist_ok=True)

subprocess.run(
    ["ffmpeg", "-y", "-i", src, "-fps_mode", "passthrough",
     os.path.join(dst, "frame_%04d.png")],
    check=True)
print("frames written to", dst)
