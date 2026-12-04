"""Compare two folders of rendered frames (f0000.png ...): max/mean abs difference.

Used to check that a refactor reproduces a reference render:
    python tools/compare_frames.py ref_frames/ new_frames/
"""
import os
import sys
import numpy as np
from PIL import Image


def main(a, b):
    fa = sorted(f for f in os.listdir(a) if f.endswith(".png"))
    fb = sorted(f for f in os.listdir(b) if f.endswith(".png"))
    if fa != fb:
        print(f"frame lists differ: {len(fa)} vs {len(fb)}")
        return 2
    worst, total, nz = 0, 0.0, 0
    for f in fa:
        x = np.asarray(Image.open(os.path.join(a, f)), np.int16)
        y = np.asarray(Image.open(os.path.join(b, f)), np.int16)
        if x.shape != y.shape:
            print(f"{f}: shape {x.shape} vs {y.shape}")
            return 2
        d = np.abs(x - y)
        worst = max(worst, int(d.max()))
        total += float(d.mean())
        nz += int((d > 0).sum())
    print(f"{len(fa)} frames: max abs diff {worst}/255, mean {total / len(fa):.5f}, differing samples {nz}")
    return 0 if worst <= 1 else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
