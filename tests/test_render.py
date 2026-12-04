import os
import numpy as np
from PIL import Image

from starfield3d import wiggle
from starfield3d.layers import screen


def test_frame0_is_the_composite(tmp_path, rng):
    h, w = 120, 160
    starless = rng.uniform(0.1, 0.4, (h, w, 3)).astype(np.float32)
    L = np.full((h, w), 2.7, np.float32)
    lay = np.zeros((h, w, 3), np.float32); lay[50:53, 70:73] = 0.9
    layers = [(2.3, lay), (3.2, np.roll(lay, 30, 1))]
    out = str(tmp_path / "t_wiggle")
    wiggle.render(starless, L, layers, out, amp=4, frames=8, path="wiggle",
                  encode_video=False, log=lambda *a: None)
    frames = sorted(f for f in os.listdir(out) if f.endswith(".png"))
    assert len(frames) == 8
    f0 = np.asarray(Image.open(os.path.join(out, frames[0])), np.float32) / 255
    comp = screen(screen(starless, layers[0][1]), layers[1][1])
    m = (f0.shape[0], f0.shape[1])
    margin = (h - m[0]) // 2
    ref = comp[margin:margin + m[0], margin:margin + m[1]]
    assert np.abs(f0 - ref).max() <= 1 / 255 + 1e-6


def test_missing_ffmpeg_is_a_clear_error():
    import pytest
    with pytest.raises(SystemExit, match="ffmpeg not found"):
        wiggle.find_ffmpeg("definitely-not-ffmpeg-xyz")
