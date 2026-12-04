import numpy as np

from starfield3d.laststars import surface


def test_surface_tracks_far_stars(rng):
    h, w = 300, 400
    x, y = rng.uniform(0, w, 4000), rng.uniform(0, h, 4000)
    far = np.where(x < w / 2, 2.5, 3.5)                         # log10 pc: 316 pc | 3.2 kpc
    L = far - rng.uniform(0, 1.0, x.size)                        # everything at or in front of it
    S, grid = surface(x, y, L, (h, w), k=80, q=90, step=16, smooth_px=20, log=lambda *a: None)
    assert S.shape == (h, w)
    assert abs(np.median(S[:, :100]) - 2.4) < 0.15
    assert abs(np.median(S[:, -100:]) - 3.4) < 0.15
