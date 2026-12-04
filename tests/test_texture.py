import numpy as np

from starfield3d import texture


def _nebula(w=400, h=240):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    glow = 0.5 * np.exp(-(((x - w / 2) / (w / 4)) ** 2 + ((y - h / 2) / (h / 4)) ** 2))
    lane = np.exp(-((x - w / 2 - 20) / 3.0) ** 2) * (np.abs(y - h / 2) < h / 5)
    img = 0.05 + glow * (1 - 0.8 * lane)
    rng = np.random.default_rng(0)
    return np.repeat((img + rng.normal(0, 0.002, img.shape))[..., None], 3, 2).astype(np.float32), lane


def test_dust_lane_comes_forward():
    img, lane = _nebula()
    fwd = texture.forward(img, 1.0, log=lambda *a: None)
    assert fwd.shape == img.shape[:2]
    on = fwd[lane > 0.5].mean()
    beside = fwd[:, 150:175][np.abs(np.arange(240) - 120) < 40].mean()
    assert on > beside + 0.02                     # lanes absorb, so they sit in front


def test_scale_zero_is_flat_and_offsets_are_centred():
    img, _ = _nebula()
    assert np.allclose(texture.forward(img, 0.0, log=lambda *a: None), 0)
    lane, front, glow, neb = texture.components(img)
    fwd = texture.forward(img, 1.0, log=lambda *a: None)
    assert abs(np.median(fwd[neb > 0.5])) < 1e-6


def test_keep_mask_leaves_only_lanes():
    img, _ = _nebula()
    lane, _, _, _ = texture.components(img)
    fwd0 = texture.forward(img, 1.0, keep=np.zeros(img.shape[:2], np.float32), log=lambda *a: None)
    # with keep=0, nothing but the lane term contributes: no lane -> (centred) constant
    flat = fwd0[lane == 0]
    assert flat.std() < 0.02
