import numpy as np

from starfield3d.layers import derive_layers, screen, unscreen, fit_curve, _apply_curve
from conftest import gauss_stars


def _scene(rng, h=200, w=260):
    yy, xx = np.mgrid[0:h, 0:w]
    neb = 0.002 + 0.01 * np.exp(-((xx - 120) ** 2 + (yy - 90) ** 2) / (2 * 40 ** 2))
    starless = np.stack([neb * k for k in (1.0, 0.7, 0.5)], -1).astype(np.float32)
    starless += rng.normal(0, 1e-5, starless.shape).astype(np.float32)
    xy = rng.uniform(10, [w - 10, h - 10], (60, 2))
    st = gauss_stars((h, w), xy, rng.uniform(0.01, 0.5, 60))
    stars = np.repeat(st[..., None], 3, 2)
    stretch = lambda x: np.clip(x / 0.02, 0, 1) ** 0.5     # noqa: E731
    final = screen(stretch(starless), np.clip(stars * 5, 0, 1) ** 0.4).astype(np.float32)
    return starless, stars, final, stretch, xy


def test_screen_unscreen_roundtrip(rng):
    a = rng.uniform(0, 0.9, (50, 50, 3)).astype(np.float32)
    b = rng.uniform(0, 1, (50, 50, 3)).astype(np.float32)
    f = screen(a, b)
    assert np.allclose(unscreen(f, a), b, atol=1e-5)


def test_curve_is_monotone(rng):
    x = rng.uniform(0, 1, 10000)
    y = np.sqrt(x) + rng.normal(0, 0.01, x.size)
    kx, ky = fit_curve(x, y)
    assert np.all(np.diff(ky) >= 0)
    assert np.allclose(_apply_curve(np.array([0.25, 0.64]), (kx, ky)), [0.5, 0.8], atol=0.02)


def test_derive_layers_reproduces_final(rng):
    starless, stars, final, stretch, xy = _scene(rng)
    S, T, info = derive_layers(starless, stars, final, log=lambda *a: None)
    assert np.abs(screen(S, T) - final).max() < 1e-5          # frame 0 == the finished image
    assert (S <= final + 1e-6).all()
    truth = stretch(starless)
    M = info["mask"]
    assert M.any()
    assert np.median(np.abs(S[M] - truth[M])) < 0.03          # nebula under the stars recovered
    for x, y in xy[:10]:
        assert T[int(round(y)), int(round(x))].max() > 0.05   # stars ended up in the stars layer


def test_grid_mismatch_is_an_error(rng):
    starless, stars, final, *_ = _scene(rng)
    import pytest
    with pytest.raises(SystemExit):
        derive_layers(starless[:-2], stars, final, log=lambda *a: None)


def test_noisy_linear_starless_does_not_add_grain_under_stars(rng):
    """A raw (un-denoised) linear starless under a denoised final image: the
    patches under the stars must not come out grainier than the final image."""
    from scipy import ndimage as ndi
    starless, stars, final, stretch, xy = _scene(rng, 300, 360)
    clean = final.copy()
    noisy = starless + rng.normal(0, 4e-4, starless.shape).astype(np.float32)
    S, T, info = derive_layers(noisy, stars, clean, log=lambda *a: None)
    M = info["mask"]
    inner = ndi.binary_erosion(M, iterations=2)

    def hf(a):
        lum = a.mean(2)
        return lum - ndi.gaussian_filter(lum, 2)
    assert hf(S)[inner].std() <= 2.0 * hf(clean)[~M].std()
    assert np.abs(screen(S, T) - clean).max() < 1e-5
