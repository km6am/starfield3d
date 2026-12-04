import numpy as np
from astropy.table import Table
from astropy.wcs import WCS

from starfield3d import stars as st
from conftest import gauss_stars


def _wcs(ra0, dec0, scale_as, rot_deg, w, h):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [ra0, dec0]
    wcs.wcs.crpix = [w / 2 + 0.5, h / 2 + 0.5]
    s, t = scale_as / 3600, np.radians(rot_deg)
    wcs.wcs.cd = [[-s * np.cos(t), s * np.sin(t)], [s * np.sin(t), s * np.cos(t)]]
    return wcs


def test_builtin_solver_recovers_wcs(rng):
    w, h, ra0, dec0, scale = 900, 700, 83.8, -5.4, 2.0
    truth = _wcs(ra0, dec0, scale, 23.0, w, h)
    n = 1500
    x, y = rng.uniform(-50, w + 50, n), rng.uniform(-50, h + 50, n)
    ra, dec = truth.all_pix2world(x, y, 0)
    gmag = rng.uniform(9, 17, n)
    cat = Table(dict(ra=ra, dec=dec, gmag=gmag))
    vis = (x > 3) & (x < w - 3) & (y > 3) & (y < h - 3) & (gmag < 15.5)
    img = gauss_stars((h, w), np.c_[x[vis], y[vis]], 10 ** (-0.4 * (gmag[vis] - 15.5)) * 0.5)
    img = np.repeat(np.clip(img, 0, 1)[..., None], 3, 2)
    labels, det = st.detect(img)
    wcs, _, info = st.solve(det, cat, ra0 + 0.02, dec0 - 0.01, scale * 1.01, (h, w),
                            log=lambda *a: None, angles=np.arange(0, 360, 1.0), binsz=4)
    px, py = wcs.all_world2pix(ra[vis], dec[vis], 0)
    err = np.hypot(px - x[vis], py - y[vis])
    assert np.median(err) < 0.5, info
