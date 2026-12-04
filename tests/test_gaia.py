import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

from starfield3d.gaia import sub_cones, SUB_RADIUS


def test_sub_cones_cover_the_cone():
    assert sub_cones(83.3, -3.4, 0.5) == [(83.3, -3.4)]
    for dec in (-3.4, 61.0):
        c = np.array(sub_cones(83.3, dec, 3.0))
        cs = SkyCoord(c[:, 0] * u.deg, c[:, 1] * u.deg)
        rng = np.random.default_rng(1)
        pts = SkyCoord(83.3 * u.deg, dec * u.deg).directional_offset_by(
            rng.uniform(0, 360, 2000) * u.deg, np.sqrt(rng.uniform(0, 1, 2000)) * 3.0 * u.deg)
        nearest = np.array([cs.separation(p).deg.min() for p in pts])
        assert nearest.max() <= SUB_RADIUS
