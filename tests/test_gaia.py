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


def test_split7_covers_the_parent_cone():
    import numpy as np
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from starfield3d.gaia import split7
    ra, dec, r = 79.6, 34.0, 0.5
    cs = split7(ra, dec, r)
    rng = np.random.default_rng(0)
    p = SkyCoord(ra * u.deg, dec * u.deg).directional_offset_by(
        rng.uniform(0, 360, 3000) * u.deg, r * np.sqrt(rng.uniform(0, 1, 3000)) * u.deg)
    best = np.min([p.separation(SkyCoord(a * u.deg, d * u.deg)).deg for a, d in cs], axis=0)
    assert best.max() <= r / 2 * 1.01


def test_timed_out_cone_is_split(monkeypatch, tmp_path):
    from astropy.table import Table
    from starfield3d import gaia
    calls = []

    def fake_tap(url, adql, tries=4):
        if "gaiaedr3_distance" in adql:
            ids = [int(i) for i in adql.split("IN (")[1].rstrip(")").split(",")]
            return Table(dict(source_id=ids, r_med_geo=[1000.0] * len(ids), r_lo_geo=[900.0] * len(ids),
                              r_hi_geo=[1100.0] * len(ids), r_med_photogeo=[1000.0] * len(ids)))
        r = float(adql.split("CIRCLE(")[1].split(")")[0].split(",")[-1])
        calls.append(r)
        if r > 0.3:
            raise gaia.QueryTimeout("slow")
        return Table(dict(source_id=[len(calls)], ra=[79.6], dec=[34.0], gmag=[12.0], bp_rp=[1.0],
                          parallax=[1.0], parallax_over_error=[20.0], ag_gspphot=[0.1]))
    monkeypatch.setattr(gaia, "_tap", fake_tap)
    t = gaia.query_cones([(79.6, 34.0)], 0.5, 18.5, str(tmp_path / "g.fits"), log=lambda *a: None)
    assert calls[0] == 0.5 and calls.count(0.25) == 7 and len(t) == 7
