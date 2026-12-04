import numpy as np
from astropy.wcs import WCS


def _wcs(h, w, scale=0.01):
    wc = WCS(naxis=2)
    wc.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wc.wcs.crval = [80.0, 34.0]
    wc.wcs.crpix = [w / 2, h / 2]
    wc.wcs.cdelt = [-scale, scale]
    return wc


def _cube(h, w, step=10):
    gy, gx = np.mgrid[step // 2:h:step, step // 2:w:step]
    dist = np.geomspace(69, 10000, 200)
    n = gx.size
    cumE = np.zeros((n, dist.size), np.float32)
    near = gx.ravel() < w / 2                    # a cloud at 400 pc on the left half
    cumE[near] += (dist > 400)[None, :] * 1.0
    cumE += (dist > 2800)[None, :] * 1.0          # one at 2800 pc everywhere
    return dict(gx=gx, gy=gy, dist=dist, cumE=cumE, K=1.0, step=step)


def test_each_anchor_pulls_its_own_neighbourhood_to_its_distance():
    from starfield3d.clouds import cloud_depth, footprint
    h, w = 120, 200
    wc, cube = _wcs(h, w), _cube(h, w)
    assert footprint(cube, 300, 500)[:, :5].mean() > 0.9 and footprint(cube, 300, 500)[:, -5:].max() == 0
    ra1, dec1 = wc.all_pix2world(40, 60, 0)
    ra2, dec2 = wc.all_pix2world(160, 60, 0)
    L_bg = np.full((h, w), np.log10(1500), np.float32)
    L, Wt, rep = cloud_depth(cube, wc, (h, w), [(float(ra1), float(dec1), 400.0, 0.25),
                                                 (float(ra2), float(dec2), 2800.0, 0.25)], L_bg,
                             log=lambda *a: None)
    assert abs(10 ** L[60, 40] - 400) < 40
    assert abs(10 ** L[60, 160] - 2800) < 280
    assert abs(10 ** L[5, 100] - 1500) < 300          # far from both: the background
    assert rep[0]["cloud_here"] > 0.5 and rep[1]["cloud_here"] > 0.5


def test_bundled_catalogue_is_well_formed():
    from starfield3d.clouds import load_catalog, _floats
    cat = load_catalog()
    assert len(cat) > 500
    names = {a for r in cat for a in r["aliases"].split("; ")}
    for famous in ("IC 405", "IC 410", "M 42", "NGC 7000", "NGC 7023", "IC 1805"):
        assert famous in names
    for r in cat:
        assert r["kind"] in ("hii", "reflection", "wr")
        ra, dec = _floats(r["star_ra"]), _floats(r["star_dec"])
        assert len(ra) == len(dec) == len(r["star_names"].split(";")) >= 1
        assert 0 <= float(r["ra"]) < 360 and -90 <= float(r["dec"]) <= 90 and float(r["radius_deg"]) > 0


def test_auto_anchors_find_the_flaming_star_and_tadpoles():
    from astropy.table import Table
    from starfield3d.clouds import auto_anchors, load_catalog
    cat = load_catalog()
    h, w = 1500, 2000
    wc = _wcs(h, w, scale=1.8 / w)
    wc.wcs.crval = [79.9, 33.9]
    rows = []                                  # a fake Gaia table: the listed stars, at set distances
    for name, pc in (("IC 405", 382.0), ("IC 410", 2700.0)):
        for r in (r for r in cat if r["name"] == name):
            for ra, dec in zip(r["star_ra"].split(";"), r["star_dec"].split(";")):
                rows.append((float(ra), float(dec), pc))
    t = Table(rows=[(i, ra, dec, 1000 / pc, 50.0, pc, pc) for i, (ra, dec, pc) in enumerate(rows)],
              names=("source_id", "ra", "dec", "parallax", "parallax_over_error", "r_med_geo", "r_med_photogeo"))
    anchors, names = auto_anchors(wc, (h, w), t, log=lambda *a: None)
    got = dict(zip(names, anchors))
    assert abs(got["IC 405"][2] - 382) < 1 and abs(got["IC 410"][2] - 2700) < 1


def test_auto_anchors_survive_a_distorted_plate_solution():
    """A SIP solution can't project the whole sky; nebulae far off the frame must be skipped."""
    from astropy.io import fits
    from astropy.table import Table
    from astropy.wcs import WCS
    from starfield3d.clouds import auto_anchors
    h, w = 1000, 1500
    hdr = fits.Header({"CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP", "CRVAL1": 303.0,
                       "CRVAL2": 38.35, "CRPIX1": w / 2, "CRPIX2": h / 2, "CD1_1": -2e-4, "CD1_2": 0.0,
                       "CD2_1": 0.0, "CD2_2": 2e-4, "A_ORDER": 2, "B_ORDER": 2, "A_2_0": 3e-6,
                       "A_0_2": -2e-6, "A_1_1": 1e-6, "B_2_0": -1e-6, "B_0_2": 3e-6, "B_1_1": 2e-6})
    wc = WCS(hdr)
    t = Table(rows=[(1, 303.0273, 38.3549, 0.6, 40.0, 1660.0, 1660.0)],
              names=("source_id", "ra", "dec", "parallax", "parallax_over_error", "r_med_geo", "r_med_photogeo"))
    anchors, names = auto_anchors(wc, (h, w), t, log=lambda *a: None)
    assert "NGC 6888" in names
