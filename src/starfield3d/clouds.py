"""Experimental: several nebulae at their own distances, from the dust maps
and the stars that light them.

A single "half the dust" surface fails when one field holds clouds at very
different distances (e.g. the Flaming Star at 380 pc and the Tadpoles at
~3 kpc): every sightline gets one blended answer. Here:

* the two 3D dust maps are joined: Edenhofer et al. (2024) up to 1250 pc,
  Bayestar19 beyond it (its extra dust past 1250 pc), with Edenhofer rescaled
  to Bayestar's units by matching the two over 300-1250 pc in this field;
* each anchor (`--cloud "RA DEC [PC [RADIUS_DEG]]"`), the star or cluster that
  lights a nebula, gets the anchor's Gaia distance (or PC);
* the joined map is asked whether a cloud lies near that distance, and where
  on the sky (its footprint in a distance window around the anchor);
* every pixel is shared out between the anchors and the background surface by
  a soft score: closeness to the anchor, shaped by that footprint. The depth
  map blends smoothly between them, so no holes open as the camera moves.

Stars then dim only behind the lanes of nebulae that are really in front of
them, because the usual surface dimming compares each star's Gaia distance
with this per-pixel depth.
"""
import os
import numpy as np
from scipy import ndimage as ndi
from astropy.coordinates import SkyCoord
import astropy.units as u

from . import dust

EDEN_MAX = 1250.0


def joined_cube(wcs, shape, n_grid=56, data_dir=None, cache=None, log=print):
    """Cumulative dust E(d) (Bayestar units) on a grid over the image.

    Returns dict(gx, gy, dist, cumE, K, eden_frac): dist 69 pc .. 10 kpc."""
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    h, w = shape
    step = max(8, int(round(max(h, w) / n_grid)))
    gy, gx = np.mgrid[step // 2:h:step, step // 2:w:step]
    ra, dec = wcs.all_pix2world(gx.ravel(), gy.ravel(), 0)
    n = ra.size
    de = np.geomspace(69.0, EDEN_MAX, 300)
    qe = dust._edenhofer(data_dir)
    c = SkyCoord(np.repeat(ra, de.size) * u.deg, np.repeat(dec, de.size) * u.deg,
                 distance=np.tile(de, n) * u.pc)
    rho = np.nan_to_num(np.asarray(qe(c, mode="mean"), float).reshape(n, de.size))
    Ee = np.cumsum(rho * np.gradient(de), 1)
    qb = dust._bayestar(data_dir)
    Eb, fl = qb(SkyCoord(ra * u.deg, dec * u.deg), mode="best", return_flags=True)
    Eb = np.asarray(Eb, float)
    dm = np.asarray(getattr(qb.distmods, "value", qb.distmods))
    db = 10 ** (dm / 5 + 1)
    bmax = np.asarray(fl["max_reliable_distmod"], float)
    bmax = 10 ** (np.where(np.isfinite(bmax), bmax, dm[-1]) / 5 + 1)
    Eb = np.array([np.where(db <= m, e, np.interp(m, db, e)) for e, m in zip(Eb, bmax)])
    # units: Bayestar vs Edenhofer over 300-1250 pc, where both measure
    b_at = lambda d: np.array([np.interp(d, db, e) for e in Eb])
    dB = b_at(EDEN_MAX) - b_at(300.0)
    dE = Ee[:, -1] - np.array([np.interp(300.0, de, e) for e in Ee])
    has_b = np.isfinite(Eb).all(1)                 # Bayestar masks some sightlines (e.g. M42)
    ok = has_b & (dE > 0.3 * np.median(dE[dE > 0])) if (dE > 0).any() else np.zeros(n, bool)
    K = float(np.median(dB[ok] / dE[ok])) if ok.sum() > 10 else 0.5
    dist = np.concatenate([de, db[db > EDEN_MAX]])
    far = np.nan_to_num(np.maximum(Eb[:, db > EDEN_MAX] - b_at(EDEN_MAX)[:, None], 0), nan=0.0)
    cumE = np.concatenate([Ee * K, Ee[:, -1:] * K + far], 1)
    out = dict(gx=gx, gy=gy, dist=dist, cumE=cumE.astype(np.float32), K=K, step=step)
    note = "" if has_b.all() else (f"; Bayestar has no data on {(~has_b).sum()} of them, "
                                   f"which use Edenhofer only" + (" (units ratio assumed)" if ok.sum() <= 10 else ""))
    log(f"joined dust map: Edenhofer to {EDEN_MAX:.0f} pc (x{K:.2f} to Bayestar units), "
        f"Bayestar beyond; {n} sightlines{note}")
    if cache:
        np.savez(cache, **out)
    return out


def _upsample(v, cube, shape):
    h, w = shape
    gy, gx = cube["gy"], cube["gx"]
    zy, zx = h / gx.shape[0], w / gx.shape[1]
    return ndi.zoom(v.reshape(gx.shape), (zy, zx), order=1, mode="nearest")[:h, :w]


def surface(cube, shape, frac=0.5, smooth=1.0):
    """log10 pc where `frac` of the joined dust has been passed."""
    C = cube["cumE"]
    Cr = C / np.maximum(C[:, -1:], 1e-9)
    k = np.argmax(Cr >= frac, 1)
    L = np.log10(cube["dist"][k]).reshape(cube["gx"].shape)
    return _upsample(ndi.gaussian_filter(L, smooth, mode="nearest"), cube, shape).astype(np.float32)


def footprint(cube, d_lo, d_hi):
    """Dust between d_lo and d_hi pc on each grid sightline (Bayestar units)."""
    C, d = cube["cumE"], cube["dist"]
    lo = np.array([np.interp(d_lo, d, c) for c in C])
    hi = np.array([np.interp(d_hi, d, c) for c in C])
    return np.maximum(hi - lo, 0).reshape(cube["gx"].shape)


def _emission_cost(emission, f, dark_cost=6.0):
    """Travel cost per pixel on a 1/f grid: 1 on bright emission, up to
    dark_cost across dark sky, so distances follow the glowing gas."""
    h, w = emission.shape
    e = emission[: h - h % f, : w - w % f].reshape(h // f, f, w // f, f).mean((1, 3))
    e = np.log(np.maximum(ndi.gaussian_filter(e, 1.5), 1e-9))
    lo, hi = np.percentile(e, [30, 97])
    n = np.clip((e - lo) / (hi - lo + 1e-9), 0, 1)
    return 1.0 + (dark_cost - 1.0) * (1.0 - n)


def _distance_from(ax_, ay_, shape, cost=None, f=1):
    """Pixel distance (full-res units) from (ax_, ay_): straight-line, or
    least-cost along the emission when a cost grid (1/f resolution) is given."""
    h, w = shape
    if cost is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        return np.hypot(xx - ax_, yy - ay_)
    from skimage.graph import MCP_Geometric
    sy = int(np.clip(round(ay_ / f), 0, cost.shape[0] - 1))
    sx = int(np.clip(round(ax_ / f), 0, cost.shape[1] - 1))
    acc, _ = MCP_Geometric(cost).find_costs([(sy, sx)])
    acc = acc * f
    return ndi.zoom(acc, (h / acc.shape[0], w / acc.shape[1]), order=1, mode="nearest")[:h, :w]


def cloud_depth(cube, wcs, shape, anchors, L_bg, emission=None, window=1.35, power=6.0,
                bg_score=0.35, log=print):
    """Blend anchor distances into the background depth.

    anchors: list of (ra, dec, pc, radius_deg). emission: optional starless
    luminance (full res); with it, each anchor's reach is measured along the
    glowing gas rather than in straight lines. Returns (L, weights, report)."""
    h, w = shape
    scale = np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))       # deg / px
    f = max(1, int(round(max(h, w) / 500)))
    cost = _emission_cost(emission, f) if emission is not None else None
    scores, report = [], []
    for ra, dec, pc, rad in anchors:
        ax_, ay_ = wcs.all_world2pix(ra, dec, 0)
        F = footprint(cube, pc / window, pc * window)
        Fn = F / max(np.percentile(F, 95), 1e-6)
        # does the joined map see a cloud at this distance near the anchor?
        gx, gy = cube["gx"], cube["gy"]
        near = np.hypot(gx - ax_, gy - ay_) * scale < rad
        here = float(np.median(Fn[near])) if near.any() else float("nan")
        Fu = np.clip(_upsample(ndi.gaussian_filter(Fn, 1.0), cube, shape), 0, 1.5)
        dpx = _distance_from(ax_, ay_, (h, w), cost, f)
        g = np.exp(-0.5 * ((dpx * scale) / rad) ** 2)
        S = g * (0.5 + 0.5 * np.clip(Fu, 0, 1))
        scores.append(S)
        report.append(dict(ra=ra, dec=dec, pc=pc, radius_deg=rad, px=(float(ax_), float(ay_)),
                           cloud_here=here))
        log(f"cloud at ({ra:.3f}, {dec:.3f}): {pc:.0f} pc, radius {rad:.2f} deg; dust map "
            f"{'sees' if here >= 0.5 else 'barely sees' if here >= 0.2 else 'does not see'} "
            f"a cloud at {pc / window:.0f}-{pc * window:.0f} pc there ({here:.2f} of field peak)")
    S_all = np.stack(scores + [np.full((h, w), bg_score, np.float32)]) ** power
    Wt = S_all / S_all.sum(0)
    L = Wt[-1] * L_bg
    for k, (_, _, pc, _) in enumerate(anchors):
        L = L + Wt[k] * np.log10(pc)
    return L.astype(np.float32), list(Wt[:-1]), report


def parse_anchor(s, gaia=None, default_radius=0.4):
    """'RA DEC [PC [RADIUS_DEG]]' -> (ra, dec, pc, radius). Without PC, the
    Gaia distance of the star within 3 arcsec."""
    from .gaia import best_distance_pc
    v = s.replace(",", " ").split()
    if len(v) < 2:
        raise SystemExit(f"--cloud wants 'RA DEC [PC [RADIUS_DEG]]', got {s!r}")
    ra, dec = float(v[0]), float(v[1])
    pc = float(v[2]) if len(v) > 2 else None
    rad = float(v[3]) if len(v) > 3 else default_radius
    if pc is None:
        if gaia is None:
            raise SystemExit(f"--cloud {s!r}: no Gaia table to look up its distance; give PC")
        gc = SkyCoord(np.asarray(gaia["ra"]) * u.deg, np.asarray(gaia["dec"]) * u.deg)
        j = int(np.argmin(gc.separation(SkyCoord(ra * u.deg, dec * u.deg))))
        if gc[j].separation(SkyCoord(ra * u.deg, dec * u.deg)).arcsec > 3:
            raise SystemExit(f"--cloud {s!r}: no Gaia star within 3 arcsec; give PC")
        pc = float(best_distance_pc(gaia)[j])
    return ra, dec, pc, rad


# ------------------------------------------------------------ catalogue of anchors

def load_catalog():
    """The bundled nebula catalogue (data/nebula_anchors.csv) as a list of dicts.

    Built by tools/build_nebula_anchors.py from Shen et al. 2025 (HII regions
    and their exciting stars), van den Bergh 1966 and Magakian 2003 (reflection
    nebulae and their illuminating stars), plus a few SIMBAD-checked entries."""
    import csv
    from importlib.resources import files
    with files("starfield3d").joinpath("data/nebula_anchors.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _floats(s):
    return [float(v) for v in s.split(";") if v.strip()]


def auto_anchors(wcs, shape, gaia, min_poe=5.0, log=print):
    """Anchors for the catalogued nebulae whose centre lies in the image.

    Each nebula's distance is the median Gaia distance of its listed stars
    (matched within 2 arcsec in this field's Gaia table, parallax/error >=
    min_poe), else the published region distance. Returns (anchors, names)."""
    from .gaia import best_distance_pc
    h, w = shape
    cat = load_catalog()
    ra = np.array([float(r["ra"]) for r in cat])
    dec = np.array([float(r["dec"]) for r in cat])
    # only nebulae near the frame: a distorted (SIP) solution can't project the whole sky
    cra, cdec = wcs.all_pix2world(w / 2, h / 2, 0)
    corner = SkyCoord(*wcs.all_pix2world([0, w, 0, w], [0, 0, h, h], 0), unit="deg")
    centre = SkyCoord(float(cra) * u.deg, float(cdec) * u.deg)
    reach = float(np.max(corner.separation(centre).deg)) * 1.05
    near = SkyCoord(ra * u.deg, dec * u.deg).separation(centre).deg <= reach
    px = np.full(ra.size, np.nan)
    py = np.full(ra.size, np.nan)
    if near.any():
        with np.errstate(invalid="ignore"):
            px[near], py[near] = wcs.all_world2pix(ra[near], dec[near], 0, quiet=True)
    inside = np.isfinite(px) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if not inside.any():
        log("auto clouds: no catalogued nebula in this field")
        return [], []
    gc = SkyCoord(np.asarray(gaia["ra"]) * u.deg, np.asarray(gaia["dec"]) * u.deg)
    gd = best_distance_pc(gaia)
    poe = np.asarray(gaia["parallax_over_error"].filled(np.nan) if hasattr(gaia["parallax_over_error"], "filled")
                     else gaia["parallax_over_error"], float)
    if "dist_override" in gaia.colnames:               # Hipparcos / --star-pc fixes count as measured
        poe = np.where(np.isfinite(np.asarray(gaia["dist_override"], float)), np.inf, poe)
    found = []
    for i in np.where(inside)[0]:
        r = cat[i]
        sc = SkyCoord(_floats(r["star_ra"]) * u.deg, _floats(r["star_dec"]) * u.deg)
        j, d2, _ = sc.match_to_catalog_sky(gc)
        ok = (d2.arcsec < 2.0) & (poe[j] >= min_poe) & np.isfinite(gd[j])
        if ok.any():
            pc, how = float(np.median(gd[j[ok]])), f"Gaia, {ok.sum()} of {len(sc)} star(s)"
        elif r["dist_pc"]:
            pc, how = float(r["dist_pc"]), "published region distance"
        else:
            log(f"auto clouds: {r['name']}: no measured distance for its star(s); skipped")
            continue
        found.append(dict(ra=float(r["ra"]), dec=float(r["dec"]), pc=pc,
                          rad=max(float(r["radius_deg"]), 0.03), name=r["name"],
                          common=r["common_name"], how=how, stars=r["star_names"]))
    # the same nebula listed twice (e.g. a region and its core): keep the larger
    found.sort(key=lambda a: -a["rad"])
    keep = []
    for a in found:
        twin = any(SkyCoord(a["ra"] * u.deg, a["dec"] * u.deg).separation(
                   SkyCoord(b["ra"] * u.deg, b["dec"] * u.deg)).deg < 0.5 * b["rad"]
                   and abs(np.log10(a["pc"] / b["pc"])) < 0.06 for b in keep)
        if not twin:
            keep.append(a)
    for a in keep:
        star = a["stars"].split(";")[0] + (" ..." if ";" in a["stars"] else "")
        log(f"auto cloud: {a['name']}{' (' + a['common'] + ')' if a['common'] else ''} at "
            f"{a['pc']:.0f} pc ({a['how']}; {star}), radius {a['rad']:.2f} deg")
    return [(a["ra"], a["dec"], a["pc"], a["rad"]) for a in keep], [a["name"] for a in keep]
