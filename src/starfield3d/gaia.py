"""Gaia DR3 cone query with Bailer-Jones (EDR3) distances, cached to disk.

Queries go to the ESA Gaia archive TAP service, which hosts gaiadr3.gaia_source
and the Bailer-Jones et al. (2021) distances (external.gaiaedr3_distance).
Anonymous sync queries there are stopped after about 60 s, so a cone is split
into small sub-cones (no table join), and the distances are then looked up by
source_id in chunks. Gaia data: ESA/Gaia/DPAC, CC BY-NC 3.0 IGO. Results are
cached per field; nothing is redistributed.
"""
import os
import time
import numpy as np
from astropy.table import Table

GAIA_TAP = os.environ.get("STARFIELD3D_GAIA_TAP", "https://gea.esac.esa.int/tap-server/tap/sync")
HIPPARCOS_TAP = os.environ.get("STARFIELD3D_HIPPARCOS_TAP", "https://dc.g-vo.org/tap/sync")
SUB_RADIUS = 0.5          # deg; most G<18.5 sub-cones finish in ~15 s; slower ones are split
MAX_SPLIT = 3             # a cone that times out is split in 7, up to this many times
ID_CHUNK = 2000           # source_ids per distance lookup
_session = None


class QueryTimeout(RuntimeError):
    """The service stopped the query for running too long (ESA: ~60 s anonymous)."""


def _http():
    """One shared requests session with a generic User-Agent."""
    global _session
    if _session is None:
        import requests
        from . import __version__
        _session = requests.Session()
        _session.headers["User-Agent"] = f"starfield3d/{__version__} (python-requests)"
    return _session


def _tap(url, adql, tries=4):
    """Run one ADQL query on a TAP sync endpoint; lower-case column names."""
    import io
    from astropy.io.votable import parse_single_table
    import requests
    err = None
    for k in range(tries):
        try:
            r = _http().post(url, data=dict(REQUEST="doQuery", LANG="ADQL", QUERY=adql,
                                            MAXREC=2_000_000, FORMAT="votable"), timeout=300)
            if r.status_code == 408 or (r.status_code >= 400 and b"timeout" in r.content[:2000].lower()):
                raise QueryTimeout(f"Gaia query timed out at {url}")
            r.raise_for_status()
            t = parse_single_table(io.BytesIO(r.content)).to_table()
            for c in t.colnames:
                t.rename_column(c, c.lower())
            return t
        except QueryTimeout:
            raise                                   # retrying won't help: caller splits
        except requests.exceptions.ReadTimeout as e:
            raise QueryTimeout(f"Gaia query timed out at {url}: {e}")
        except Exception as e:                      # 5xx and dropped connections: retry
            err = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"Gaia query failed at {url}: {err}")


def sub_cones(ra, dec, radius_deg, sub=SUB_RADIUS):
    """Centres of cones of radius `sub` that together cover the cone (ra, dec,
    radius_deg): a square grid of spacing sub*sqrt(2) on the tangent plane."""
    if radius_deg <= sub:
        return [(float(ra), float(dec))]
    step = sub * np.sqrt(2) * 0.98
    n = int(np.ceil(radius_deg / step))
    out = []
    r0, d0 = np.radians(ra), np.radians(dec)
    for iy in range(-n, n + 1):
        for ix in range(-n, n + 1):
            x, y = np.radians(ix * step), np.radians(iy * step)
            if np.degrees(np.hypot(x, y)) > radius_deg + sub * 0.71:
                continue
            # gnomonic (tangent-plane) offset back to the sphere
            rho = np.hypot(x, y)
            c = np.arctan(rho)
            if rho == 0:
                out.append((float(ra), float(dec)))
                continue
            d = np.arcsin(np.cos(c) * np.sin(d0) + y * np.sin(c) * np.cos(d0) / rho)
            a = r0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
            out.append((float(np.degrees(a) % 360), float(np.degrees(d))))
    return out


def split7(ra, dec, r):
    """Centres of 7 cones of radius r/2 that cover the cone (ra, dec, r): the
    centre plus a hexagon at r*sqrt(3)/2 (the optimal 7-disc covering)."""
    out = [(float(ra), float(dec))]
    for k in range(6):
        a = np.radians(60 * k)
        dd = r * np.sqrt(3) / 2 * np.sin(a)
        da = r * np.sqrt(3) / 2 * np.cos(a) / max(np.cos(np.radians(dec + dd)), 1e-6)
        out.append((float((ra + da) % 360), float(dec + dd)))
    return out


def query_gaia(ra, dec, radius_deg, gmax, cache, tap_url=None, log=print):
    """Gaia stars (with distances) in one cone, split into sub-cones as needed."""
    if os.path.exists(cache):
        return Table.read(cache)
    sub = min(radius_deg, SUB_RADIUS)

    def trim(g):
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        sep = SkyCoord(np.asarray(g["ra"]) * u.deg, np.asarray(g["dec"]) * u.deg).separation(
            SkyCoord(ra * u.deg, dec * u.deg)).deg
        return g[sep <= radius_deg]
    return query_cones(sub_cones(ra, dec, radius_deg), sub, gmax, cache, tap_url, log, trim)


def query_cones(centres, sub, gmax, cache, tap_url=None, log=print, trim=None):
    """Gaia stars in a set of cones of radius `sub` deg (each <= SUB_RADIUS),
    merged, optionally trimmed, then joined to Bailer-Jones distances by
    source_id. Cached to `cache`."""
    if os.path.exists(cache):
        return Table.read(cache)
    from concurrent.futures import ThreadPoolExecutor
    from astropy.table import vstack, unique, join
    url = tap_url or GAIA_TAP

    def cone(c, r=sub, depth=0):
        q = f"""
        SELECT source_id, ra, dec, phot_g_mean_mag AS gmag, bp_rp,
               parallax, parallax_over_error, ag_gspphot
        FROM gaiadr3.gaia_source
        WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {c[0]}, {c[1]}, {r}))
          AND phot_g_mean_mag < {gmax}"""
        try:
            return _tap(url, q)
        except QueryTimeout:
            if depth >= MAX_SPLIT:
                raise RuntimeError(f"Gaia cone at ({c[0]:.3f}, {c[1]:.3f}) still times out at "
                                   f"{r:.3f} deg; try a lower --gmax")
            log(f"  gaia: cone of {r:.2f} deg at ({c[0]:.2f}, {c[1]:.2f}) timed out; splitting it")
            return vstack([cone(cc, r / 2, depth + 1) for cc in split7(c[0], c[1], r)],
                          metadata_conflicts="silent")

    log(f"  gaia: {len(centres)} cone(s) of {sub:.2f} deg from {url.split('/')[2]}")
    from concurrent.futures import as_completed
    t0, parts, step = time.time(), [], max(1, len(centres) // 5)
    with ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(cone, c) for c in centres]
        for k, fu in enumerate(as_completed(futs), 1):
            parts.append(fu.result())
            if len(centres) > 12 and (k % step == 0 or k == len(centres)):
                log(f"  gaia: {k} of {len(centres)} cones done ({time.time() - t0:.0f} s; crowded "
                    f"Milky Way fields can take several minutes)")
    g = unique(vstack(parts, metadata_conflicts="silent"), keys="source_id")
    if trim is not None:
        g = trim(g)
    ids = np.asarray(g["source_id"], dtype=np.int64)

    def dist(chunk):
        return _tap(url, "SELECT source_id, r_med_geo, r_lo_geo, r_hi_geo, r_med_photogeo "
                         "FROM external.gaiaedr3_distance WHERE source_id IN ("
                    + ",".join(str(int(i)) for i in chunk) + ")")

    if len(ids):
        with ThreadPoolExecutor(4) as ex:
            ds = list(ex.map(dist, [ids[i:i + ID_CHUNK] for i in range(0, len(ids), ID_CHUNK)]))
        d = unique(vstack(ds, metadata_conflicts="silent"), keys="source_id")
        import warnings
        from astropy.utils.metadata import MergeConflictWarning
        with warnings.catch_warnings():               # column descriptions differ between tables
            warnings.simplefilter("ignore", MergeConflictWarning)
            t = join(g, d, keys="source_id", join_type="left")
    else:
        t = g
        for c in ("r_med_geo", "r_lo_geo", "r_hi_geo", "r_med_photogeo"):
            t[c] = np.zeros(0)
    log(f"  gaia: {len(t)} stars, {np.isfinite(best_distance_pc(t)).mean() if len(t) else 0:.0%} "
        f"with a distance")
    t.write(cache, overwrite=True)
    return t


def best_distance_pc(t):
    """Photogeometric distance if present, else geometric, else 1/parallax."""
    d = np.array(t["r_med_photogeo"].filled(np.nan) if hasattr(t["r_med_photogeo"], "filled")
                 else t["r_med_photogeo"], float)
    g = np.array(t["r_med_geo"].filled(np.nan) if hasattr(t["r_med_geo"], "filled")
                 else t["r_med_geo"], float)
    d = np.where(np.isfinite(d), d, g)
    plx = np.array(t["parallax"].filled(np.nan) if hasattr(t["parallax"], "filled")
                   else t["parallax"], float)
    inv = np.where(plx > 0.05, 1000.0 / np.maximum(plx, 1e-3), np.nan)
    d = np.where(np.isfinite(d), d, inv)
    if "dist_override" in t.colnames:              # Hipparcos fallback / --star-pc
        o = np.asarray(t["dist_override"], float)
        d = np.where(np.isfinite(o), o, d)
    return d


def _col(t, name):
    c = t[name]
    return np.array(c.filled(np.nan) if hasattr(c, "filled") else c, float)


def hipparcos_fallback(t, cache, gbright=9.0, poe_min=5.0, log=print):
    """Distances for bright Gaia stars whose Gaia distance is missing or poor
    (parallax/error < poe_min; Gaia DR3 lacks or mangles parallaxes for many
    G < 4 stars), from the Hipparcos main catalogue at the GAVO TAP service.
    Hipparcos is used when it measures the parallax better than Gaia (and at
    least 3 sigma). Returns an array aligned with t (NaN where not filled); the
    lookups are cached."""
    import json
    out = np.full(len(t), np.nan)
    gm = np.asarray(t["gmag"], float)
    poe = _col(t, "parallax_over_error")
    poe = np.where(np.isfinite(poe), poe, 0.0)
    nodist = ~np.isfinite(best_distance_pc(t))
    need = np.where((gm < gbright) & (nodist | (poe < poe_min)))[0]
    done = json.load(open(cache)) if os.path.exists(cache) else {}
    offline = False
    for i in need:
        key = str(int(t["source_id"][i]))
        # v2 entries: 60" search (Hipparcos positions are epoch 1991.25, and a
        # nearby bright star can have moved >10" since), matched on magnitude
        if (key not in done or not (done[key] or {}).get("v2")) and not offline:
            ra_i, de_i = float(t["ra"][i]), float(t["dec"][i])
            q = ("SELECT hipno, vmag, parallax, e_parallax, ra, dec FROM hipparcos.main WHERE "
                 f"1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra_i},{de_i},{60/3600}))")
            try:
                r_ = _http().get(HIPPARCOS_TAP, timeout=60,
                                 params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q))
                r_.raise_for_status()
                rows = r_.text.strip().splitlines()[1:]
            except Exception as e:                      # service down: leave it unset
                log(f"hipparcos lookup failed ({e}); poorly measured bright stars fall back to neighbours")
                offline = True
                continue
            rec = dict(v2=True, hip=None)
            best = None
            for row in rows:
                hip, vmag, plx, eplx, hra, hde = row.split(",")
                if not vmag or not plx or not eplx or abs(float(vmag) - gm[i]) > 2.0:
                    continue
                sep = np.hypot((float(hra) - ra_i) * np.cos(np.radians(de_i)), float(hde) - de_i) * 3600
                if best is None or sep < best[0]:
                    best = (sep, hip, vmag, plx, eplx)
            if best:
                sep, hip, vmag, plx, eplx = best
                plx_mas, e_mas = float(plx) * 3.6e6, float(eplx) * 3.6e6   # stored in degrees
                rec.update(hip=int(hip), vmag=float(vmag), plx_mas=plx_mas, e_mas=e_mas,
                           sep_arcsec=round(sep, 1))
            done[key] = rec
        r = done.get(key)
        if not r or not r.get("hip") or r["plx_mas"] <= 0:
            continue
        hpoe = r["plx_mas"] / r["e_mas"]
        if hpoe >= 3 and hpoe > poe[i]:
            out[i] = 1000.0 / r["plx_mas"]
            why = "no Gaia distance" if nodist[i] else f"Gaia plx/err {poe[i]:.1f}"
            log(f"  G {gm[i]:.2f} star at {float(t['ra'][i]):.4f} {float(t['dec'][i]):+.4f}: {why}; "
                f"Hipparcos HIP {r['hip']} plx {r['plx_mas']:.2f}+-{r['e_mas']:.2f} mas -> {out[i]:.0f} pc")
    json.dump(done, open(cache, "w"), indent=1)
    return out


def neighbour_fill(t, override, gbright=9.0, poe_min=5.0, poe_good=10.0, k=15, log=print):
    """Bright stars still without a usable distance (none, or Gaia plx/err <
    poe_min, and no better Hipparcos value in `override`) get the median
    distance of their k nearest well-measured neighbours (plx/err >= poe_good,
    G < 14) on the sky: bright stars in a nebula field are mostly members of
    its cluster. Returns `override` with those filled."""
    from scipy.spatial import cKDTree
    out = np.array(override, float)
    gm = np.asarray(t["gmag"], float)
    poe = _col(t, "parallax_over_error")
    poe = np.where(np.isfinite(poe), poe, 0.0)
    d = best_distance_pc(t)
    bad = (gm < gbright) & ~np.isfinite(out) & (~np.isfinite(d) | (poe < poe_min))
    good = np.isfinite(d) & (poe >= poe_good) & (gm < 14)
    if not bad.any() or good.sum() < 3:
        return out
    ra, dec = np.radians(_col(t, "ra")), np.radians(_col(t, "dec"))
    xyz = np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    gi = np.where(good)[0]
    tree = cKDTree(xyz[gi])
    kk = min(k, len(gi))
    for i in np.where(bad)[0]:
        dist, j = tree.query(xyz[i], kk)
        nb = d[gi[np.atleast_1d(j)]]
        out[i] = float(10 ** np.median(np.log10(nb)))
        lo, hi = np.percentile(nb, [16, 84])
        was = f"Gaia {d[i]:.0f} pc at plx/err {poe[i]:.1f}" if np.isfinite(d[i]) else "no distance"
        log(f"  G {gm[i]:.2f} star at {float(t['ra'][i]):.4f} {float(t['dec'][i]):+.4f} ({was}): "
            f"fitted to its {kk} nearest well-measured neighbours, {out[i]:.0f} pc "
            f"(16-84% {lo:.0f}-{hi:.0f}, within {np.degrees(np.max(dist)) * 60:.0f}')")
    return out
