"""Dust depth map from the Bayestar19 3D dust map.

For each sky direction Bayestar gives cumulative reddening E(d) at 120
distances (distance modulus 4..19 in 0.125 steps).  We take the distance at
which half of the reliably measured dust has been passed: the "dust surface"
the starless nebulosity is assumed to sit on.
"""
import contextlib
import os
import numpy as np
from scipy import ndimage as ndi
from astropy.coordinates import SkyCoord
import astropy.units as u

from .paths import dust_dir

# Map files as dustmaps lays them out under its data_dir.
MAP_FILES = {
    "bayestar": ("bayestar/bayestar2019.h5", "Bayestar19, 0.7 GB, Harvard Dataverse doi:10.7910/DVN/2EJ9TX (CC0)"),
    "edenhofer": ("edenhofer_2023/mean_and_std_healpix.fits",
                  "Edenhofer et al. 2024, 3.25 GB, Zenodo 8187943 (CC BY 4.0)"),
}


def use_data_dir(path=None):
    """Point dustmaps at `path` for this process only. The dustmaps package
    keeps its data_dir in ~/.dustmapsrc and `config[...] = x` saves that file,
    so the in-memory option is set directly instead: nothing is ever written
    to the user's home directory. Returns the directory used."""
    import warnings
    d = os.path.abspath(path or dust_dir())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # "configuration file not found"
        try:
            from dustmaps.config import config
        except ImportError:
            import sys as _sys
            if _sys.platform == "win32":
                raise SystemExit("the 3D dust maps need the healpy package, which has no Windows "
                                 "build. Use --surface laststars (no dust map needed), or run "
                                 "starfield3d under WSL2 (Ubuntu) for the dust maps.")
            raise SystemExit("the dust maps need the optional extra: pip install 'starfield3d[dust]'")
    config._options["data_dir"] = d
    return d


def require_map(name, data_dir=None):
    d = use_data_dir(data_dir)
    rel, what = MAP_FILES[name]
    if not os.path.exists(os.path.join(d, rel)):
        raise SystemExit(f"{name} dust map not found in {d}.\n  {what}\n"
                         f"  Download it once with: starfield3d fetch-dust {name} --dust-dir {d}\n"
                         f"  or use --surface laststars (no download needed).")
    return d


def fetch(name, data_dir=None, log=print):
    """Download a dust map into data_dir with dustmaps' own fetcher."""
    d = use_data_dir(data_dir)
    os.makedirs(d, exist_ok=True)
    rel, what = MAP_FILES[name]
    log(f"downloading {what} into {d}")
    with _user_agent():
        if name == "bayestar":
            from dustmaps.bayestar import fetch as f
            f(version="bayestar2019")
        else:
            from dustmaps.edenhofer2023 import fetch as f
            f()
    return os.path.join(d, rel)


@contextlib.contextmanager
def _user_agent():
    """Give dustmaps' downloads this tool's User-Agent. Harvard Dataverse
    (Bayestar) answers 403 Forbidden to the default 'python-requests/x.y',
    and dustmaps calls requests.get() without headers."""
    import requests.utils
    from . import __version__
    old = requests.utils.default_user_agent
    requests.utils.default_user_agent = lambda name=None: f"starfield3d/{__version__} (python-requests)"
    try:
        yield
    finally:
        requests.utils.default_user_agent = old


def _bayestar(data_dir=None):
    require_map("bayestar", data_dir)
    from dustmaps.bayestar import BayestarQuery
    return BayestarQuery(version="bayestar2019", max_samples=0)


def depth_map(wcs, shape, step=64, frac=0.5, smooth_px=200, data_dir=None, log=print):
    """Return (log10 distance-pc per image pixel, diagnostics dict)."""
    h, w = shape
    gy, gx = np.mgrid[step // 2:h:step, step // 2:w:step]
    ra, dec = wcs.all_pix2world(gx.ravel(), gy.ravel(), 0)
    c = SkyCoord(ra * u.deg, dec * u.deg)
    q = _bayestar(data_dir)
    E, flags = q(c, mode="best", return_flags=True)          # (n, 120)
    dm = np.asarray(getattr(q.distmods, "value", q.distmods))  # (120,)
    dist = 10 ** (dm / 5 + 1)                                  # pc
    # only trust the curve inside Bayestar's per-pixel reliable range: beyond
    # max_reliable the map is extrapolation, so measure "half the dust" up to it
    mlo = np.asarray(flags["min_reliable_distmod"], float)
    mhi = np.asarray(flags["max_reliable_distmod"], float)
    mhi = np.where(np.isfinite(mhi), mhi, dm[-1])
    mlo = np.where(np.isfinite(mlo), mlo, dm[0])
    Emax = np.array([np.interp(m, dm, e) for m, e in zip(mhi, E)])[:, None]
    E = np.minimum(E, Emax)
    Erel = E / np.maximum(Emax, 1e-6)
    k = np.argmax(Erel >= frac, axis=1)
    # sub-bin interpolation of where the cumulative curve crosses `frac`
    k0 = np.clip(k - 1, 0, len(dm) - 1)
    e0, e1 = Erel[np.arange(len(k)), k0], Erel[np.arange(len(k)), k]
    t = np.where(e1 > e0, (frac - e0) / np.maximum(e1 - e0, 1e-9), 0.0)
    dm_half = dm[k0] + np.clip(t, 0, 1) * (dm[k] - dm[k0])
    dm_half = np.clip(dm_half, mlo, mhi)
    L = (dm_half / 5 + 1).reshape(gx.shape)                    # log10 pc
    L = ndi.gaussian_filter(L, smooth_px / step, mode="nearest")
    zoom = (h / L.shape[0], w / L.shape[1])
    Lfull = ndi.zoom(L, zoom, order=3, mode="nearest")[:h, :w]
    dEdd = np.diff(E, axis=1).mean(axis=0)
    diag = dict(distance_pc=dist, mean_cumE=E.mean(axis=0), mean_dE=dEdd,
                L_grid=L, Emax=Emax.reshape(gx.shape), flags=flags)
    log(f"dust surface: median {10**np.median(L):.0f} pc, "
        f"range {10**L.min():.0f}-{10**L.max():.0f} pc, total E median {np.median(Emax):.2f}")
    return Lfull.astype(np.float32), diag


def _edenhofer(data_dir=None):
    require_map("edenhofer", data_dir)
    from dustmaps.edenhofer2023 import Edenhofer2023Query
    return Edenhofer2023Query(integrated=False, flavor="main")


EDENHOFER_RANGE = (69.0, 1250.0)


def depth_map_edenhofer(wcs, shape, n_grid=48, frac=0.5, smooth_px=None, n_dist=400,
                        d_min=None, d_max=None, data_dir=None, log=print):
    """Like depth_map, from the Edenhofer et al. (2024) map (Gaia-based, ~2 pc
    distance bins near 400 pc, 69-1250 pc). Density is sampled along each line
    of sight and integrated here, so the 'half the dust' distance can be taken
    within a chosen range (d_min..d_max) to skip foreground or background clouds.
    n_grid: grid points across the longer image side."""
    h, w = shape
    step = max(8, int(round(max(h, w) / n_grid)))
    smooth_px = smooth_px or 2.5 * step
    gy, gx = np.mgrid[step // 2:h:step, step // 2:w:step]
    ra, dec = wcs.all_pix2world(gx.ravel(), gy.ravel(), 0)
    lo, hi = EDENHOFER_RANGE
    d0, d1 = max(lo, d_min or lo), min(hi, d_max or hi)
    dist = np.geomspace(d0, d1, n_dist)
    q = _edenhofer(data_dir)
    n = ra.size
    c = SkyCoord(np.repeat(ra, n_dist) * u.deg, np.repeat(dec, n_dist) * u.deg,
                 distance=np.tile(dist, n) * u.pc)
    rho = np.asarray(q(c, mode="mean"), float).reshape(n, n_dist)      # E per pc
    rho = np.nan_to_num(rho, nan=0.0)
    dd = np.gradient(dist)
    E = np.cumsum(rho * dd, axis=1)
    Emax = E[:, -1:]
    Erel = E / np.maximum(Emax, 1e-9)
    k = np.argmax(Erel >= frac, axis=1)
    k0 = np.clip(k - 1, 0, n_dist - 1)
    e0, e1 = Erel[np.arange(n), k0], Erel[np.arange(n), k]
    t = np.where(e1 > e0, (frac - e0) / np.maximum(e1 - e0, 1e-12), 0.0)
    Lh = np.log10(dist[k0]) + np.clip(t, 0, 1) * (np.log10(dist[k]) - np.log10(dist[k0]))
    L = Lh.reshape(gx.shape)
    L = ndi.gaussian_filter(L, smooth_px / step, mode="nearest")
    Lfull = ndi.zoom(L, (h / L.shape[0], w / L.shape[1]), order=3, mode="nearest")[:h, :w]
    diag = dict(distance_pc=dist, mean_cumE=E.mean(axis=0), mean_rho=rho.mean(axis=0),
                rho=rho.reshape(gx.shape + (n_dist,)).astype(np.float32),
                L_grid=L, Emax=Emax.reshape(gx.shape))
    pk = dist[np.argmax(rho.mean(axis=0))]
    log(f"Edenhofer dust surface ({d0:.0f}-{d1:.0f} pc): median {10**np.median(L):.0f} pc, "
        f"range {10**L.min():.0f}-{10**L.max():.0f} pc, mean density peaks at {pk:.0f} pc, "
        f"total E median {np.median(Emax):.2f}")
    return Lfull.astype(np.float32), diag
