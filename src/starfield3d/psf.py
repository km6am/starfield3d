"""Empirical PSF, diffraction spikes included, from a linear image.

In linear data every star is the same shape scaled by its flux, so one
template T (normalized to 1 inside r < AP px) times F = C * 10^(-0.4 G) models
any star from its Gaia magnitude. The template is a per-pixel median of
flux-normalized cutouts; at each pixel only the brightest stars that are not
saturated there are used, so the core comes from unsaturated stars and the
halo and spikes from bright ones.
"""
import numpy as np

AP = 6          # aperture radius (px) for photometry and normalization


def orient(lin, gx, gy, gm, log=print):
    """Alignment check of a linear image against Gaia positions: tries as-is,
    flip x, flip y and 180 deg; returns the image in the orientation where
    bright Gaia stars stand out (the same object when as-is), or None when
    they stand out in none."""
    H, W = lin.shape
    sel = np.where((gm < 11) & (gx > 10) & (gx < W - 10) & (gy > 10) & (gy < H - 10))[0][:300]
    bg = float(np.median(lin[::5, ::5]))
    best = None
    for name, fx, fy in (("as is", False, False), ("flipped left-right", True, False),
                         ("flipped top-bottom", False, True), ("rotated 180 deg", True, True)):
        xs = (W - 1 - gx[sel]) if fx else gx[sel]
        ys = (H - 1 - gy[sel]) if fy else gy[sel]
        v = [lin[int(round(y)) - 2:int(round(y)) + 3, int(round(x)) - 2:int(round(x)) + 3].max()
             for x, y in zip(xs, ys)]
        score = float(np.median(v)) / max(bg, 1e-12)
        if best is None or score > best[0]:
            best = (score, name, fx, fy)
    score, name, fx, fy = best
    if score < 3:
        log(f"psf: Gaia stars don't line up with the linear image in any orientation (best {score:.1f}x bg)")
        return None
    log(f"psf: linear image {name} (bright stars {score:.0f}x background)")
    if fx:
        lin = lin[:, ::-1]
    if fy:
        lin = lin[::-1, :]
    return np.ascontiguousarray(lin)


def noise_sigma(lin):
    """Pixel noise from adjacent-pixel differences (robust to nebula)."""
    d = np.diff(lin[::3, :], axis=1).ravel()
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def build_template(lin, gx, gy, gm, R=150, sat=0.8, n_use=15, gmax=14.0, log=print):
    """lin: 2-D linear image (background not subtracted). gx, gy, gm: Gaia
    pixel positions and G magnitudes. Returns dict(T, R, C, sigma)."""
    h, w = lin.shape
    sigma = noise_sigma(lin)
    yy, xx = np.indices((2 * R + 1, 2 * R + 1))
    r = np.hypot(xx - R, yy - R)
    ring = (r >= R - 8) & (r <= R)
    ap = r < AP
    ix, iy = np.round(gx).astype(int), np.round(gy).astype(int)
    ok = (ix >= R) & (ix < w - R) & (iy >= R) & (iy < h - R) & (gm < gmax)
    idx = np.where(ok)[0]
    idx = idx[np.argsort(gm[idx])]
    # isolation: no brighter-or-similar Gaia star (G < own + 2) within 12 px
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[gx, gy])
    cuts, fl, mags = [], [], []
    for c in idx:
        near = [k for k in tree.query_ball_point((gx[c], gy[c]), 12.0) if k != c and gm[k] < gm[c] + 2]
        if near:
            continue
        C = lin[iy[c] - R:iy[c] + R + 1, ix[c] - R:ix[c] + R + 1].astype(np.float32)
        bg = float(np.median(C[ring]))
        satm = C >= sat
        C = C - bg
        C[satm] = np.nan
        cuts.append(C); fl.append(np.nansum(C[ap]) if not satm[ap].any() else np.nan); mags.append(gm[c])
        if len(cuts) >= 150:
            break
    # plus fainter isolated stars across the magnitude range, so the core and
    # the flux scale come from unsaturated ones even in a big, deep field
    rest = idx[idx > -1]
    rest = rest[gm[rest] > (mags[-1] if mags else 0)]
    rng = np.random.default_rng(0)
    for c in rng.permutation(rest)[:3000]:
        if len(cuts) >= 450:
            break
        near = [k for k in tree.query_ball_point((gx[c], gy[c]), 12.0) if k != c and gm[k] < gm[c] + 2]
        if near:
            continue
        C = lin[iy[c] - R:iy[c] + R + 1, ix[c] - R:ix[c] + R + 1].astype(np.float32)
        bg = float(np.median(C[ring]))
        satm = C >= sat
        C = C - bg
        C[satm] = np.nan
        cuts.append(C); fl.append(np.nansum(C[ap]) if not satm[ap].any() else np.nan); mags.append(gm[c])
    o = np.argsort(mags)
    cuts = [cuts[k] for k in o]; fl = [fl[k] for k in o]; mags = [mags[k] for k in o]
    cuts = np.array(cuts); fl = np.array(fl); mags = np.array(mags)
    peak = np.array([np.nanmax(c[r < 2]) if np.isfinite(c[r < 2]).any() else np.nan for c in cuts])
    good = np.isfinite(fl) & (peak > 30 * sigma) & (peak < 0.5 * sat)
    if good.sum() < 10:
        raise RuntimeError(f"psf: only {good.sum()} unsaturated stars with good signal; can't calibrate")
    C0 = float(np.median(fl[good] / 10 ** (-0.4 * mags[good])))
    F = C0 * 10 ** (-0.4 * mags)
    log(f"psf: {len(cuts)} isolated stars, flux scale from {good.sum()} unsaturated "
        f"(scatter {np.std(np.log10(fl[good] / F[good])):.2f} dex), noise {sigma:.2e}")
    N = cuts / F[:, None, None]
    valid = np.isfinite(N)
    rank = np.cumsum(valid, axis=0)                       # stars sorted bright first
    N[~valid | (rank > n_use)] = np.nan
    T = np.nanmedian(N, axis=0)
    T = np.nan_to_num(T, nan=0.0)
    T -= np.median(T[ring])
    # denoise the wings: smooth outside the core, drop what is below 3x the
    # template's own noise (measured in the quadrant-corner background)
    from scipy import ndimage as ndi
    Ts = ndi.gaussian_filter(T, 1.0)
    corner = (r > 0.8 * R) & (np.abs(np.abs(xx - R) - np.abs(yy - R)) > 0.3 * R)
    tn = 1.4826 * np.median(np.abs(Ts[corner] - np.median(Ts[corner])))
    T = np.where(r > 8, Ts, T)
    T = np.where((r > 8) & (Ts < 3 * tn), 0.0, T)
    T = np.clip(T, 0, None)
    T /= T[ap].sum()
    # spikes: what is left after the radial (ring median) profile
    ri = r.astype(int)
    rad = np.array([np.median(T[ri == k]) if (ri == k).any() else 0 for k in range(ri.max() + 1)])
    Tsp = np.clip(T - rad[ri], 0, None)
    Tsp[r < 4] = 0
    # widen a little (so a bright spike wins over a faint star's parallel one
    # a pixel or two off it) and keep only real spike: > 5x the noise between
    # the spikes, which is measured as the median absolute level at r > 20
    Tsp = ndi.gaussian_filter(Tsp, 1.5)
    between = (r > 20) & (Tsp <= np.percentile(Tsp[r > 20], 80))
    tn_sp = 1.4826 * np.median(np.abs(Tsp[between] - np.median(Tsp[between])))
    Tsp = np.where(Tsp > np.median(Tsp[between]) + 5 * tn_sp, Tsp, 0.0)
    # keep only the spike lines themselves: the two strongest directions in the
    # angular profile (20 < r < R), +-3.5 px across; neighbours and halo
    # lumps left in the stack go
    ang = np.degrees(np.arctan2(yy - R, xx - R)) % 180
    sel = (r > 20) & (r < R)
    prof = np.bincount(ang[sel].astype(int) % 180, weights=Tsp[sel], minlength=180)
    prof = ndi.gaussian_filter1d(prof, 1.0, mode="wrap")
    a1 = int(np.argmax(prof))
    d = np.abs((np.arange(180) - a1 + 90) % 180 - 90)
    a2 = int(np.argmax(np.where(d > 30, prof, 0)))
    near = np.zeros_like(r, bool)
    for a in (a1 + 0.5, a2 + 0.5):
        t = np.radians(a)
        near |= np.abs(-(xx - R) * np.sin(t) + (yy - R) * np.cos(t)) < 3.5
    Tsp = np.where(near & (r >= 8), Tsp, 0.0)          # the core always stays with its blob
    spike_angles = (a1 + 0.5, a2 + 0.5)
    # no real spikes (a refractor without spider vanes): the "peaks" are no
    # stronger than the rest of the angular profile
    contrast = min(prof[a1], prof[a2]) / max(np.median(prof), 1e-30)
    if contrast < 4:
        Tsp[:] = 0
        log(f"psf: no diffraction spikes found (angular contrast {contrast:.1f})")
    # envelopes: brightest template value at radius >= r (for per-star cutoffs)
    def envelope(A):
        m = np.array([A[ri == k].max() if (ri == k).any() else 0 for k in range(R + 2)])
        return np.maximum.accumulate(m[::-1])[::-1]
    if Tsp.any():
        log(f"psf: diffraction spikes at {spike_angles[0]:.0f} and {spike_angles[1]:.0f} deg "
            f"(angular contrast {contrast:.0f})")
    return dict(T=T.astype(np.float32), Tsp=Tsp.astype(np.float32), R=R, C=C0, sigma=sigma,
                sky=float(np.median(lin[::4, ::4])),
                env=envelope(T), env_sp=envelope(Tsp))


def star_radius(psf, F, frac=0.05, key="T"):
    """Radius beyond which a star of flux F stays below frac * sigma."""
    env, R = psf["env" if key == "T" else "env_sp"], psf["R"]
    k = np.where(F * env < frac * psf["sigma"])[0]
    return int(k[0]) if len(k) else R


def place(psf, F, x, y, shape, r_max=None, key="T"):
    """Model of a star of flux F at (x, y) in a grid of `shape` (sub-pixel,
    bilinear). Returns (y0, x0, patch) clipped to the grid, or None."""
    from scipy import ndimage as ndi
    T, R = psf[key], psf["R"]
    rk = min(r_max if r_max is not None else star_radius(psf, F, key=key), R - 1)
    if rk < 2:
        rk = 2
    ix, iy = int(np.floor(x)), int(np.floor(y))
    sub = T[R - rk - 1:R + rk + 2, R - rk - 1:R + rk + 2]
    sub = ndi.shift(sub, (y - iy, x - ix), order=1, mode="constant")[:-1, :-1] if (x - ix or y - iy) else sub[:-1, :-1]
    y0, x0 = iy - rk - 1, ix - rk - 1
    ya, xa = max(y0, 0), max(x0, 0)
    yb, xb = min(y0 + sub.shape[0], shape[0]), min(x0 + sub.shape[1], shape[1])
    if ya >= yb or xa >= xb:
        return None
    return ya, xa, (F * sub[ya - y0:yb - y0, xa - x0:xb - x0]).astype(np.float32)

