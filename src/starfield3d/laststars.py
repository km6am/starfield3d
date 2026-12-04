"""The "surface of last stars": the background depth from the farthest stars seen.

Dust hides everything behind it, so in each patch of sky the farthest stars
that still show up mark roughly where the obscuring layer is. For every grid
point we take the k nearest stars that have a Gaia distance and use a high
percentile of their log-distance (the farthest few, robust to single outliers).

Also: a mask for a compact foreground object (e.g. a wind bubble around a
known star) so it can sit at its own distance in front of the background.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def surface(x, y, L, shape, k=80, q=90, step=32, smooth_px=150, log=print):
    """Return per-pixel log10(distance/pc) of the last-stars surface."""
    h, w = shape
    gy, gx = np.mgrid[step // 2:h:step, step // 2:w:step]
    tree = cKDTree(np.c_[x, y])
    dist, ii = tree.query(np.c_[gx.ravel(), gy.ravel()], k)
    Lg = np.percentile(L[ii], q, axis=1).reshape(gx.shape)
    Lg = ndi.gaussian_filter(Lg, smooth_px / step, mode="nearest")
    Lfull = ndi.zoom(Lg, (h / Lg.shape[0], w / Lg.shape[1]), order=3, mode="nearest")[:h, :w]
    log(f"last-stars surface (p{q} of {k} nearest, typical radius "
        f"{np.median(dist[:, -1]):.0f}px): median {10**np.median(Lg):.0f} pc, "
        f"5-95% {10**np.percentile(Lg, 5):.0f}-{10**np.percentile(Lg, 95):.0f} pc")
    return Lfull.astype(np.float32), Lg


def object_mask(lum, x0, y0, thresh=0.05, f=4, grow=6, feather=4, max_r=None):
    """Soft alpha (full res) for the bright compact nebula around pixel (x0, y0).

    Works on a 1/f downsampled, background-subtracted luminance: threshold,
    close, fill holes, take the blob at (or nearest) the star, convex hull.
    """
    from skimage.morphology import convex_hull_image
    h, w = lum.shape
    s = lum[: h - h % f, : w - w % f].reshape(h // f, f, w // f, f).mean((1, 3))
    s = ndi.gaussian_filter(s, 4)
    bg = ndi.median_filter(ndi.zoom(s, 0.25), size=41)
    bg = ndi.zoom(bg, (s.shape[0] / bg.shape[0], s.shape[1] / bg.shape[1]))[: s.shape[0], : s.shape[1]]
    r = s - bg
    r = r / np.percentile(r, 99.9)
    cx, cy = int(x0 / f), int(y0 / f)
    m = ndi.binary_fill_holes(ndi.binary_closing(r > thresh, iterations=12))
    if max_r:
        yy, xx = np.ogrid[: m.shape[0], : m.shape[1]]
        m &= (xx - cx) ** 2 + (yy - cy) ** 2 <= (max_r / f) ** 2
    lab, _ = ndi.label(m)
    k = lab[cy, cx]
    if not k:
        sub = lab[max(cy - 60, 0):cy + 60, max(cx - 60, 0):cx + 60]
        ks, cs = np.unique(sub[sub > 0], return_counts=True)
        if not len(ks):
            raise ValueError("no bright nebula found around the object star")
        k = ks[np.argmax(cs)]
    hull = ndi.binary_dilation(convex_hull_image(lab == k), iterations=grow)
    a = ndi.gaussian_filter(hull.astype(np.float32), feather)
    a = ndi.zoom(a, (h / a.shape[0], w / a.shape[1]), order=1)[:h, :w]
    return np.clip(a, 0, 1).astype(np.float32)


def fill_harmonic(img, alpha, thresh=0.01, grain=True, seed=0):
    """Replace what is under alpha with a smooth surface that meets the
    surrounding pixels exactly all round the hole (Laplace equation, solved
    per channel), plus grain matched to a ring around it. Unlike a blur of the
    surroundings it leaves no step at the hole's edge, so nothing shows when
    the layer lifted out of it moves."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    h, w = alpha.shape
    hole = ndi.binary_dilation(alpha > thresh, iterations=1)
    hole[0, :] = hole[-1, :] = hole[:, 0] = hole[:, -1] = False
    out = img.copy()
    lab, n = ndi.label(hole)
    rng = np.random.default_rng(seed)
    for sl_ in ndi.find_objects(lab):
        ys = slice(max(sl_[0].start - 1, 0), min(sl_[0].stop + 1, h))
        xs = slice(max(sl_[1].start - 1, 0), min(sl_[1].stop + 1, w))
        m = hole[ys, xs]
        sub = img[ys, xs]
        idx = -np.ones(m.shape, int)
        iy, ix = np.where(m)
        idx[iy, ix] = np.arange(len(iy))
        rows, cols, vals = [np.arange(len(iy))], [np.arange(len(iy))], [np.full(len(iy), 4.0)]
        b = np.zeros((len(iy), sub.shape[2]))
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = iy + dy, ix + dx
            inside = idx[ny, nx] >= 0
            rows.append(np.where(inside)[0]); cols.append(idx[ny[inside], nx[inside]])
            vals.append(np.full(inside.sum(), -1.0))
            b[~inside] += sub[ny[~inside], nx[~inside]]
        A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(len(iy), len(iy))).tocsr()
        sol = spsolve(A, b)
        fill = sub.copy()
        fill[iy, ix] = sol.reshape(len(iy), -1)
        if grain:
            ring = ndi.binary_dilation(m, iterations=12) & ~ndi.binary_dilation(m, iterations=2)
            for c in range(sub.shape[2]):
                hp = sub[..., c] - ndi.gaussian_filter(sub[..., c], 2)
                sd = 1.4826 * np.median(np.abs(hp[ring])) if ring.any() else 0.0
                nz = ndi.gaussian_filter(rng.standard_normal(m.shape), 0.7)
                nz *= sd / max(nz.std(), 1e-9)
                fill[..., c] = np.where(m, fill[..., c] + nz, fill[..., c])
        out[ys, xs] = fill
    a = alpha[..., None]
    return (img * (1 - a) + out * a).astype(img.dtype)


def dust_transmission(img, size=75, floor_q=50):
    """Split an image into glow G and dust transmission T with img = G * T.

    The glow behind dark lanes is estimated by a grey closing (fills dark
    features narrower than `size` px) of the luminance. Optical depth
    tau = -ln(lum / envelope) below its `floor_q` percentile is treated as
    texture, not dust, so only clearly dark lanes become absorbing.
    """
    lum = img.mean(2)
    closed = ndi.grey_closing(lum, size=(size, size))
    # smooth the envelope but never above the closing: a plain blur spreads a
    # bright compact nebula outward and fakes a ring of "dust" around it
    env = ndi.gaussian_filter(np.minimum(ndi.gaussian_filter(closed, size / 4), closed), 2)
    G = np.maximum(lum, env)
    ok = G > 1e-3
    tau = np.where(ok, -np.log(np.clip(lum / np.maximum(G, 1e-6), 1e-3, 1)), 0)
    tau = np.maximum(tau - np.percentile(tau[ok], floor_q), 0)
    tau = ndi.gaussian_filter(tau, 1.0)
    T = np.exp(-tau).astype(np.float32)
    glow = np.clip(img / T[..., None], 0, 1).astype(np.float32)
    return glow, T
