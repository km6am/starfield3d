"""Give every detected star its Gaia distance.

Each blob in the stars layer takes the distance of the brightest Gaia star
inside its footprint. A blob holding several Gaia stars (a bright star's halo
grown over its neighbours) is taken apart: the brightest star's PSF is
modelled and subtracted and the others' light is lifted out to their own
distances. Diffraction spikes, modelled from the linear stars image (psf.py),
go with their own star.
"""
import numpy as np
from scipy.spatial import cKDTree

from .gaia import best_distance_pc


def _psf_model(lum, inb, cx, cy, pct=30):
    """Radial model of the blob's brightest star centred on (cx, cy) in window
    coordinates: per 1 px ring the pct-th percentile of the blob's pixels
    (low, so fainter stars and spikes in the ring don't count), forced to fall
    monotonically outward. Evaluated over the whole window."""
    yy, xx = np.indices(lum.shape)
    r = np.hypot(xx - cx, yy - cy)
    ri = r.astype(int)
    v, k = lum[inb], ri[inb]
    o = np.argsort(k, kind="stable")
    v, k = v[o], k[o]
    ks, starts = np.unique(k, return_index=True)
    prof = np.array([np.percentile(seg, pct) for seg in np.split(v, starts[1:])])
    prof = np.minimum.accumulate(prof)
    return np.interp(r, ks + 0.5, prof, left=prof[0], right=0.0).astype(np.float32)


def _own_light(res, cx, cy, win):
    """Light of one star in a PSF-subtracted residual. Its radial profile P
    (ring medians, forced to fall outward) is measured out to `win` px, and the
    floor is the median of the outer 3 px ring (what is left of halos, spikes,
    nebula residue). The star's light is the residual above the floor within
    2 px of its centre, and beyond that at most P - floor, so a neighbour that
    pokes above the profile stays put, and the patch fades to nothing with no
    edge. Returns (ya, xa, own) in the window coordinates of `res`, or None
    when the star doesn't stand out."""
    hh, ww = res.shape
    xa, ya = max(int(cx) - win, 0), max(int(cy) - win, 0)
    xb, yb = min(int(cx) + win + 1, ww), min(int(cy) + win + 1, hh)
    R_ = res[ya:yb, xa:xb]
    if R_.size < 49:
        return None
    yy, xx = np.indices(R_.shape)
    r = np.hypot(xx + xa - cx, yy + ya - cy)
    outer = (r >= win - 3) & (r <= win)
    if outer.sum() < 8:
        return None
    floor = float(np.median(R_[outer]))
    noise = 1.4826 * float(np.median(np.abs(R_[outer] - floor)))
    peak = float(R_[r < 1.6].max()) if (r < 1.6).any() else -1.0
    if peak - floor < max(0.015, 5 * noise):
        return None
    ri = r.astype(int)
    prof = np.array([np.median(R_[ri == k]) if (ri == k).any() else floor for k in range(win + 1)])
    prof = np.maximum(np.minimum.accumulate(prof) - floor, 0)
    P = np.interp(r, np.arange(win + 1) + 0.5, prof, left=prof[0], right=0.0)
    above = np.clip(R_ - floor, 0, None)
    own = np.where(r <= 2.0, above, np.minimum(above, P))
    return ya, xa, own.astype(np.float32)


def split_bright_blobs(labels, det, gx, gy, gm, dpc, stars, min_sep=3.0, log=print):
    """A blob that holds several Gaia stars (a bright star's halo has grown
    over its neighbours) keeps the distance of its brightest star, whose PSF
    is modelled from the blob's own radial profile (_psf_model) and subtracted.
    Every other Gaia star with a distance that stands out in the residual has
    its own light lifted out as a patch drawn at its own distance (_own_light).
    The PSF, spikes and anything without a Gaia match stay with the brightest
    star, and since light is split rather than pixels, nothing leaves a hole.
    Modifies `stars` in place (patch light removed). Returns (owner per blob:
    the Gaia index it is tied to or -1; patches as (gaia index, y0, x0, rgb))."""
    from scipy import ndimage as ndi
    h, w = labels.shape
    ix, iy = np.round(gx).astype(int), np.round(gy).astype(int)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    glab = np.zeros(len(gx), int)
    glab[ok] = labels[iy[ok], ix[ok]]
    by_blob = {}
    for c in np.where(glab > 0)[0]:
        by_blob.setdefault(int(glab[c]), []).append(c)
    owner = np.full(len(det["x"]), -1)
    patches = []
    nblob = 0
    slices = ndi.find_objects(labels)
    for b, mem in by_blob.items():
        mem = sorted(mem, key=lambda c: gm[c])
        keep = []
        for c in mem:                       # pairs closer than min_sep stay one star
            if all(np.hypot(gx[c] - gx[k], gy[c] - gy[k]) >= min_sep for k in keep):
                keep.append(c)
        if len(keep) < 2:
            continue
        o = keep[0]
        owner[b - 1] = o
        det["x"][b - 1], det["y"][b - 1] = gx[o], gy[o]
        sl = slices[b - 1]
        y0, x0 = sl[0].start, sl[1].start
        S = stars[sl]                                   # view: edits go to `stars`
        inb = labels[sl] == b
        lum = S.mean(2)
        res = lum - _psf_model(lum, inb, gx[o] - x0, gy[o] - y0)
        n0 = len(patches)
        for c in keep[1:]:
            if not np.isfinite(dpc[c]):
                continue
            win = 70 if gm[c] < 10 else 50 if gm[c] < 11.5 else 25 if gm[c] < 13 else 10
            p = _own_light(res, gx[c] - x0, gy[c] - y0, win)
            if p is None:
                continue
            ya, xa, own = p
            hh, ww = own.shape
            Lw = lum[ya:ya + hh, xa:xa + ww]
            own = np.minimum(own, Lw) * inb[ya:ya + hh, xa:xa + ww]
            if not (own > 0).any():
                continue
            frac = np.where(Lw > 1e-6, own / np.maximum(Lw, 1e-6), 0)[..., None]
            Sw = S[ya:ya + hh, xa:xa + ww]
            rgb = Sw * frac
            Sw -= rgb
            Lw -= own
            res[ya:ya + hh, xa:xa + ww] -= own
            patches.append((c, y0 + ya, x0 + xa, rgb.astype(np.float32)))
        nblob += len(patches) > n0
    if nblob:
        log(f"  {nblob} blob(s) hold several stars: brightest star's PSF subtracted, "
            f"{len(patches)} other stars lifted out to their own distance"
)
    return owner, patches


def spike_patches(stars, gx, gy, gm, dpc, P, vis=5.0, gamma=0.4, log=print):
    """Diffraction spikes go with their own star. Every Gaia star is modelled
    with the PSF template from the linear image (psf.py) into one model image
    A. Each star with visible spikes (model > vis * noise at 10 px) and a
    distance takes, along its spikes, its part of each stars-layer pixel,
    whatever blob the pixel is in: in linear terms the pixel is sky B + spike
    S + everyone else O, and with the stretch approximated as f(x) = x^gamma
    the spike's part is (f(B+S+O) - f(B+O)) / (f(B+S+O) - f(B)). The rest
    stays where it was, so a spike crossing another star's halo leaves the
    halo behind. Modifies `stars` in place; returns patches (gaia index, y0,
    x0, rgb) drawn at the star's own distance."""
    from . import psf as psfmod
    h, w = stars.shape[:2]
    F = P["C"] * 10 ** (-0.4 * gm)
    inside = (gx > -50) & (gx < w + 50) & (gy > -50) & (gy < h + 50) & (gm < 17.5)
    A = np.zeros((h, w), np.float32)
    for j in np.where(inside)[0]:
        p = psfmod.place(P, F[j], gx[j], gy[j], (h, w))
        if p is not None:
            ya, xa, m = p
            A[ya:ya + m.shape[0], xa:xa + m.shape[1]] += m
    bright = np.where(inside & np.isfinite(dpc) & (F * P["env_sp"][10] > vis * P["sigma"]))[0]
    bright = bright[np.argsort(gm[bright])]
    B = max(float(P.get("sky", 0.0)), P["sigma"])
    fB = B ** gamma
    patches, npx = [], 0
    for c in bright:
        rk = min(psfmod.star_radius(P, F[c], key="Tsp"), P["R"] - 1)
        p = psfmod.place(P, F[c], gx[c], gy[c], (h, w), r_max=rk, key="Tsp")
        q = psfmod.place(P, F[c], gx[c], gy[c], (h, w), r_max=rk)
        if p is None or q is None:
            continue
        ya, xa, m = p
        hh, ww = m.shape
        Aw = A[ya:ya + hh, xa:xa + ww]
        O = np.maximum(Aw - q[2], 0) + (q[2] - m).clip(0)   # everyone else + this star's own non-spike light
        tot = (B + m + O) ** gamma
        share = np.where(m > 3 * P["sigma"], (tot - (B + O) ** gamma) / np.maximum(tot - fB, 1e-12), 0)
        share = np.clip(share, 0, 1).astype(np.float32)
        nz = np.nonzero(share > 0.02)
        if len(nz[0]) < 5:
            continue
        a0, a1, b0, b1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
        Sw = stars[ya + a0:ya + a1, xa + b0:xa + b1]
        rgb = Sw * share[a0:a1, b0:b1, None]
        Sw -= rgb
        patches.append((c, ya + a0, xa + b0, rgb.astype(np.float32)))
        npx += int((share > 0.5).sum())
    if patches:
        log(f"  diffraction spikes of {len(patches)} stars drawn with their own star (~{npx} px mostly spike)")
    return patches


def assign_star_distances(det, labels, wcs, g, rng, stars, P=None, log=print):
    """Each blob takes the distance of the brightest Gaia star inside it (by
    its label footprint, so big halos still match); blobs with no Gaia star
    inside fall back to a small radius around their centroid; else a draw from
    faint field stars. Blobs holding several visible stars are split first.
    Returns (L, matched, det) and modifies labels."""
    dpc = best_distance_pc(g)
    gx, gy = wcs.all_world2pix(np.asarray(g["ra"]), np.asarray(g["dec"]), 0)
    gm = np.asarray(g["gmag"], float)
    spk = spike_patches(stars, gx, gy, gm, dpc, P, log=log) if P is not None else []
    owner, patches = split_bright_blobs(labels, det, gx, gy, gm, dpc, stars, log=log)
    h, w = labels.shape
    ix, iy = np.round(gx).astype(int), np.round(gy).astype(int)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    glab = np.zeros(len(gx), int)
    glab[ok] = labels[iy[ok], ix[ok]]
    inside = {}
    for c in np.where(glab > 0)[0]:
        inside.setdefault(int(glab[c]) - 1, []).append(c)
    tree = cKDTree(np.c_[gx, gy])
    n = len(det["x"])
    L = np.full(n, np.nan)
    rad = np.clip(0.3 * np.sqrt(det["npix"]), 2.0, 8.0)
    bright_nodist = []
    for i in range(n):
        if owner[i] >= 0:
            cand = [owner[i]] + [c for c in inside.get(i, []) if c != owner[i]]
            top = owner[i]
        else:
            cand = inside.get(i) or tree.query_ball_point((det["x"][i], det["y"][i]), rad[i])
            if not cand:
                continue
            top = min(cand, key=lambda c: gm[c])
        withd = [c for c in cand if np.isfinite(dpc[c])]
        if np.isfinite(dpc[top]):
            L[i] = np.log10(dpc[top])
        elif gm[top] < 9 and (not withd or min(gm[c] for c in withd) > gm[top] + 2):
            bright_nodist.append(i)        # a bright star must not borrow a faint neighbour's distance
        elif withd:
            L[i] = np.log10(dpc[min(withd, key=lambda c: gm[c])])
    matched = np.isfinite(L)
    near_bright = (gm < 9) & np.isfinite(dpc)
    if bright_nodist:
        fill = float(np.median(np.log10(dpc[near_bright]))) if near_bright.any() else np.nanmedian(L)
        L[bright_nodist] = fill
        log(f"  {len(bright_nodist)} bright star(s) with no distance anywhere: put at the median "
            f"of G<9 stars, {10**fill:.0f} pc")
    miss = ~np.isfinite(L)
    pool = np.log10(dpc[np.isfinite(dpc) & (gm > 16)])
    L[miss] = rng.choice(pool, miss.sum())

    # report: every bright star in frame and the distance it is drawn at
    lab_at = np.zeros(len(gx), int)
    lab_at[ok] = labels[iy[ok], ix[ok]]
    br = np.where(ok & (gm < 9))[0]
    lifted = {c for c, *_ in patches}
    wrong = [c for c in br if c not in lifted and (lab_at[c] == 0 or not np.isfinite(dpc[c])
             or abs(L[lab_at[c] - 1] - np.log10(dpc[c])) > 0.05)]
    log(f"  {len(br) - len(wrong)} of {len(br)} stars brighter than G 9 drawn at their own distance")
    for c in sorted(wrong, key=lambda c: gm[c]):
        at = f"{10 ** L[lab_at[c] - 1]:.0f} pc" if lab_at[c] else "no blob (in the starless layer?)"
        log(f"    G {gm[c]:.2f} at ({gx[c]:.0f}, {gy[c]:.0f}), catalogue {dpc[c]:.0f} pc: drawn at {at}")
    extra = [(float(np.log10(dpc[c])), y0, x0, rgb) for c, y0, x0, rgb in patches + spk]
    return L, matched, det, extra
