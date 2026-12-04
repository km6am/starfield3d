"""Star detection/segmentation on a stars-only layer, and plate solving vs Gaia."""
import numpy as np
from scipy import ndimage as ndi
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.wcs.utils import fit_wcs_from_points


def detect(stars_rgb, thresh=0.03, grow=3):
    """Segment stars. Returns (labels, table dict of x, y, flux, npix)."""
    lum = stars_rgb.mean(axis=2)
    sm = ndi.gaussian_filter(lum, 1.0)
    core = sm > thresh
    core = ndi.binary_opening(core, iterations=1)
    lab, n = ndi.label(core)
    # grow each star region so halos/spikes go with the star; ties go to the
    # nearest core (distance transform keeps blobs from swallowing each other)
    if grow:
        _, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        near = lab[iy, ix]
        halo = (ndi.gaussian_filter(lum, 2.0) > thresh * 0.15)
        reach = ndi.binary_dilation(core, iterations=grow) | halo
        lab = np.where(reach, near, 0)
    idx = np.arange(1, n + 1)
    flux = ndi.sum(lum, lab, idx)
    cy, cx = np.array(ndi.center_of_mass(sm * core, lab * core, idx)).T
    npix = ndi.sum(np.ones_like(lum), lab, idx)
    return lab, dict(x=cx, y=cy, flux=flux, npix=npix)


def _tan_project(ra, dec, ra0, dec0):
    """Gnomonic standard coordinates (deg)."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    cosc = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / cosc
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc
    return np.degrees(xi), np.degrees(eta)


def _render(xy, wts, shape, binsz, sigma=1.0):
    img = np.zeros(shape, np.float32)
    ix = np.round(xy[:, 0] / binsz).astype(int) + shape[1] // 2
    iy = np.round(xy[:, 1] / binsz).astype(int) + shape[0] // 2
    ok = (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (iy < shape[0])
    np.add.at(img, (iy[ok], ix[ok]), wts[ok])
    return ndi.gaussian_filter(img, sigma)


def coarse_solve(det, xi_pix, eta_pix, gmag, w, h, n=800, binsz=8,
                 angles=np.arange(0, 360, 0.5), scales=(1.0,), log=print):
    """Grid over parity/rotation/scale; FFT cross-correlation for translation.

    Detections and catalogue are both centred on the image centre. Returns a
    function mapping catalogue standard coords (pixels at prior scale) to image
    pixels, plus a score.
    """
    R = 0.5 * min(w, h)
    dx, dy = det["x"] - w / 2, det["y"] - h / 2
    sel = np.hypot(dx, dy) < R
    o = np.where(sel)[0]
    o = o[np.argsort(-det["flux"][o])][:n]
    D_xy = np.c_[dx[o], dy[o]]
    gsel = np.hypot(xi_pix, eta_pix) < 1.3 * R
    gi = np.where(gsel)[0]
    gi = gi[np.argsort(gmag[gi])][: int(n * 1.6)]
    G = np.c_[xi_pix[gi], -eta_pix[gi]]          # image y grows downward
    N = 1 << int(np.ceil(np.log2(2.2 * R / binsz)))
    shape = (N, N)
    Dimg = _render(D_xy, np.ones(len(o), np.float32), shape, binsz)
    FD = np.fft.rfft2(Dimg)
    best = (-np.inf,)
    for parity in (1, -1):
        Gp = G * [parity, 1]
        for sc in scales:
            for a in angles:
                th = np.radians(a)
                c, s_ = np.cos(th), np.sin(th)
                Gr = sc * (Gp @ np.array([[c, s_], [-s_, c]]))
                Cimg = _render(Gr, np.ones(len(Gr), np.float32), shape, binsz)
                cc = np.fft.irfft2(FD * np.conj(np.fft.rfft2(Cimg)), s=shape)
                k = np.argmax(cc)
                py, px = np.unravel_index(k, shape)
                z = (cc[py, px] - cc.mean()) / cc.std()
                if z > best[0]:
                    sy = (py + N // 2) % N - N // 2
                    sx = (px + N // 2) % N - N // 2
                    best = (z, parity, sc, a, sx * binsz, sy * binsz)
    z, parity, sc, a, tx, ty = best
    log(f"coarse solve: z={z:.1f} parity={parity} scale={sc} rot={a} shift=({tx},{ty})")
    th = np.radians(a)
    M = sc * np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])

    def cat_to_img(xi_p, eta_p):
        p = np.c_[parity * xi_p, -eta_p] @ M
        return p[:, 0] + tx + w / 2, p[:, 1] + ty + h / 2
    return cat_to_img, z


def solve(det, gaia, ra0, dec0, scale_arcsec, shape, sip=3, log=print, min_z=8.0, **kw):
    """Solve given approx centre and scale. Returns (wcs, match idx, info)."""
    h, w = shape
    xi, eta = _tan_project(np.asarray(gaia["ra"]), np.asarray(gaia["dec"]), ra0, dec0)
    s = scale_arcsec / 3600.0
    cat_to_img, z = coarse_solve(det, xi / s, eta / s, np.asarray(gaia["gmag"]), w, h,
                                 log=log, **kw)
    if z < min_z:
        raise RuntimeError(f"plate solve failed (correlation z={z:.1f})")
    allx = np.c_[det["x"], det["y"]]
    gmag = np.asarray(gaia["gmag"])
    gra, gdec = np.asarray(gaia["ra"]), np.asarray(gaia["dec"])
    from scipy.spatial import cKDTree
    # 1) robust affine refinement in standard coords, bright stars only
    P = np.c_[xi / s, eta / s]
    gx, gy = cat_to_img(P[:, 0], P[:, 1])
    bright = np.argsort(-det["flux"])[:800]
    gb = np.where(gmag < 14.5)[0]
    A = None
    for rad in (40.0, 20.0, 10.0, 6.0, 4.0, 3.0):
        tree = cKDTree(np.c_[gx[gb], gy[gb]])
        dist, j = tree.query(allx[bright], distance_upper_bound=rad)
        ok = np.isfinite(dist)
        Xc = np.c_[P[gb[j[ok]]], np.ones(ok.sum())]
        Y = allx[bright][ok]
        for _ in range(3):
            A, *_ = np.linalg.lstsq(Xc, Y, rcond=None)
            r = np.hypot(*(Xc @ A - Y).T)
            keep = r < max(3 * 1.4826 * np.median(r), 1.0)
            Xc, Y = Xc[keep], Y[keep]
        pred = np.c_[P, np.ones(len(P))] @ A
        gx, gy = pred[:, 0], pred[:, 1]
        log(f"  affine r={rad}: {len(Y)} matches, rms {np.sqrt(np.mean(r[keep]**2)):.2f}px")
    # 2) TAN-SIP fit on the full catalogue, tight radius
    wcs = None
    for rad, deg in ((3.0, None), (2.0, 2), (1.5, sip), (1.5, sip)):
        if wcs is not None:
            gx, gy = wcs.world_to_pixel(SkyCoord(gra * u.deg, gdec * u.deg))
        tree = cKDTree(np.c_[gx, gy])
        dist, j = tree.query(allx, distance_upper_bound=rad)
        ok = np.isfinite(dist)
        world = SkyCoord(gra[j[ok]] * u.deg, gdec[j[ok]] * u.deg)
        wcs = fit_wcs_from_points((allx[ok, 0], allx[ok, 1]), world, projection="TAN",
                                  sip_degree=deg)
        log(f"  wcs r={rad} sip={deg}: {ok.sum()} matches")
    gx, gy = wcs.world_to_pixel(SkyCoord(gra * u.deg, gdec * u.deg))
    tree = cKDTree(np.c_[gx, gy])
    dist, j = tree.query(allx, distance_upper_bound=2.0)
    ok = np.isfinite(dist)
    info = dict(coarse_z=float(z), n_match=int(ok.sum()),
                rms_px=float(np.sqrt(np.mean(dist[ok] ** 2))))
    return wcs, np.where(ok, j, -1), info


def wcs_match_fraction(wcs, det, gaia, shape, n=400, tol=3.0, gmax=13.0):
    """Fraction of the n brightest detections within tol px of a Gaia star
    (G < gmax) projected through wcs."""
    from scipy.spatial import cKDTree
    h, w = shape
    g = np.asarray(gaia["gmag"]) < gmax
    if g.sum() < 10 or len(det["x"]) < 10:
        return 0.0
    with np.errstate(invalid="ignore"):
        gx, gy = wcs.all_world2pix(np.asarray(gaia["ra"])[g], np.asarray(gaia["dec"])[g], 0, quiet=True)
    ok = np.isfinite(gx) & np.isfinite(gy) & (gx > -5) & (gx < w + 5) & (gy > -5) & (gy < h + 5)
    if ok.sum() < 10:
        return 0.0
    o = np.argsort(-np.asarray(det["flux"]))[:n]
    d, _ = cKDTree(np.c_[gx[ok], gy[ok]]).query(np.c_[det["x"][o], det["y"][o]], distance_upper_bound=tol)
    return float(np.isfinite(d).mean())
