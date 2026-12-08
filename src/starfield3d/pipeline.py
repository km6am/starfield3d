"""The render pipeline: images -> WCS -> Gaia -> star distances -> background
depth -> parallax video. Expensive steps are cached in <cache-dir>/<name>/."""
import json
import os
import time
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from . import dust, laststars, wiggle
from . import shell as shellmod
from . import stars as st
from .distances import assign_star_distances
from .gaia import query_gaia, query_cones, SUB_RADIUS, best_distance_pc, hipparcos_fallback, neighbour_fill
from .imageio import load_image, header_keywords, wcs_header_from, solve_hint_from, image_size
from .paths import work_dir


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parse_coord(txt):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    return SkyCoord(txt, unit=(u.hourangle, u.deg)) if ":" in txt or "h" in txt \
        else SkyCoord(*map(float, txt.split()), unit="deg")


# ---------------------------------------------------------------- inputs

def load_layers(a, wd):
    """The three inputs -> stretched starless S, stretched stars T, linear
    stars luminance (for photometry and the PSF)."""
    from .layers import derive_layers
    for flag in ("starless", "stars", "final"):
        if not getattr(a, flag):
            raise SystemExit(f"--{flag} is required (see starfield3d render --help)")
    starless_lin = load_image(a.starless)
    stars_lin = load_image(a.stars)
    final = load_image(a.final)
    S, T, _ = derive_layers(starless_lin, stars_lin, final, log=log)
    lin = (stars_lin.mean(2) if stars_lin.shape[2] > 1 else stars_lin[..., 0]).astype(np.float32)
    return S, T, lin, [a.starless, a.stars, a.final]


# ---------------------------------------------------------------- WCS

def resolve_wcs(a, wd, shape, candidates):
    """Cached WCS, else a FITS-keyword WCS from --wcs-from or any input, else
    None (the caller plate-solves against Gaia). Returns (wcs or None, hint)."""
    h, w = shape
    wcs_path = os.path.join(wd, "wcs.hdr")
    other_grid = None                      # a solution on a different grid: only a hint
    if not os.path.exists(wcs_path):
        for src in ([a.wcs_from] if a.wcs_from else []) + [c for c in candidates if c]:
            if src.lower().endswith(".npy"):
                continue
            hdr = wcs_header_from(src)
            sz = image_size(src)
            if hdr is not None and sz and sz != (w, h):
                log(f"{os.path.basename(src)} is {sz[0]}x{sz[1]}, not {w}x{h} like the inputs: "
                    f"its plate solution is used only as a hint (crop it the same way to use it directly)")
                other_grid = other_grid or (WCS(hdr), sz)
                continue
            if hdr is not None:
                WCS(hdr).to_header(relax=True).totextfile(wcs_path, overwrite=True)
                log(f"WCS taken from {os.path.basename(src)}")
                break
    known = WCS(fits.Header.fromtextfile(wcs_path)) if os.path.exists(wcs_path) else None

    ra, dec, scale = a.ra, a.dec, a.scale
    if a.ref:
        kw = header_keywords(a.ref)
        ra = ra or float(kw["RA"]); dec = dec or float(kw["DEC"])
        scale = scale or 206.265 * float(kw["XPIXSZ"]) / float(kw["FOCALLEN"])
    if known is None and None in (ra, dec, scale):
        for src in candidates:
            if src and not src.lower().endswith(".npy"):
                r_, d_, s_ = solve_hint_from(src)
                ra, dec, scale = ra or r_, dec or d_, scale or s_
    if known is None and other_grid is not None and None in (ra, dec, scale):
        from astropy.wcs.utils import proj_plane_pixel_scales
        ow, (sw, sh) = other_grid
        c0 = ow.all_pix2world([[sw / 2, sh / 2]], 0)[0]
        ra, dec = ra or float(c0[0]), dec or float(c0[1])
        scale = scale or float(np.mean(proj_plane_pixel_scales(ow)) * 3600)
    if known is not None and None in (ra, dec, scale):
        from astropy.wcs.utils import proj_plane_pixel_scales
        c0 = known.all_pix2world([[w / 2, h / 2]], 0)[0]
        ra, dec = ra or float(c0[0]), dec or float(c0[1])
        scale = scale or float(np.mean(proj_plane_pixel_scales(known)) * 3600)
    if None in (ra, dec, scale):
        raise SystemExit(
            "No WCS found and no plate-solve hint. Give one of:\n"
            "  --wcs-from FILE   a plate-solved FITS/XISF on the same pixel grid (e.g. the WBPP master)\n"
            "                    or an astrometry.net / ASTAP .wcs file\n"
            "  --ra DEG --dec DEG --scale ARCSEC_PER_PX   to let starfield3d solve against Gaia\n"
            "  --ref FILE        a raw frame whose header has RA, DEC, FOCALLEN and XPIXSZ")
    log(f"hint: RA {ra:.4f} Dec {dec:.4f} scale {scale:.3f}\"/px")
    return known, (ra, dec, scale), wcs_path


# ---------------------------------------------------------------- Gaia

def import_gaia_table(path, cache, log=print):
    """A user-supplied Gaia table (CSV/FITS/VOTable, e.g. from the ESA archive
    or VizieR) in this tool's column names; missing distance columns become NaN."""
    t = Table.read(path)
    for c in t.colnames:
        t.rename_column(c, c.lower())
    alias = {"phot_g_mean_mag": "gmag", "gmag": "gmag", "rmedgeo": "r_med_geo",
             "rmedphotogeo": "r_med_photogeo", "plx": "parallax", "ra_icrs": "ra", "de_icrs": "dec",
             "rpmed": "r_med_photogeo", "rgeo": "r_med_geo"}
    for k, v in alias.items():
        if k in t.colnames and v not in t.colnames:
            t.rename_column(k, v)
    for need in ("ra", "dec", "gmag"):
        if need not in t.colnames:
            raise SystemExit(f"--gaia-table {path}: needs a '{need}' column")
    if "source_id" not in t.colnames:
        t["source_id"] = np.arange(1, len(t) + 1)
    for opt in ("parallax", "parallax_over_error", "r_med_geo", "r_med_photogeo", "bp_rp"):
        if opt not in t.colnames:
            t[opt] = np.full(len(t), np.nan)
    t.write(cache, overwrite=True)
    log(f"gaia: {len(t)} stars from {os.path.basename(path)}")
    return t


def get_gaia(a, wd, known_wcs, hint, shape):
    h, w = shape
    ra, dec, scale = hint
    gcache = os.path.join(wd, "gaia.fits")
    if a.gaia_table and not os.path.exists(gcache):
        import_gaia_table(a.gaia_table, gcache, log=log)
    radius = 0.5 * np.hypot(w, h) * scale / 3600 * 1.05
    if known_wcs is not None and radius > SUB_RADIUS:
        # cover the image rectangle (not its circumscribed circle) with small cones
        step = SUB_RADIUS * np.sqrt(2) * 0.98 * 3600 / scale          # px
        nx, ny = int(np.ceil(w / step)), int(np.ceil(h / step))
        cx, cy = np.meshgrid((np.arange(nx) + 0.5) * w / nx, (np.arange(ny) + 0.5) * h / ny)
        cra, cdec = known_wcs.all_pix2world(cx.ravel(), cy.ravel(), 0)
        gaia = query_cones(list(zip(cra, cdec)), SUB_RADIUS, a.gmax, gcache, tap_url=a.tap_url,
                           log=log)
    else:
        gaia = query_gaia(ra, dec, radius, a.gmax, gcache, a.tap_url, log=log)
    log(f"gaia: {len(gaia)} stars")
    gaia = Table(gaia)
    ov = hipparcos_fallback(gaia, os.path.join(wd, "hipparcos_fallback.json"), log=log)
    ov = neighbour_fill(gaia, ov, log=log)
    for txt in a.star_pc:
        sra, sdec, spc = map(float, txt.split())
        sep = np.hypot((np.asarray(gaia["ra"]) - sra) * np.cos(np.radians(sdec)),
                       np.asarray(gaia["dec"]) - sdec) * 3600
        j = int(np.argmin(sep))
        if sep[j] > 10:
            raise SystemExit(f"--star-pc {txt}: no Gaia source within 10 arcsec")
        ov[j] = spc
        log(f"  --star-pc: G {float(gaia['gmag'][j]):.2f} star set to {spc:.0f} pc")
    gaia["dist_override"] = ov
    return gaia


# ---------------------------------------------------------------- PSF

def get_psf(wd, lin, stars_shape, wcs, gaia):
    from . import psf as psfmod
    ppath = os.path.join(wd, "psf.npz")
    if os.path.exists(ppath):
        P = dict(np.load(ppath)); P["R"] = int(P["R"])
    else:
        if lin.shape != stars_shape:
            raise SystemExit(f"the linear stars image is {lin.shape}, the final image is {stars_shape}: "
                             "they must be on the same pixel grid")
        gx_, gy_ = wcs.all_world2pix(np.asarray(gaia["ra"]), np.asarray(gaia["dec"]), 0)
        gm_ = np.asarray(gaia["gmag"], float)
        checked = psfmod.orient(lin, gx_, gy_, gm_, log=log)
        if checked is None:
            raise SystemExit("the linear stars image doesn't line up with the Gaia stars "
                             "(is it on the same pixel grid as the final image?)")
        if checked is not lin:
            raise SystemExit("the linear stars image is flipped or rotated relative to the final "
                             "image; all three inputs must share one orientation and crop")
        P = psfmod.build_template(lin, gx_, gy_, gm_, log=log)
        np.savez(ppath, **P)
    log(f"psf template from the linear image: {2 * P['R'] + 1} px, flux scale {P['C']:.3g}")
    return P


# ---------------------------------------------------------------- background depth

def background_depth(a, wd, wcs, gaia, det, star_L, matched, shape):
    h, w = shape
    if a.surface == "laststars":
        sx, sy, sL = det["x"][matched], det["y"][matched], star_L[matched]
        L, _ = laststars.surface(sx, sy, sL, (h, w), log=log)
        return L
    if a.surface == "flat":
        if not a.flat_pc:
            raise SystemExit("--surface flat needs --flat-pc DISTANCE")
        return np.full((h, w), np.log10(a.flat_pc), np.float32)
    if a.surface == "joined":
        from . import clouds
        jpath = os.path.join(wd, "joined_L.npy")
        if os.path.exists(jpath):
            return np.load(jpath)
        cube = clouds.joined_cube(wcs, (h, w), data_dir=a.dust_dir,
                                  cache=os.path.join(wd, "joined_cube.npz"), log=log)
        L = clouds.surface(cube, (h, w))
        log(f"joined dust surface: median {10**np.median(L):.0f} pc, 5-95% "
            f"{10**np.percentile(L, 5):.0f}-{10**np.percentile(L, 95):.0f} pc")
        np.save(jpath, L)
        return L
    if a.surface == "edenhofer":
        rng = a.eden_range or (None, None)
        key = f"main_{rng[0] or 0:.0f}_{rng[1] or 0:.0f}_0.5"
        epath = os.path.join(wd, f"eden_L_{key}.npy")
        if os.path.exists(epath):
            return np.load(epath)
        log("querying Edenhofer 2024")
        L, diag = dust.depth_map_edenhofer(wcs, (h, w), d_min=rng[0], d_max=rng[1],
                                           data_dir=a.dust_dir, log=log)
        np.save(epath, L)
        np.savez(os.path.join(wd, f"eden_diag_{key}.npz"), **diag)
        return L
    dpath = os.path.join(wd, "dust_L.npy")
    if os.path.exists(dpath):
        return np.load(dpath)
    log("querying Bayestar19")
    L, diag = dust.depth_map(wcs, (h, w), data_dir=a.dust_dir, log=log)
    np.save(dpath, L)
    np.savez(os.path.join(wd, "dust_diag.npz"), **{k: v for k, v in diag.items() if k != "flags"})
    return L


# ---------------------------------------------------------------- main

def run(a):
    wd = work_dir(a.cache_dir, a.name)
    if not a.no_encode and not a.check_stars:
        wiggle.find_ffmpeg(a.ffmpeg)                       # fail early, not after the render
    log("loading images")
    starless, stars, lin, inputs = load_layers(a, wd)
    h, w = starless.shape[:2]

    known_wcs, hint, wcs_path = resolve_wcs(a, wd, (h, w), inputs)
    gaia = get_gaia(a, wd, known_wcs, hint, (h, w))

    log("detecting stars")
    labels, det = st.detect(stars)
    log(f"  {len(det['x'])} blobs")
    if known_wcs is not None:
        wcs = known_wcs
        # a FITS solution can be counted from the other end of the rows than the
        # pixels (software differs): keep whichever orientation the stars agree with
        from .imageio import flip_wcs_rows
        m0 = st.wcs_match_fraction(wcs, det, gaia, (h, w))
        if m0 < 0.5:
            alt = flip_wcs_rows(wcs, h)
            m1 = st.wcs_match_fraction(alt, det, gaia, (h, w))
            if m1 > max(2 * m0, 0.3):
                log(f"plate solution matched only {m0:.0%} of bright stars; flipped top to bottom it "
                    f"matches {m1:.0%}: using the flipped solution")
                wcs = alt
                wcs.to_header(relax=True).totextfile(wcs_path, overwrite=True)
        log(f"plate solution check: {max(m0, st.wcs_match_fraction(wcs, det, gaia, (h, w))):.0%} "
            f"of the brightest stars sit on a Gaia star")
    else:
        log("plate solving")
        ra, dec, scale = hint
        wcs, _, info = st.solve(det, gaia, ra, dec, scale, (h, w), log=log,
                                angles=np.arange(*a.solve_rot) if a.solve_rot else np.arange(0, 360, 1.0),
                                scales=tuple(float(v) for v in a.scale_search.split(",")))
        log(f"  {info}")
        wcs.to_header(relax=True).totextfile(wcs_path, overwrite=True)

    rng = np.random.default_rng(1)
    P = get_psf(wd, lin, stars.shape[:2], wcs, gaia)
    star_L, matched, det, extra = assign_star_distances(det, labels, wcs, gaia, rng, stars, P=P, log=log)
    frac = matched.mean()
    log(f"stars with a Gaia distance: {frac:.0%}")
    if a.check_stars:
        return None

    dust_L = background_depth(a, wd, wcs, gaia, det, star_L, matched, (h, w))
    cloud_report = None
    if a.cloud:
        from . import clouds
        anchors = [clouds.parse_anchor(s_, gaia) for s_ in a.cloud if s_.strip().lower() != "auto"]
        if any(s_.strip().lower() == "auto" for s_ in a.cloud):
            anchors += clouds.auto_anchors(wcs, (h, w), gaia, log=log)[0]
        cube = clouds.joined_cube(wcs, (h, w), data_dir=a.dust_dir,
                                  cache=os.path.join(wd, "joined_cube.npz"), log=log)
        dust_L, _, cloud_report = clouds.cloud_depth(cube, wcs, (h, w), anchors, dust_L,
                                                     emission=starless.mean(2), log=log)
        np.save(os.path.join(wd, "cloud_L.npy"), dust_L[::4, ::4])        # for inspection

    f = w / a.width
    log(f"downsampling by {f:.2f}")
    sl_small = wiggle.downsample(starless, f)
    L_small = wiggle.downsample(dust_L, f)
    if a.bg_gain != 1.0:
        med = float(np.median(L_small))
        L_small = med + a.bg_gain * (L_small - med)
        log(f"background gain {a.bg_gain}: 5-95% {10**np.percentile(L_small, 5):.0f}-"
            f"{10**np.percentile(L_small, 95):.0f} pc")
    if a.shell:
        if not a.shell_pc:
            raise SystemExit("--shell needs --shell-pc (distance of the shell centre)")
        sra, sdec, srad = map(float, a.shell.split())
        bumps = [tuple(map(float, b.split())) for b in a.shell_bump]
        L_small = shellmod.shell_L(wcs, sl_small.shape[:2], f, sra, sdec, srad, a.shell_pc,
                                   a.shell_side, a.shell_gain, bumps, log=log)
    if a.depth_npy:
        from scipy import ndimage as _ndi
        Lc = np.load(a.depth_npy).astype(np.float32)
        L_small = _ndi.zoom(Lc, (sl_small.shape[0] / Lc.shape[0], sl_small.shape[1] / Lc.shape[1]),
                            order=1)[: sl_small.shape[0], : sl_small.shape[1]]
        log(f"custom depth {a.depth_npy}: {10**L_small.min():.0f}-{10**L_small.max():.0f} pc")
    if a.texture:
        from . import texture
        keep = None
        if a.shell:                    # inside the shell its own shape replaces the broad terms
            from scipy import ndimage as _ndi
            inside = (np.abs(L_small - np.log10(a.shell_pc)) > 1e-4).astype(np.float32)
            keep = 1 - _ndi.gaussian_filter(inside, 6 * sl_small.shape[1] / texture.REF_WIDTH)
        L_small = L_small - texture.forward(sl_small, a.texture, keep=keep, log=log)
        log(f"with texture: 5-95% {10**np.percentile(L_small, 5):.0f}-"
            f"{10**np.percentile(L_small, 95):.0f} pc")
    if a.relief is None:
        a.relief = 0.0 if a.texture else 0.15
    if a.relief:
        L_small = L_small + wiggle.relief(sl_small, a.relief, sigma_hp=20)

    fg, obj_pc = [], None
    if a.object:
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        oc = parse_coord(a.object)
        ox, oy = wcs.all_world2pix(oc.ra.deg, oc.dec.deg, 0)
        obj_pc = a.object_pc
        if not obj_pc:
            gc = SkyCoord(np.asarray(gaia["ra"]) * u.deg, np.asarray(gaia["dec"]) * u.deg)
            j = int(np.argmin(gc.separation(oc)))
            if gc[j].separation(oc).arcsec > 3:
                raise SystemExit("no Gaia star within 3 arcsec of --object; give --object-pc")
            obj_pc = float(best_distance_pc(gaia)[j])
        scale = hint[2]
        alpha = laststars.object_mask(starless.mean(2), float(ox), float(oy), a.object_thresh,
                                      max_r=a.object_radius * 60 / scale if a.object_radius else None)
        a_small = np.clip(wiggle.downsample(alpha, f), 0, 1)
        fg.append((sl_small * a_small[..., None], a_small, np.log10(obj_pc)))
        sl_small = laststars.fill_harmonic(sl_small, a_small)
        log(f"object at pixel ({ox:.0f}, {oy:.0f}), {obj_pc:.0f} pc, mask {alpha.mean():.1%} of frame")

    surface_T = None
    if not a.no_star_dim and (a.surface_dim == "on" or (a.surface_dim == "auto" and not a.shell)):
        surface_T = laststars.dust_transmission(sl_small, a.lane_size)[1]
        surface_T = np.clip(surface_T, 0, 1).astype(np.float32)
        log(f"surface dimming: {np.mean(surface_T < 0.8):.0%} of frame has T<0.8; stars "
            f"beyond the nebula surface dim behind its dust")

    if a.pivot_pc:
        pivot = np.log10(a.pivot_pc)
    elif obj_pc:
        pivot = np.log10(obj_pc)
    elif a.shell:
        pivot = np.log10(a.shell_pc)
    else:
        pivot = float(np.median(L_small))
    bg_L = float(np.median(star_L)) + 0.2      # faint unresolved residue sits far
    Lmin, Lmax = min(star_L.min(), 1.8), max(star_L.max(), 4.5)
    layers = wiggle.star_layers(stars, labels, star_L, a.nbins, Lmin, Lmax, f, bg_L, extra)
    log(f"{len(layers)} star depth layers")

    shift_fn = None
    if a.fixed == "infinity":
        Lref = np.log10(a.ref_pc) if a.ref_pc else (np.log10(obj_pc) if obj_pc else float(np.median(L_small)))
        cap = a.max_shift or 4 * a.amp
        g_ = a.gamma

        def shift_fn(L):
            return np.minimum(a.amp * 10 ** (g_ * (Lref - np.asarray(L))), cap)
        log(f"infinity fixed: {10**Lref:.0f} pc moves {a.amp}px, gamma {g_}, cap {cap}px")
    if a.cue_bright or a.cue_blur:
        cue_ref = Lref if a.fixed == "infinity" else pivot
        layers = wiggle.depth_cue(layers, cue_ref, a.span, a.cue_bright, a.cue_blur)
        log(f"depth cues around {10**cue_ref:.0f} pc: bright {a.cue_bright}, blur {a.cue_blur}px")

    os.makedirs(a.out_dir, exist_ok=True)
    tag = a.tag if not a.tag or a.tag[0] in "_-." else "_" + a.tag
    out = os.path.join(a.out_dir, f"{a.name}_{a.path}{tag}")
    mp4 = wiggle.render(sl_small, L_small, layers, out, amp=a.amp, pivot=pivot, span=a.span,
                        frames=a.frames, path=a.path, path_angle=a.path_angle,
                        path_aspect=a.path_aspect, fps=a.fps, loops=a.loops, max_mb=a.max_mb, fg=fg,
                        shift_fn=shift_fn, star_dim=not a.no_star_dim, surface_T=surface_T,
                        ffmpeg=a.ffmpeg, encode_video=not a.no_encode, rotate=a.rotate,
                        preset=a.preset, keep_frames=a.keep_frames, log=log)
    settings = {k: v for k, v in vars(a).items() if k not in ("func", "config")}
    with open(out + ".json", "w") as fh:
        json.dump(dict(settings, pivot_pc=10 ** pivot,
                       dust_median_pc=float(10 ** np.median(dust_L)),
                       background_median_pc=float(10 ** np.median(L_small)),
                       object_pc=obj_pc, star_gaia_frac=float(frac), clouds=cloud_report), fh, indent=1)
    from .credits import write_credits
    write_credits(out + "_CREDITS.txt", surface="joined" if a.cloud else a.surface,
                  anchors=any(c.strip().lower() == "auto" for c in a.cloud))
    log(f"wrote {mp4 if not a.no_encode else out + '/'}")
    return mp4
