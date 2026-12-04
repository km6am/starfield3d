"""Turn the three inputs into the two stretched layers the renderer moves.

Inputs, all on one pixel grid:
  * starless_lin: linear starless image (e.g. StarXTerminator on the linear stack)
  * stars_lin:    linear stars-only image (its star image, not unscreened)
  * final:        the finished, stretched image: the look of the video

Outputs:
  * S: stretched starless layer. Outside the stars it is the final image
    itself; under the stars, where the final image can't show the nebula, it
    is the linear starless pushed through a per-channel curve fitted from
    linear starless to final, plus the local difference between that curve
    and the final image carried in from around each star.
  * T: stretched stars layer, T = unscreen(final, S), so that
    screen(S, T) = 1 - (1 - S)(1 - T) reproduces the final image: the first
    frame of the video is the finished picture, with the user's own star
    stretch, colour and star reduction.
"""
import numpy as np
from scipy import ndimage as ndi


def screen(a, b):
    return 1.0 - (1.0 - a) * (1.0 - b)


def unscreen(final, base):
    """The layer that screened onto `base` gives `final` (0 where base >= final)."""
    return np.clip((final - base) / np.maximum(1.0 - base, 1e-4), 0.0, 1.0).astype(np.float32)


def _lum(img):
    return img.mean(2) if img.ndim == 3 else img


def noise_sigma(img2d):
    """Pixel noise from adjacent-pixel differences (robust to structure)."""
    d = np.diff(img2d[::3, :], axis=1).ravel()
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def fit_curve(x, y, nbins=256):
    """Monotone (non-decreasing) curve y ~ g(x) from binned medians over
    quantile bins of x. Returns (knots_x, knots_y)."""
    x = np.asarray(x, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    if x.size > 2_000_000:
        sel = np.random.default_rng(0).choice(x.size, 2_000_000, replace=False)
        x, y = x[sel], y[sel]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, nbins + 1)))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    kx, ky = [], []
    for k in range(len(edges) - 1):
        m = idx == k
        if m.sum() >= 20:
            kx.append(np.median(x[m])); ky.append(np.median(y[m]))
    kx, ky = np.array(kx), np.maximum.accumulate(np.array(ky))
    return kx, ky


def _apply_curve(x, curve):
    kx, ky = curve
    # extend linearly past the brightest knot so cores above the fitted range
    # keep rising instead of clipping flat
    slope = (ky[-1] - ky[-2]) / max(kx[-1] - kx[-2], 1e-12) if len(kx) > 1 else 0.0
    y = np.interp(x, kx, ky)
    hi = x > kx[-1]
    y[hi] = ky[-1] + slope * (x[hi] - kx[-1])
    return np.clip(y, 0.0, 1.0)


def _fill_from_outside(r, hole, sigmas=(2, 6, 18, 54)):
    """Fill r inside `hole` with a normalized-convolution average of r from
    outside, coarser scales filling what finer ones can't reach."""
    out = r.copy()
    known = (~hole).astype(np.float32)
    todo = hole.copy()
    for s in sigmas:
        num = ndi.gaussian_filter(np.where(known > 0, out, 0.0), s)
        den = ndi.gaussian_filter(known, s)
        ok = todo & (den > 1e-3)
        out[ok] = num[ok] / den[ok]
        todo &= ~ok
        known = np.maximum(known, ok.astype(np.float32))
        if not todo.any():
            break
    if todo.any():
        out[todo] = float(np.median(r[~hole])) if (~hole).any() else 0.0
    return out


def _hf_std(img2d, sel):
    """Fine-scale (pixel noise) standard deviation of img2d over `sel`."""
    return float((img2d - ndi.gaussian_filter(img2d, 2.0))[sel].std())


def _smooth(img, s):
    return img if s <= 0 else ndi.gaussian_filter(img, (s, s, 0)).astype(np.float32)


def match_noise(starless_lin, final, clear, log=print, sigmas=(0, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0)):
    """The linear starless image is usually un-denoised, the final image
    denoised. Pushed through the stretch, the linear noise would make the
    patches under the stars grainier than the picture around them. Return the
    starless image smoothed by the smallest Gaussian whose stretched noise is
    no more than the final image's, on star-free pixels."""
    fl = _lum(final)
    target = _hf_std(fl, clear)
    nc = final.shape[2]
    for s in sigmas:
        x = _smooth(starless_lin, s)
        xl = _lum(x) if x.shape[2] > 1 else x[..., 0]
        g = _apply_curve(xl, fit_curve(xl[clear], fl[clear], 64))
        got = _hf_std(g, clear)
        if got <= 1.1 * target or s == sigmas[-1]:
            log(f"layers: starless noise matched to the final image with a {s:g} px blur "
                f"(fine-scale noise {got:.4f} vs {target:.4f})")
            return x
    return starless_lin


def star_mask(stars_lin, final, S_guess, k=3.0, grow=3, halo_px=8, stretched_level=0.02):
    """Where the stars are. Cores come from the linear stars image: smoothed
    star light above about k sigma. The stretch makes halos far wider than
    they look in linear data, so around each core (within halo_px) pixels
    where the final image shows light above the starless estimate are added
    too. Everything is then grown by `grow` px."""
    L = _lum(stars_lin)
    sm = ndi.gaussian_filter(L, 1.5)
    sig = max(noise_sigma(L), 1e-9)
    bg = float(np.median(sm[::4, ::4]))
    core = ndi.binary_opening(sm > bg + k * sig / 1.5, iterations=1) | (sm > bg + 3 * k * sig)
    near = ndi.binary_dilation(core, iterations=halo_px)
    halo = near & (_lum(unscreen(final, S_guess)) > stretched_level)
    return ndi.binary_dilation(core | halo, iterations=grow)


def derive_layers(starless_lin, stars_lin, final, log=print):
    """Returns (S, T, info): stretched starless and stars layers with
    screen(S, T) == final (to float precision)."""
    if final.shape[:2] != starless_lin.shape[:2] or final.shape[:2] != stars_lin.shape[:2]:
        raise SystemExit(
            f"the three images must be on the same pixel grid: final {final.shape[:2]}, "
            f"starless {starless_lin.shape[:2]}, stars {stars_lin.shape[:2]}.\n"
            "Crop at the linear stage, before star removal, and don't crop or rotate after it.")
    final = np.clip(final, 0, 1).astype(np.float32)
    if final.shape[2] == 1:
        final = np.repeat(final, 3, 2)
    if float(np.median(final[::7, ::7])) < 0.02:
        log("warning: --final looks linear (very dark); it should be the finished, stretched image")
    nc = final.shape[2]
    sl = starless_lin if starless_lin.shape[2] in (1, nc) else starless_lin.mean(2, keepdims=True)

    def chan(c):
        return sl[..., c if sl.shape[2] > 1 else 0]

    # first pass: curve fitted on all pixels, only to find where stars are
    rough = np.stack([_apply_curve(chan(c), fit_curve(chan(c), final[..., c], 64))
                      for c in range(nc)], -1).astype(np.float32)
    M = star_mask(stars_lin, final, np.minimum(rough, final))
    clear = ~M
    log(f"layers: stars cover {M.mean():.1%} of the frame")
    sl = match_noise(sl, final, clear, log)

    S = final.copy()
    worst = 0.0
    for c in range(nc):
        curve = fit_curve(chan(c)[clear], final[..., c][clear])
        g = _apply_curve(chan(c), curve).astype(np.float32)
        r = final[..., c] - g
        resid = r[clear]
        mad = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        worst = max(worst, mad)
        S[..., c] = np.where(M, g + _fill_from_outside(r, M), final[..., c])
    S = np.clip(np.minimum(S, final), 0, 1).astype(np.float32)    # star removal only darkens
    T = unscreen(final, S)
    err = float(np.abs(screen(S, T) - final).max())
    log(f"layers: starless curve fit scatter {worst:.3f} (stretched units); "
        f"screen(starless, stars) matches the final image to {err:.1e}")
    if worst > 0.08:
        log("warning: the linear starless image fits the final image poorly; was it made from "
            "the same stack, crop and orientation?")
    return S, T, dict(mask=M, fit_scatter=worst, recon_err=err)
