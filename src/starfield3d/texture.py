"""Texture depth: the starless image's own structure as depth offsets.

A dust map gives a nebula one distance and smooth large-scale changes; it
can't see the shape of the nebula itself. This module reads that shape from
the image and turns it into small forward offsets (dex, positive = nearer),
added to whatever background surface is in use:

* dust lanes come forward: they absorb the emission behind them, so they lie
  in front of it. Optical depth is measured below a grey-closing envelope
  (dark features narrower than ~4% of the frame width).
* emission fronts and filaments (mid scales) come forward a little: they are
  the ionised skins of clouds facing the stars, and us.
* large-scale glow comes forward broadly (e.g. the bowl of an HII region).

Offsets fade out over empty sky and are centred on the typical nebula pixel,
so the background surface stays the distance anchor. All sizes scale with the
image width (tuned at ~1550 px, a quarter of a 6200 px frame).
"""
import numpy as np
from scipy import ndimage as ndi

REF_WIDTH = 1556.0
WEIGHTS = dict(lane=0.08, front=0.04, glow=0.03)      # dex at texture scale 1


def _rnorm(x, lo, hi):
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / (b - a + 1e-9), 0, 1)


def components(img):
    """(lane, front, glow, nebula) maps in [0, 1] from a stretched starless image."""
    lum = img.mean(2) if img.ndim == 3 else img
    lum = lum.astype(np.float32)
    k = lum.shape[1] / REF_WIDTH
    size = 2 * int(round(30 * k)) + 1
    env = ndi.gaussian_filter(ndi.grey_closing(lum, size=(size, size)), 8 * k)
    env = np.maximum(env, lum)
    tau = -np.log(np.clip(lum / np.maximum(env, 1e-6), 1e-3, 1))
    tau = ndi.gaussian_filter(np.maximum(tau - np.percentile(tau, 50), 0), 1.5 * k)
    lane = _rnorm(tau, 50, 99.5)
    band = ndi.gaussian_filter(lum, 3 * k) - ndi.gaussian_filter(lum, 25 * k)
    front = _rnorm(np.maximum(band, 0), 50, 99.5)
    glow = _rnorm(np.log(ndi.gaussian_filter(lum, 40 * k) + 1e-3), 5, 99.5)
    neb = _rnorm(ndi.gaussian_filter(lum, 15 * k), 20, 80)
    return lane, front, glow, neb


def forward(img, scale=1.0, keep=None, log=print):
    """Forward offset (dex, positive = nearer) from the starless image's texture.

    keep: optional [0, 1] map; where it is 0 only the dust-lane term applies
    (e.g. inside a --shell bowl, whose shape replaces the broad terms)."""
    lane, front, glow, neb = components(img)
    keep = np.ones_like(lane) if keep is None else keep
    w = {k: v * scale for k, v in WEIGHTS.items()}
    fwd = w["lane"] * lane + keep * (w["front"] * front + w["glow"] * glow)
    fwd = ndi.gaussian_filter(fwd, img.shape[1] / REF_WIDTH) * neb
    sel = neb > 0.5
    fwd -= np.median(fwd[sel]) if sel.any() else np.median(fwd)
    log(f"texture x{scale:g}: lanes {w['lane']:.3f}, fronts {w['front']:.3f}, glow {w['glow']:.3f} dex; "
        f"offsets {fwd.min():+.3f} to {fwd.max():+.3f} dex")
    return fwd.astype(np.float32)
