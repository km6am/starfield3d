"""Spherical-shell depth model for a supernova remnant or wind bubble.

The bright rim of a limb-brightened shell is the part seen edge-on, so it is
at the centre's distance. Interior emission is on the near or far cap of the
sphere: z = -/+ sqrt(R^2 - r^2). Without per-filament Doppler velocities we
can't tell which cap a filament is on, so one cap is chosen for the whole
interior (`side`), plus optional bumps for regions known (e.g. from published
blueshifts) to be coming towards us.

Real shells are only a few % of their distance deep, so `gain` exaggerates
the depth in log-distance about the centre distance.
"""
import numpy as np


def _ang_sep_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


def shell_L(wcs, shape, f, ra0, dec0, R_deg, D_pc, side="near", gain=25.0, bumps=(),
            log=print):
    """log10(distance/pc) on a grid downsampled by f from the WCS pixel grid.

    bumps: iterable of (ra, dec, radius_deg, frac); moves emission there
    towards us by frac*R (Gaussian falloff).
    """
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    ra, dec = wcs.all_pix2world((xs + 0.5) * f - 0.5, (ys + 0.5) * f - 0.5, 0)
    rho = _ang_sep_deg(ra0, dec0, ra, dec)
    Rpc = D_pc * np.tan(np.radians(R_deg))
    zf = np.sqrt(np.clip(1 - (rho / R_deg) ** 2, 0, 1))
    z = (-1 if side == "near" else 1) * Rpc * zf
    for bra, bdec, brad, frac in bumps:
        d = _ang_sep_deg(bra, bdec, ra, dec)
        z = z - frac * Rpc * np.exp(-0.5 * (d / brad) ** 2)
    L0 = np.log10(D_pc)
    L = L0 + gain * (np.log10(np.maximum(D_pc + z, 1.0)) - L0)
    log(f"shell: centre {ra0:.3f} {dec0:+.3f}, R {R_deg:.2f} deg = {Rpc:.0f} pc at {D_pc:.0f} pc, "
        f"{side} cap, gain {gain}: depth range {10**L.min():.0f}-{10**L.max():.0f} pc (exaggerated)")
    return L.astype(np.float32)
