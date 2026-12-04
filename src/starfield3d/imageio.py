"""Image loading (FITS, XISF, TIFF, PNG/JPG) and WCS headers from files."""
import re
import numpy as np
from astropy.io import fits

from .xisf import read_xisf, read_header, fits_keywords, xisf_properties

IMAGE_EXT = ("fits", "fit", "fts", "xisf", "tif", "tiff", "png", "jpg", "jpeg")


def load_image(path):
    """Float32 (H, W, C) image scaled to [0, 1] (integer types) or as stored (float)."""
    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "npy":
        return np.atleast_3d(np.load(path).astype(np.float32))
    if ext == "xisf":
        return read_xisf(path)[0]
    if ext in ("jpg", "jpeg", "png", "tif", "tiff"):
        im = None
        if ext.startswith("tif"):
            try:
                import tifffile
                im = tifffile.imread(path)
            except ImportError:
                im = None
        if im is None:
            from PIL import Image
            im = np.asarray(Image.open(path).convert("RGB"))
        mx = 65535.0 if im.dtype == np.uint16 else 255.0 if im.dtype == np.uint8 else 1.0
        return np.atleast_3d(im.astype(np.float32) / mx)
    if ext in ("fits", "fit", "fts"):
        d, hdr = fits.getdata(path, header=True)
        d = d.astype(np.float32)
        if fits_bottom_up(hdr):                           # FITS standard: first row at the bottom
            d = d[..., ::-1, :]
        bitpix = int(hdr.get("BITPIX", -32))
        if bitpix > 0:                                    # integer FITS (e.g. Siril 16-bit): to [0, 1]
            lo = 0.0 if d.min() >= 0 else float(-(2 ** (bitpix - 1)))
            d = (d - lo) / float(2 ** bitpix - 1)
        elif d.max() > 1.5:                               # float FITS stored as 0..65535
            d = d / (65535.0 if d.max() <= 65535 else float(d.max()))
        if d.ndim == 3 and d.shape[0] in (1, 3):          # FITS colour cubes are (C, H, W)
            d = np.moveaxis(d, 0, -1)
        return np.atleast_3d(d)
    raise SystemExit(f"{path}: unsupported image type .{ext} (use {', '.join(IMAGE_EXT)})")


def fits_bottom_up(hdr):
    """True if a FITS image's first row is its bottom row: the FITS standard,
    written by Siril and most software. PixInsight writes ROWORDER='TOP-DOWN'."""
    return str(hdr.get("ROWORDER", "BOTTOM-UP")).strip().upper() != "TOP-DOWN"


def flip_wcs_rows(w, ny):
    """The same plate solution for the image flipped top to bottom (ny rows)."""
    w = w.deepcopy()
    if w.sip is None:
        w.wcs.crpix[1] = ny + 1 - w.wcs.crpix[1]
        if w.wcs.has_cd():
            w.wcs.cd[:, 1] *= -1
        else:
            w.wcs.pc[:, 1] *= -1
        w.wcs.set()
        return w
    from astropy.coordinates import SkyCoord
    from astropy.wcs.utils import fit_wcs_from_points
    nx = int(round(2 * w.wcs.crpix[0]))
    gy, gx = np.mgrid[0:ny:ny / 24, 0:nx:nx / 24]
    ra, dec = w.all_pix2world(gx.ravel(), ny - 1 - gy.ravel(), 0)
    return fit_wcs_from_points((gx.ravel(), gy.ravel()), SkyCoord(ra, dec, unit="deg"),
                               projection="TAN", sip_degree=3)


def header_keywords(path):
    """FITS keywords of a FITS or XISF file as a dict (values as stored)."""
    if path.lower().endswith(".xisf"):
        return fits_keywords(read_header(path))
    return dict(fits.getheader(path))


_WCS_KEYS = ("CTYPE1", "CTYPE2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2",
             "CD2_1", "CD2_2", "RADESYS", "EQUINOX")


def wcs_header_from(path):
    """A TAN WCS (astropy Header) from a FITS/XISF image or an astrometry.net
    .wcs file, in this tool's top-down pixel convention, or None."""
    if not path.lower().endswith(".xisf"):
        h = fits.getheader(path)
        if "CRVAL1" not in h:
            return None
        from astropy.wcs import WCS
        w = WCS(h, naxis=2)
        if h.get("NAXIS", 0) >= 2 and fits_bottom_up(h):     # rows are flipped on loading
            w = flip_wcs_rows(w, int(h["NAXIS2"]))
        return w.to_header(relax=True)
    kw = fits_keywords(read_header(path))
    if "CRVAL1" not in kw:
        return None
    hdr = fits.Header()
    for k in _WCS_KEYS:
        if k in kw:
            v = str(kw[k]).strip().strip("'").strip()
            try:
                v = float(v)
            except ValueError:
                pass
            hdr[k] = v
    # PixInsight keeps FITS-convention WCS keywords (rows counted bottom-up)
    # but stores XISF pixels top-down: flip the y axis.
    hh_src = int(re.search(r'geometry="\d+:(\d+)', read_header(path)).group(1))
    hdr["CRPIX2"] = hh_src + 1 - hdr["CRPIX2"]
    for k in ("CD1_2", "CD2_2"):
        if k in hdr:
            hdr[k] = -hdr[k]
    return hdr


def image_size(path):
    """(width, height) of a FITS/XISF image or an astrometry.net .wcs file
    (IMAGEW/IMAGEH), or None when it can't be told."""
    try:
        if path.lower().endswith(".xisf"):
            m = re.search(r'geometry="(\d+):(\d+)', read_header(path))
            return (int(m.group(1)), int(m.group(2))) if m else None
        h = fits.getheader(path)
        for kw, kh in (("NAXIS1", "NAXIS2"), ("IMAGEW", "IMAGEH")):
            if h.get(kw) and h.get(kh):
                return int(h[kw]), int(h[kh])
    except Exception:
        pass
    return None


def solve_hint_from(path):
    """(ra_deg, dec_deg, arcsec_per_px) from a file's metadata, any part None
    when missing: FITS keywords RA/DEC (or OBJCTRA/OBJCTDEC), FOCALLEN and
    XPIXSZ, or PixInsight's Observation:Center XISF properties."""
    ra = dec = scale = None
    try:
        kw = header_keywords(path)
    except Exception:
        return None, None, None
    def num(k):
        try:
            return float(str(kw[k]).strip().strip("'"))
        except (KeyError, ValueError):
            return None
    ra, dec = num("RA"), num("DEC")
    if (ra is None or dec is None) and "OBJCTRA" in kw and "OBJCTDEC" in kw:
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        try:
            c = SkyCoord(str(kw["OBJCTRA"]).strip("' "), str(kw["OBJCTDEC"]).strip("' "),
                         unit=(u.hourangle, u.deg))
            ra, dec = c.ra.deg, c.dec.deg
        except Exception:
            pass
    if path.lower().endswith(".xisf") and (ra is None or dec is None):
        pr = xisf_properties(read_header(path))
        try:
            ra = float(pr["Observation:Center:RA"]); dec = float(pr["Observation:Center:Dec"])
        except (KeyError, ValueError):
            pass
    fl, px = num("FOCALLEN"), num("XPIXSZ")
    if fl and px:
        scale = 206.265 * px / fl
    return ra, dec, scale
