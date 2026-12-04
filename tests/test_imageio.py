import numpy as np
from astropy.io import fits

from starfield3d.imageio import load_image, wcs_header_from


def _write_xisf(path, img, keywords=()):
    """Minimal monolithic XISF writer (planar float32), enough for the reader."""
    h, w, c = img.shape
    data = np.ascontiguousarray(img.transpose(2, 0, 1), np.float32).tobytes()
    kw = "".join(f'<FITSKeyword name="{k}" value="{v}" comment=""/>' for k, v in keywords)
    for pad in range(2):
        hdr_len = len(xml.encode()) if pad else 0
        off = 16 + hdr_len + 64 if pad else 0
        xml = (f'<?xml version="1.0" encoding="UTF-8"?><xisf version="1.0">'
               f'<Image geometry="{w}:{h}:{c}" sampleFormat="Float32" bounds="0:1" '
               f'colorSpace="RGB" location="attachment:{off:012d}:{len(data)}">{kw}</Image></xisf>')
    xb = xml.encode()
    off = 16 + len(xb)
    xb = xml.replace(f"attachment:{int(xml.split('attachment:')[1][:12]):012d}",
                     f"attachment:{off:012d}").encode()
    with open(path, "wb") as fh:
        fh.write(b"XISF0100" + len(xb).to_bytes(4, "little") + b"\0" * 4 + xb + data)


def test_xisf_roundtrip(tmp_path, rng):
    img = rng.uniform(0, 1, (20, 30, 3)).astype(np.float32)
    p = tmp_path / "a.xisf"
    _write_xisf(p, img)
    assert np.allclose(load_image(str(p)), img)


def test_xisf_wcs_is_flipped_to_top_down(tmp_path, rng):
    img = np.zeros((100, 50, 1), np.float32)
    kws = [("CTYPE1", "'RA---TAN'"), ("CTYPE2", "'DEC--TAN'"), ("CRVAL1", "10.0"), ("CRVAL2", "20.0"),
           ("CRPIX1", "25.5"), ("CRPIX2", "30.5"), ("CD1_1", "-0.001"), ("CD1_2", "0.0"),
           ("CD2_1", "0.0"), ("CD2_2", "0.001")]
    p = tmp_path / "w.xisf"
    _write_xisf(p, img, kws)
    hdr = wcs_header_from(str(p))
    assert hdr["CRPIX2"] == 100 + 1 - 30.5            # rows counted from the top
    assert hdr["CD2_2"] == -0.001


def test_fits_colour_cube_is_channels_last(tmp_path, rng):
    cube = rng.uniform(0, 1, (3, 12, 16)).astype(np.float32)
    p = tmp_path / "c.fits"
    fits.writeto(p, cube)
    im = load_image(str(p))
    assert im.shape == (12, 16, 3)
    assert np.allclose(im[..., 1], cube[1][::-1])         # FITS standard: bottom row first


def test_fits_row_order_and_its_wcs_agree(tmp_path):
    """A bottom-up FITS (Siril, astropy) is flipped to top-down on loading, and
    its plate solution with it; a PixInsight TOP-DOWN FITS is left as stored."""
    from astropy.wcs import WCS
    ny, nx = 60, 80
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [80.0, 34.0]
    w.wcs.crpix = [40.5, 30.5]
    w.wcs.cd = [[-1e-3, 2e-4], [1e-4, 1e-3]]
    img = np.zeros((ny, nx), np.float32)
    img[10, 20] = 1.0                                        # a "star" at file row 10, column 20
    ra, dec = w.all_pix2world(20, 10, 0)
    for order, star_row in (("BOTTOM-UP", ny - 1 - 10), ("TOP-DOWN", 10), (None, ny - 1 - 10)):
        hdr = w.to_header()
        if order:
            hdr["ROWORDER"] = order
        p = tmp_path / f"{order}.fits"
        fits.PrimaryHDU(img, header=hdr).writeto(p, overwrite=True)
        im = load_image(str(p))[..., 0]
        assert np.unravel_index(np.argmax(im), im.shape) == (star_row, 20)
        x, y = WCS(wcs_header_from(str(p))).all_world2pix(ra, dec, 0)
        assert abs(x - 20) < 1e-6 and abs(y - star_row) < 1e-6


def test_wcs_check_spots_a_flipped_solution(rng):
    from astropy.table import Table
    from astropy.wcs import WCS
    from starfield3d.imageio import flip_wcs_rows
    from starfield3d.stars import wcs_match_fraction
    h, wd = 400, 600
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [80.0, 34.0]
    w.wcs.crpix = [300.5, 200.5]
    w.wcs.cd = [[-5e-4, 0], [0, 5e-4]]
    x, y = rng.uniform(0, wd, 300), rng.uniform(0, h, 300)
    ra, dec = w.all_pix2world(x, y, 0)
    gaia = Table(dict(ra=ra, dec=dec, gmag=np.full(300, 11.0)))
    det = dict(x=x, y=y, flux=rng.uniform(1, 2, 300))
    assert wcs_match_fraction(w, det, gaia, (h, wd)) > 0.95
    assert wcs_match_fraction(flip_wcs_rows(w, h), det, gaia, (h, wd)) < 0.2


def test_fits_without_wcs_returns_none(tmp_path):
    p = tmp_path / "n.fits"
    fits.writeto(p, np.zeros((5, 5), np.float32))
    assert wcs_header_from(str(p)) is None


def test_wcs_from_on_another_grid_is_only_a_hint(tmp_path):
    import types
    from astropy.io import fits
    from starfield3d.imageio import image_size
    from starfield3d.pipeline import resolve_wcs
    hdr = fits.Header()
    for k, v in dict(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRPIX1=400.5, CRPIX2=300.5,
                     CRVAL1=83.8, CRVAL2=-5.4, CD1_1=-2 / 3600, CD1_2=0.0, CD2_1=0.0,
                     CD2_2=2 / 3600).items():
        hdr[k] = v
    master = tmp_path / "master.fits"
    fits.PrimaryHDU(np.zeros((600, 800), np.float32), header=hdr).writeto(master)
    assert image_size(str(master)) == (800, 600)
    a = types.SimpleNamespace(wcs_from=str(master), ra=None, dec=None, scale=None, ref=None)
    wd = tmp_path / "wd"; wd.mkdir()
    # same grid: used directly
    known, hint, _ = resolve_wcs(a, str(wd), (600, 800), [])
    assert known is not None
    # cropped inputs: no WCS, but centre and scale come through as the solve hint
    wd2 = tmp_path / "wd2"; wd2.mkdir()
    known, (ra, dec, scale), _ = resolve_wcs(a, str(wd2), (500, 700), [])
    assert known is None
    assert abs(ra - 83.8) < 0.01 and abs(dec + 5.4) < 0.01 and abs(scale - 2.0) < 1e-6


def test_integer_and_0_65535_fits_are_scaled_to_unit_range(tmp_path):
    from astropy.io import fits
    from starfield3d.imageio import load_image
    v = np.array([[0, 32768, 65535]], np.uint16)
    fits.PrimaryHDU(v).writeto(tmp_path / "u16.fits")           # BITPIX 16 + BZERO 32768
    fits.PrimaryHDU(v.astype(np.float32)).writeto(tmp_path / "f65k.fits")
    fits.PrimaryHDU(np.array([[0, 128, 255]], np.uint8)).writeto(tmp_path / "u8.fits")
    for name in ("u16.fits", "f65k.fits", "u8.fits"):
        a = load_image(str(tmp_path / name))[..., 0]
        assert np.allclose(a, [[0, 0.5, 1.0]], atol=0.002), (name, a)
