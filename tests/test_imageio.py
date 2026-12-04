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
    assert np.allclose(im[..., 1], cube[1])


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
