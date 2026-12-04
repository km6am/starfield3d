"""Minimal XISF (PixInsight) image reader: first image block, attachment storage.

Supports Float32/Float64/UInt8/UInt16/UInt32, planar or normal pixel storage,
and zlib / lz4 / lz4hc / zstd compression with optional byte shuffling.
Returns float32 array shaped (H, W, C) plus the FITS keywords as a dict.
"""
import re
import struct
import zlib
import numpy as np

_DT = {"Float32": np.float32, "Float64": np.float64, "UInt8": np.uint8,
       "UInt16": np.uint16, "UInt32": np.uint32}


def read_header(path):
    with open(path, "rb") as f:
        sig = f.read(16)
        if sig[:8] != b"XISF0100":
            raise ValueError(f"{path}: not an XISF file")
        n = struct.unpack("<I", sig[8:12])[0]
        return f.read(n).decode("utf8", "replace")


def fits_keywords(xml):
    kw = {}
    for name, val in re.findall(r'<FITSKeyword name="([^"]*)" value="([^"]*)"', xml):
        kw[name] = val.strip().strip("'").strip()
    return kw


def _decompress(raw, spec, itemsize):
    codec, *rest = spec.split(":")
    shuffled = codec.endswith("+sh")
    codec = codec.replace("+sh", "")
    usize = int(rest[0])
    if codec == "zlib":
        out = zlib.decompress(raw)
    elif codec in ("lz4", "lz4hc"):
        import lz4.block
        out = lz4.block.decompress(raw, uncompressed_size=usize)
    elif codec == "zstd":
        import zstandard
        out = zstandard.ZstdDecompressor().decompress(raw, max_output_size=usize)
    else:
        raise ValueError(f"unsupported compression {codec}")
    if shuffled:
        n = len(out) // itemsize
        a = np.frombuffer(out[: n * itemsize], np.uint8).reshape(itemsize, n)
        out = a.T.tobytes() + out[n * itemsize:]
    return out


def read_xisf(path):
    xml = read_header(path)
    img = re.search(r"<Image\s[^>]*>", xml).group(0)
    attr = dict(re.findall(r'(\w+)="([^"]*)"', img))
    w, h, c = (int(v) for v in attr["geometry"].split(":"))
    dt = np.dtype(_DT[attr["sampleFormat"]])
    loc = attr["location"].split(":")
    if loc[0] != "attachment":
        raise ValueError(f"unsupported location {attr['location']}")
    off, size = int(loc[1]), int(loc[2])
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(size)
    if "compression" in attr:
        raw = _decompress(raw, attr["compression"], dt.itemsize)
    a = np.frombuffer(raw, dt)
    if attr.get("pixelStorage", "Planar") == "Planar":
        a = a.reshape(c, h, w).transpose(1, 2, 0)
    else:
        a = a.reshape(h, w, c)
    a = a.astype(np.float32)
    if dt.kind == "u":
        a /= np.iinfo(dt).max
    else:
        lo, hi = (float(v) for v in attr.get("bounds", "0:1").split(":"))
        if (lo, hi) != (0.0, 1.0):
            a = (a - lo) / (hi - lo)
    return a, fits_keywords(xml)


def xisf_properties(xml):
    """Scalar XISF properties (e.g. Observation:Center:RA) as a dict of strings."""
    return dict(re.findall(r'<Property\s+id="([^"]+)"[^>]*?\svalue="([^"]*)"', xml))
