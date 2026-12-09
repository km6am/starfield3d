"""2.5D parallax ("wiggle") renderer.

Every element gets a depth L = log10(distance / pc):
  * starless nebulosity: per-pixel L from the dust surface (+ optional relief)
  * each star: its Gaia distance (unmatched stars draw from the field's
    distance distribution)
A virtual camera slides sideways; screen shift is linear in (L_pivot - L), a
log-compressed stand-in for true 1/d parallax so 100 pc and 5 kpc both read.
"""
import os
import subprocess
import numpy as np
from scipy import ndimage as ndi
from PIL import Image


def downsample(img, f):
    """Area-average downsample of (H, W[, C]) by integer-ish factor f."""
    h, w = img.shape[:2]
    oh, ow = int(h / f), int(w / f)
    if img.ndim == 2:
        return np.asarray(Image.fromarray(img.astype(np.float32)).resize((ow, oh), Image.BOX))
    return np.stack([downsample(img[..., c], f) for c in range(img.shape[2])], axis=-1)


def star_layers(stars, labels, star_L, nbins, Lmin, Lmax, f, bg_L, extra=()):
    """Split stars-only image into depth-bin layers, then downsample each.
    extra: (L, y0, x0, rgb) patches of light added to the bin of their own L
    (stars lifted out of a brighter star's blob)."""
    edges = np.linspace(Lmin, Lmax, nbins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    Lpix = np.concatenate([[bg_L], star_L])[labels]     # label 0 -> background
    b = np.clip(np.digitize(Lpix, edges) - 1, 0, nbins - 1)
    eb = [int(np.clip(np.digitize(L, edges) - 1, 0, nbins - 1)) for L, *_ in extra]
    layers = []
    for k in range(nbins):
        m = (b == k)
        mine = [e for e, bk in zip(extra, eb) if bk == k]
        if not m.any() and not mine:
            continue
        img = stars * m[..., None]
        for _, y0, x0, rgb in mine:
            img[y0:y0 + rgb.shape[0], x0:x0 + rgb.shape[1]] += rgb
        layers.append((centers[k], downsample(img, f)))
    return layers


def depth_cue(layers, ref, span, bright=0.0, blur=0.0, grow=0.0):
    """Static depth cues on star layers, relative to the nebula distance `ref`
    (log10 pc), t = clip((ref - L)/span, -1, 1): +1 near, -1 far.
    bright: stars behind the nebula dimmer, x exp(bright * t) for t < 0; stars
            in front keep the brightness they have in the photo
    blur:   far stars get a Gaussian blur of up to `blur` px (soft, like being
            out of focus behind the nebula), peak partly kept so they don't vanish
    grow:   near stars are blurred by up to `grow` px with the peak fully kept,
            so they look bigger"""
    if not (bright or blur or grow):
        return layers
    out = []
    for L, lay in layers:
        t = float(np.clip((ref - L) / span, -1, 1))
        lay = lay * np.exp(bright * min(t, 0.0))         # dim only, never brighten
        sig = blur * -t if t < 0 else grow * t
        if sig > 0.05:
            keep = 0.5 if t < 0 else 1.0                  # peak compensation, star sigma ~1 px
            lay = ndi.gaussian_filter(lay, (sig, sig, 0)) * (1 + keep * sig ** 2)
        out.append((L, lay.astype(np.float32)))
    return out


def relief(starless, strength, sigma_hp=60, sigma_lp=5):
    """Brightness-driven relief: brighter structure comes forward (dex).

    Kept smooth (sigma_lp) and bounded so the warp never folds texture.
    """
    lum = starless.mean(axis=2)
    lum = ndi.gaussian_filter(lum, sigma_lp)
    hp = lum - ndi.gaussian_filter(lum, sigma_hp)
    hp = np.clip(hp / (np.percentile(np.abs(hp), 99) + 1e-6), -1, 1)
    return -strength * hp


PATHS = ("wiggle", "vertical", "diagonal", "circle", "ellipse", "figure8")


def shift_rgb(img, sy, sx, mode="constant"):
    """ndi.shift of a (H, W, C) image, channel by channel.

    ndi.shift on the 3D array interpolates the channel axis as a third spatial
    dimension (8-tap trilinear per pixel); shifting the channels separately is
    ~2x faster and bit-identical, and keeps the GIL released so frames render
    in parallel."""
    return np.stack([ndi.shift(img[..., c], (sy, sx), order=1, mode=mode)
                     for c in range(img.shape[2])], -1)


def camera_path(path, t, angle_deg=0.0, aspect=None):
    """Virtual-camera offset at phase ``t`` (0..1), unit amplitude.

    Every path is periodic: ``camera_path(path, 0) == camera_path(path, 1)``,
    so a render loops seamlessly. ``t`` may be a scalar or an array.

    Base paths (before ``aspect`` / ``angle_deg``):
      wiggle:   (sin 2πt, 0)                  horizontal, the original
      vertical: (0, sin 2πt)                  vertical
      diagonal: (sin 2πt / √2, sin 2πt / √2)  45°, same as wiggle at 45°
      circle:   (cos 2πt, sin 2πt)            constant speed, no reversal
      ellipse:  (cos 2πt, 0.5 sin 2πt)        squashed circle, aspect 0.5
      figure8:  (sin 2πt, sin 2πt cos 2πt)    Gerono lemniscate, crosses centre

    ``aspect`` scales the y component before rotation (ellipse defaults to
    0.5, everything else to 1.0). ``angle_deg`` then rotates the path;
    in image coordinates (y down) a positive angle turns it clockwise.
    """
    if path not in PATHS:
        raise ValueError(f"unknown camera path {path!r} (choose from {', '.join(PATHS)})")
    th = 2 * np.pi * np.asarray(t, dtype=float)
    s, c = np.sin(th), np.cos(th)
    if path == "wiggle":
        x, y = s, np.zeros_like(s)
    elif path == "vertical":
        x, y = np.zeros_like(s), s
    elif path == "diagonal":
        x, y = s / np.sqrt(2), s / np.sqrt(2)
    elif path == "circle":
        x, y = c, s
    elif path == "ellipse":
        x, y = c, s
    else:  # figure8
        x, y = s, s * c
    eff_aspect = 1.0 if aspect is None else float(aspect)
    if path == "ellipse" and aspect is None:
        eff_aspect = 0.5
    y = y * eff_aspect
    if angle_deg:
        a = np.radians(float(angle_deg))
        x, y = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    return x, y


def render(starless, dust_L, layers, out_dir, amp=10.0, pivot=None, span=0.8,
           frames=60, path="wiggle", path_angle=0.0, path_aspect=None,
           fps=30, loops=1, crf=16, workers=None, fg=None,
           shift_fn=None, max_mb=50.0, star_dim=True, max_brighten=3.0,
           surface_T=None, ffmpeg="ffmpeg", encode_video=True, rotate=0,
           preset="slow", keep_frames=False, log=print):
    """Render frames and encode them to out_dir + ".mp4".

    With encode_video the frames are piped straight into ffmpeg (no PNG files);
    keep_frames also writes them to out_dir, and encode_video=False writes only
    the PNGs.

    surface_T: optional transmission map carried by the starless surface. It is
    not applied to the image, whose darkness already shows the dust; with
    star_dim, stars farther than the surface get its transmission where they
    are now divided by the transmission where they were in the photo (already
    baked into their brightness), so they dim sliding behind dark lanes and
    recover coming out (capped at max_brighten).
    fg: optional (premultiplied_rgb, alpha, L) layer, or a list of them,
    composited far-to-near over the warped starless; each moves rigidly at its
    own depth L.
    shift_fn: optional L -> pixels mapping; default is linear in log distance
    around `pivot`."""
    h, w = starless.shape[:2]
    if fg is not None and not isinstance(fg, list):
        fg = [fg]
    fg = sorted(fg or [], key=lambda o: -o[2])             # far first
    pivot = float(np.median(dust_L)) if pivot is None else pivot

    if shift_fn is None:
        def shift_for(L):
            return amp * np.clip((pivot - L) / span, -1.5, 1.5)
    else:
        shift_for = shift_fn

    S = shift_for(dust_L)                                  # per-pixel, starless
    T_d = surface_T if (surface_T is not None and star_dim) else None
    Tmin_floor = 1.0 / max_brighten
    Ld_min = float(np.min(dust_L)) if T_d is not None else np.inf
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    allL = [np.abs(S).max()] + [abs(shift_for(L)) for L, _ in layers]
    allL += [abs(shift_for(o[2])) for o in fg]
    def cam(i):
        t = i / frames
        return camera_path(path, t, angle_deg=path_angle, aspect=path_aspect)

    # the camera can go farther than 1 (e.g. --path-aspect > 1): widen the margin
    reach = max(1.0, float(np.hypot(*cam(np.arange(frames))).max()))
    margin = int(np.ceil(max(allL) * reach)) + 2
    mp4 = out_dir.rstrip("/") + ".mp4"
    # stream one cycle straight to ffmpeg; several cycles repeat the whole cycle,
    # which the PNG route does with -stream_loop
    stream = encode_video and loops == 1
    write_png = keep_frames or not stream
    if write_png:
        os.makedirs(out_dir, exist_ok=True)
    # the frames every one goes to ffmpeg with the same size
    ow0, oh0 = w - 2 * margin, h - 2 * margin
    ow, oh = ow0 - ow0 % 2, oh0 - oh0 % 2
    proc = _start_encoder(ffmpeg, ow, oh, fps, rotate, crf, preset, mp4) if stream else None

    def frame(i):
        cx, cy = cam(i)
        # starless: backward warp with the smooth per-pixel shift field
        coords = [yy - cy * S, xx - cx * S]
        base = np.stack([ndi.map_coordinates(starless[..., c], coords, order=1,
                                             mode="nearest") for c in range(3)], -1)
        if T_d is not None:
            Tw = ndi.map_coordinates(T_d, coords, order=1, mode="nearest")
            Lw = ndi.map_coordinates(dust_L, coords, order=1, mode="nearest")
        for frgb, fa, fL in fg:
            s = shift_for(fL)
            if s:
                frgb = shift_rgb(frgb, cy * s, cx * s)
                fa = ndi.shift(fa, (cy * s, cx * s), order=1, mode="constant")
            base = frgb + base * (1.0 - fa[..., None])
        inv = 1.0 - base
        for L, lay in layers:
            s = shift_for(L)
            moved = lay if not s else shift_rgb(lay, cy * s, cx * s)
            if T_d is not None and L > Ld_min:
                # uniform shift of the transmission map; ndi.shift is bit-identical
                # to map_coordinates here and ~2x faster
                T0 = ndi.shift(T_d, (cy * s, cx * s), order=1, mode="nearest") if s else T_d
                ratio = np.where(L > Lw, Tw / np.maximum(T0, Tmin_floor), 1.0)
                moved = moved * np.clip(ratio, 0, max_brighten)[..., None]
            inv *= 1.0 - np.clip(moved, 0, 1)
        out = 1.0 - inv
        out = out[margin:h - margin, margin:w - margin]
        out = out[:oh, :ow]
        u8 = np.clip(out, 0, 1)
        u8 *= 255.0
        u8 += 0.5
        arr = u8.astype(np.uint8)
        if write_png:
            Image.fromarray(arr).save(os.path.join(out_dir, f"f{i:04d}.png"))
        return arr.tobytes()

    from concurrent.futures import ThreadPoolExecutor
    nworkers = workers or min(os.cpu_count() or 4, 16)
    if proc is not None:
        # frames go to ffmpeg in order; render a few batches ahead so finished
        # frames don't pile up in memory while the encoder works through them
        batch = 2 * nworkers
        try:
            with ThreadPoolExecutor(nworkers) as ex:
                for i0 in range(0, frames, batch):
                    idx = range(i0, min(i0 + batch, frames))
                    for raw in ex.map(frame, idx):
                        try:
                            proc.stdin.write(raw)
                        except OSError as e:
                            proc.kill()
                            raise RuntimeError(f"ffmpeg died while encoding: {e}") from e
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc} encoding {mp4}")
        mb = os.path.getsize(mp4) / 1e6
        if max_mb and mb > max_mb:
            kbps = int(max_mb * 8e3 * 0.87 / (frames / fps))   # room for container
            log(f"encode: {mb:.0f} MB > {max_mb:.0f} MB, two-pass at {kbps} kb/s")
            _twopass(mp4, kbps, preset, ffmpeg, log)
            mb = os.path.getsize(mp4) / 1e6
        log(f"encode: {os.path.basename(mp4)} {mb:.1f} MB")
    else:
        with ThreadPoolExecutor(nworkers) as ex:
            for _ in ex.map(frame, range(frames)):
                pass
    log(f"rendered {frames} frames, margin {margin}px, nebula shift "
        f"{np.percentile(S, 5):.1f}..{np.percentile(S, 95):.1f}px"
        + "".join(f", layer@{10**o[2]:.0f}pc {shift_for(o[2]):.1f}px" for o in fg))
    if encode_video and not stream:
        encode(out_dir, mp4, fps=fps, loops=loops, crf=crf, max_mb=max_mb, ffmpeg=ffmpeg,
               rotate=rotate, preset=preset, log=log)
    return mp4


def _start_encoder(ffmpeg, ow, oh, fps, rotate, crf, preset, mp4):
    """ffmpeg process reading raw rgb24 frames from stdin, writing H.264 mp4."""
    import subprocess
    ff = find_ffmpeg(ffmpeg)
    cmd = [ff, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{oh}",
           "-framerate", str(fps), "-i", "pipe:0", *ROTATE_VF[int(rotate)],
           "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-preset", preset, "-movflags", "+faststart", mp4]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _twopass(mp4, kbps, preset, ffmpeg, log=print):
    """Re-encode `mp4` two-pass at `kbps` kb/s until it fits (in place, via a
    temp file). Cheaper than re-rendering when the CRF file is over the size
    cap; the source is already high quality so the second generation is fine.
    `mp4` is already rotated, so no --rotate filter here."""
    import subprocess
    ff = find_ffmpeg(ffmpeg)
    tail = ["-pix_fmt", "yuv420p", "-preset", preset, "-movflags", "+faststart"]
    plog = mp4 + ".2pass"
    tmp = mp4 + ".2pass.mp4"
    for p, out in ((1, os.devnull), (2, tmp)):
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", mp4, "-c:v", "libx264",
                        "-b:v", f"{kbps}k", "-pass", str(p), "-passlogfile", plog,
                        *tail, *(["-f", "mp4"] if p == 1 else []), out], check=True)
    os.replace(tmp, mp4)
    for f in os.listdir(os.path.dirname(mp4) or "."):
        if f.startswith(os.path.basename(plog)):
            os.remove(os.path.join(os.path.dirname(mp4) or ".", f))


def find_ffmpeg(ffmpeg="ffmpeg"):
    """Full path of the ffmpeg executable, or a clear error."""
    import shutil
    exe = shutil.which(ffmpeg)
    if not exe:
        raise SystemExit(f"ffmpeg not found ({ffmpeg!r}). Install it (https://ffmpeg.org, "
                         "`brew install ffmpeg`, `apt install ffmpeg`) or pass --ffmpeg PATH; "
                         "--no-encode keeps just the PNG frames.")
    return exe


ROTATE_VF = {0: [], 90: ["-vf", "transpose=1"], 180: ["-vf", "hflip,vflip"], 270: ["-vf", "transpose=2"]}


def encode(frames_dir, mp4, fps=30, loops=1, crf=16, max_mb=50.0, ffmpeg="ffmpeg", rotate=0,
           preset="slow", log=print):
    """Encode f%04d.png frames to H.264. One wiggle cycle by default: the
    frames are periodic, so players set to loop repeat it seamlessly. If the
    CRF encode is over max_mb, re-encode two-pass at the bitrate that fits.
    rotate: 0/90/180/270 degrees clockwise, applied to the video only."""
    ff = find_ffmpeg(ffmpeg)
    src = ["-framerate", str(fps), "-stream_loop", str(loops - 1),
           "-i", os.path.join(frames_dir, "f%04d.png"), *ROTATE_VF[int(rotate)]]
    tail = ["-pix_fmt", "yuv420p", "-preset", preset, "-movflags", "+faststart"]
    subprocess.run([ff, "-y", "-loglevel", "error", *src, "-c:v", "libx264",
                    "-crf", str(crf), *tail, mp4], check=True)
    mb = os.path.getsize(mp4) / 1e6
    if max_mb and mb > max_mb:
        n = len([f for f in os.listdir(frames_dir) if f.endswith(".png")])
        dur = n * loops / fps
        kbps = int(max_mb * 8e3 * 0.87 / dur)            # leave room for container
        log(f"encode: {mb:.0f} MB > {max_mb:.0f} MB, two-pass at {kbps} kb/s")
        _twopass(mp4, kbps, preset, ffmpeg, log)
        mb = os.path.getsize(mp4) / 1e6
    log(f"encode: {os.path.basename(mp4)} {mb:.1f} MB")
    return mp4
