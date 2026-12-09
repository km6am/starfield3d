import numpy as np
import pytest

from starfield3d.wiggle import PATHS, camera_path, render


@pytest.mark.parametrize("path", PATHS)
def test_every_path_loops_seamlessly(path):
    """cam(0) == cam(1), and the step across the seam is one frame step."""
    t = np.linspace(0, 1, 121, endpoint=False)
    x, y = camera_path(path, t)
    assert np.allclose([x[0], y[0]], camera_path(path, 1.0), atol=1e-12)
    # no teleport: max step between consecutive samples is bounded
    step = np.hypot(np.diff(np.append(x, x[0])), np.diff(np.append(y, y[0])))
    assert step.max() < 0.2


@pytest.mark.parametrize("path", PATHS)
def test_paths_are_unit_amplitude(path):
    t = np.linspace(0, 1, 361)
    x, y = camera_path(path, t)
    assert np.hypot(x, y).max() <= 1.0 + 1e-12


def test_wiggle_is_horizontal_and_circle_is_unit():
    t = np.linspace(0, 1, 61)
    x, y = camera_path("wiggle", t)
    assert np.allclose(y, 0)
    assert np.allclose(x, np.sin(2 * np.pi * t))
    x, y = camera_path("circle", t)
    assert np.allclose(np.hypot(x, y), 1)


def test_angle_turns_wiggle_vertical_and_diagonal():
    t = np.linspace(0, 1, 61)
    x, y = camera_path("wiggle", t, angle_deg=90)
    assert np.allclose(x, 0, atol=1e-12)
    assert np.allclose(y, np.sin(2 * np.pi * t))
    x, y = camera_path("wiggle", t, angle_deg=45)
    xv, yv = camera_path("diagonal", t)
    assert np.allclose(x, xv) and np.allclose(y, yv)


def test_ellipse_defaults_to_half_aspect_and_aspect_overrides():
    t = np.linspace(0, 1, 61)
    _, y = camera_path("ellipse", t)
    assert np.allclose(y, 0.5 * np.sin(2 * np.pi * t))
    _, y = camera_path("ellipse", t, aspect=0.25)
    assert np.allclose(y, 0.25 * np.sin(2 * np.pi * t))
    _, y = camera_path("circle", t, aspect=0.25)
    assert np.allclose(y, 0.25 * np.sin(2 * np.pi * t))


def test_unknown_path_is_a_clear_error():
    with pytest.raises(ValueError, match="unknown camera path"):
        camera_path("spiral", 0.0)


def test_render_accepts_new_paths(tmp_path, rng):
    h, w = 60, 80
    starless = rng.uniform(0.1, 0.4, (h, w, 3)).astype(np.float32)
    L = np.full((h, w), 2.7, np.float32)
    layers = [(2.3, np.zeros((h, w, 3), np.float32))]
    for path in PATHS:
        out = str(tmp_path / f"t_{path}")
        render(starless, L, layers, out, amp=4, frames=8, path=path,
               encode_video=False, log=lambda *a: None)
        assert len([f for f in __import__("os").listdir(out) if f.endswith(".png")]) == 8


def test_margin_covers_a_stretched_path(tmp_path, rng):
    """--path-aspect > 1 moves the camera farther than 1: the crop must grow."""
    import os
    from PIL import Image
    h, w = 60, 80
    starless = rng.uniform(0.1, 0.4, (h, w, 3)).astype(np.float32)
    L = np.full((h, w), 2.7, np.float32)
    layers = [(2.3, np.zeros((h, w, 3), np.float32))]
    sizes = []
    for aspect in (1.0, 2.0):
        out = str(tmp_path / f"t_{aspect}")
        render(starless, L, layers, out, amp=4, frames=8, path="circle", path_aspect=aspect,
               encode_video=False, log=lambda *a: None)
        sizes.append(Image.open(os.path.join(out, "f0000.png")).size)
    assert sizes[1][1] < sizes[0][1]


def _ffmpeg_or_skip():
    import shutil
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("needs ffmpeg")


def _decode_gray(mp4):
    import subprocess
    w, h, n = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                              "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0",
                              mp4], capture_output=True, text=True, check=True).stdout.strip().split(",")[:3]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(int(n), int(h), int(w)).astype(float)


@pytest.mark.parametrize("loops", [1, 3])
def test_loops_repeat_the_whole_cycle(tmp_path, rng, loops):
    _ffmpeg_or_skip()
    h, w, n = 64, 96, 8
    starless = rng.uniform(0.1, 0.4, (h, w, 3)).astype(np.float32)
    L = np.full((h, w), 2.7, np.float32)
    lay = np.zeros((h, w, 3), np.float32); lay[30:34, 40:44] = 1.0
    mp4 = render(starless, L, [(2.0, lay)], str(tmp_path / "t"), amp=6, frames=n, loops=loops,
                 log=lambda *a: None)
    f = _decode_gray(mp4)
    assert len(f) == n * loops
    xs = np.array([(np.clip(fi - np.median(fi), 0, None) * np.arange(fi.shape[1])).sum()
                   / np.clip(fi - np.median(fi), 0, None).sum() for fi in f])
    assert np.ptp(xs[:n]) > 1.0                         # the star sways within one cycle
    for k in range(1, loops):
        assert np.allclose(xs[k * n:(k + 1) * n], xs[:n], atol=0.3)


def test_size_cap_does_not_rotate_twice(tmp_path, rng):
    _ffmpeg_or_skip()
    logs = []
    h, w = 128, 256
    starless = rng.uniform(0, 1, (h, w, 3)).astype(np.float32)    # noise: big CRF file
    L = np.full((h, w), 2.7, np.float32)
    mp4 = render(starless, L, [(2.3, np.zeros((h, w, 3), np.float32))], str(tmp_path / "t"),
                 amp=4, frames=16, rotate=90, max_mb=0.002, log=logs.append)
    assert any("two-pass" in m for m in logs)
    f = _decode_gray(mp4)
    assert f.shape[1] > f.shape[2]                    # turned once: portrait
