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
