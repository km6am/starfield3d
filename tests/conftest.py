import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def gauss_stars(shape, xy, flux, sigma=1.2):
    """Linear star image: Gaussian PSFs at (x, y) with total `flux`."""
    h, w = shape
    img = np.zeros(shape, np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for (x, y), f in zip(xy, flux):
        x0, x1, y0, y1 = int(max(x - 8, 0)), int(min(x + 9, w)), int(max(y - 8, 0)), int(min(y + 9, h))
        g = np.exp(-((xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2) / (2 * sigma ** 2))
        img[y0:y1, x0:x1] += f * g / (2 * np.pi * sigma ** 2)
    return img
