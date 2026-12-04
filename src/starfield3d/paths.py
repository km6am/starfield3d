"""Where starfield3d keeps its caches, outputs and dust-map data.

Nothing is written outside these folders; in particular ~/.dustmapsrc is
never created or changed.
"""
import os


def _xdg_cache():
    return os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")


def dust_dir(cli_value=None):
    """--dust-dir, else $STARFIELD3D_DUST_DIR, else $XDG_CACHE_HOME/starfield3d/dustmaps."""
    return os.path.abspath(cli_value or os.environ.get("STARFIELD3D_DUST_DIR")
                           or os.path.join(_xdg_cache(), "starfield3d", "dustmaps"))


def work_dir(cache_dir, name):
    """Per-target cache folder (Gaia table, WCS, PSF template, depth maps)."""
    d = os.path.join(os.path.abspath(cache_dir), name)
    os.makedirs(d, exist_ok=True)
    return d
