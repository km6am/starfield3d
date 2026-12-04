import json
import argparse
import numpy as np
from astropy.table import Table

from starfield3d.cli import _render_parser, _parse_render
from starfield3d.pipeline import import_gaia_table


def _parser():
    sub = argparse.ArgumentParser().add_subparsers()
    return _render_parser(sub)


def test_config_rerun_with_override(tmp_path):
    cfg = tmp_path / "x_wiggle.json"
    cfg.write_text(json.dumps(dict(name="x", starless="a.fits", stars="b.fits", final="c.fits",
                                   amp=7.0, path="wiggle", pivot_pc=400.0, star_gaia_frac=0.9)))
    a = _parse_render(_parser(), ["--config", str(cfg), "--path", "circle"])
    assert a.name == "x" and a.amp == 7.0 and a.path == "circle" and a.pivot_pc == 400.0
    assert not hasattr(a, "star_gaia_frac")              # result fields are not options


def test_defaults_are_the_minimal_set():
    a = _parse_render(_parser(), ["--name", "t"])
    assert a.surface == "laststars" and a.max_mb == 50.0 and a.fixed == "pivot"


def test_gaia_table_import_aliases(tmp_path):
    t = Table(dict(RA_ICRS=[10.0, 10.1], DE_ICRS=[20.0, 20.1], phot_g_mean_mag=[12.0, 13.0],
                   rmedgeo=[400.0, 900.0]))
    src = tmp_path / "g.csv"
    t.write(src, format="ascii.csv")
    out = import_gaia_table(str(src), str(tmp_path / "gaia.fits"), log=lambda *a: None)
    assert {"ra", "dec", "gmag", "r_med_geo", "r_med_photogeo", "parallax", "source_id"} <= set(out.colnames)
    assert np.allclose(out["r_med_geo"], [400, 900]) and np.isnan(out["r_med_photogeo"]).all()
