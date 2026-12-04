import os
import pytest


def test_dust_dir_never_writes_dustmapsrc(tmp_path, monkeypatch):
    pytest.importorskip("dustmaps")
    real_rc = os.path.expanduser("~/.dustmapsrc")
    existed, mtime = os.path.exists(real_rc), (os.path.getmtime(real_rc) if os.path.exists(real_rc) else None)
    monkeypatch.setenv("HOME", str(tmp_path))
    from starfield3d import dust
    d = dust.use_data_dir(str(tmp_path / "maps"))
    from dustmaps.config import config
    assert config["data_dir"] == d
    assert not (tmp_path / ".dustmapsrc").exists()
    with pytest.raises(SystemExit, match="fetch-dust bayestar"):
        dust.require_map("bayestar", str(tmp_path / "maps"))
    assert os.path.exists(real_rc) == existed                 # neither created ...
    if existed:
        assert os.path.getmtime(real_rc) == mtime             # ... nor modified


def test_default_dust_dir_follows_xdg(tmp_path, monkeypatch):
    from starfield3d.paths import dust_dir
    monkeypatch.delenv("STARFIELD3D_DUST_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert dust_dir() == str(tmp_path / "starfield3d" / "dustmaps")
    monkeypatch.setenv("STARFIELD3D_DUST_DIR", str(tmp_path / "x"))
    assert dust_dir() == str(tmp_path / "x")
    assert dust_dir(str(tmp_path / "y")) == str(tmp_path / "y")
