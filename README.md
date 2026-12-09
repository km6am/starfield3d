# starfield3d

Turn your own astrophoto into a 3D parallax video, with every star at its **measured
distance** and the nebula **draped on real 3D data**.

- **Stars:** each star in your image is matched to ESA's **Gaia DR3** catalogue and
  placed at its Bailer-Jones et al. (2021) distance. Bright stars with poor Gaia
  parallaxes fall back to Hipparcos.
- **Nebula:** the starless image is placed on a depth surface. It comes from either
  - the farthest Gaia stars still seen in each patch of sky (no download), or
  - a 3D dust map: **Bayestar19** or **Edenhofer et al. 2024**.
- **Video:** a virtual camera moves on a path you choose with `--path`: side to
  side (`wiggle`), vertically, diagonally, in a small `circle` or `ellipse`, or
  a `figure8`. `--path-angle` rotates the path and `--path-aspect` squashes it,
  so e.g. `--path wiggle --path-angle 90` is a vertical wiggle. Near things
  move one way and far things the other. The output is an MP4 that loops
  seamlessly.

What is in front of what comes from the data. **How much** depth you see is artistic:
the movement is compressed on a log scale so that stars from 100 pc to 5 kpc all show.

## Install

You need Python 3.10 or later and [ffmpeg](https://ffmpeg.org). Then, preferably in a
virtual environment:

```bash
pip install "starfield3d[all] @ https://github.com/KM6AM/starfield3d/archive/refs/heads/main.zip"
```

[docs/INSTALL.md](docs/INSTALL.md) has step-by-step instructions for Windows, macOS and
Linux, conda, WSL2, what gets downloaded and how big it is, and troubleshooting. On
native Windows everything works except the 3D dust maps, which need WSL2.

## What you need

Three images in FITS or XISF (TIFF also works), all on **the same pixel grid** (same
crop, size and orientation):

| flag | image | what it is used for |
|---|---|---|
| `--starless` | **linear** starless image | the nebula behind the stars |
| `--stars` | **linear** stars-only image, not unscreened | finding and measuring stars, the PSF and diffraction spikes |
| `--final` | your **finished**, stretched image | the look of the video; its first frame *is* this image |

And a **plate solution** for that grid: an embedded WCS (FITS keywords, e.g. from
WBPP or StarAlignment) in one of the three images, or in a solved image on the same
grid (or an astrometry.net / ASTAP `.wcs` file) passed with `--wcs-from`.

Using Siril? [docs/SIRIL.md](docs/SIRIL.md) shows how to make these three files and the
plate solution there.

The tool works out the stretched starless and stars layers itself, so your own
stretch, colour and star reduction are kept.

## Quick start

```bash
starfield3d render --name iris \
  --starless iris_starless_linear.xisf \
  --stars    iris_stars_linear.xisf \
  --final    iris_final.xisf \
  --wcs-from masterLight_iris.xisf
```

Here is what it does:

1. **Plate solution.** It reads the WCS from `--wcs-from` or the input headers. If
   there is none, or `--wcs-from` is on a different grid, it solves the image against
   Gaia itself, given a hint (`--ra --dec --scale`, or those in a header).
2. **Gaia.** It downloads the Gaia stars in the field once and caches them in
   `starfield3d-cache/iris/`.
3. **Render.** It writes three files to `starfield3d-out/`:
   - `iris_wiggle.mp4`;
   - `iris_wiggle.json`, the settings, so `--config` can re-run them;
   - `iris_wiggle_CREDITS.txt`, the credit lines to paste when you post the video.

Some useful variations:

```bash
starfield3d render --config starfield3d-out/iris_wiggle.json --path circle   # same settings, circling camera
starfield3d render --config starfield3d-out/iris_wiggle.json --path figure8  # figure-8 camera, crosses the centre
starfield3d render ... --path wiggle --path-angle 45 --frames 120            # diagonal wiggle, slower/smoother loop
starfield3d render ... --max-mb 20                                         # fit Discord's upload limit
starfield3d render ... --keep-frames --preset medium                       # keep the PNG frames, encode faster
starfield3d render ... --fixed infinity --cue-bright 0.4 --cue-blur 1.5    # far stars still, depth cues
starfield3d render ... --check-stars                                       # just report the bright-star matching
starfield3d render ... --rotate 180                                        # turn the video upside down
```

## Background depth

| `--surface` | depth of the nebula | download |
|---|---|---|
| `laststars` (default) | the farthest Gaia stars still seen in each patch: dust hides what lies behind it | none |
| `bayestar` | where half the dust along each line of sight has been passed, from Bayestar19 (Green et al. 2019) | 0.7 GB |
| `edenhofer` | the same from Edenhofer et al. 2024, which is much sharper within 1.25 kpc. `--eden-range MIN MAX` counts only the nebula's own cloud | 3.25 GB |
| `flat` | everything at `--flat-pc` | none |

`--depth-npy` replaces the surface with your own `log10(distance/pc)` map.

**Texture depth.** A dust map places the nebula's cloud, not the shape of the nebula.
`--texture 1` reads that shape from the starless image and adds it to the surface:

- dust lanes come forward (0.08 dex), because they absorb the light behind them;
- emission fronts and filaments come forward a little (0.04 dex);
- the broad glow comes forward gently (0.03 dex).

The offsets fade out over empty sky and are centred on the typical nebula pixel, so the
surface stays the distance anchor. Other values scale all three, e.g. `--texture 0.5`.
`--relief` defaults to 0 when `--texture` is on. With `--shell`, only the dust lanes keep
their texture inside the shell. Texture depth works best on a dust-map surface that
skips foreground clouds, for example:

```bash
starfield3d render ... --surface edenhofer --eden-range 300 550 --texture 1
```

The dust maps are fetched once:

```bash
starfield3d fetch-dust bayestar      # or: edenhofer (Zenodo is slow; be patient)
```

They are stored in `--dust-dir`, else `$STARFIELD3D_DUST_DIR`, else
`~/.cache/starfield3d/dustmaps`. starfield3d never creates or edits `~/.dustmapsrc`.

## Data sources and network use

| data | how it is obtained |
|---|---|
| Gaia DR3 + Bailer-Jones distances | Queries to the [ESA Gaia archive](https://gea.esac.esa.int/archive/) (small cones, then distances by source_id; a few minutes for a wide field), cached per field. `--tap-url` or `$STARFIELD3D_GAIA_TAP` points elsewhere. |
| Hipparcos (bright stars only) | A few queries to the [GAVO data center](https://dc.g-vo.org), cached. Skipped with a warning if unreachable. |
| Dust maps | A one-time download with `fetch-dust`. |

Your image never leaves your machine; only sky coordinates are sent. You can also work
offline in two ways:
- Pre-fetch a field with `starfield3d fetch-gaia --name iris --ra 315.4 --dec 68.2 --radius 1.5`.
- Bring your own table with `--gaia-table FILE`, for example from the
  [ESA archive](https://gea.esac.esa.int/archive/) or VizieR. It needs `ra`, `dec`, `gmag` and
  ideally `parallax`, `parallax_over_error`, `r_med_geo` and `r_med_photogeo`.

  Anonymous queries at the ESA archive stop after about a minute, so for a wide field
  either log in and run it as an asynchronous job, or use a smaller radius.

  ```sql
  SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag AS gmag, g.parallax, g.parallax_over_error,
         d.r_med_geo, d.r_med_photogeo
  FROM gaiadr3.gaia_source AS g
  LEFT JOIN external.gaiaedr3_distance AS d USING (source_id)
  WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', 315.4, 68.2, 1.5))
    AND g.phot_g_mean_mag < 18.5
  ```

The settings JSON written next to each video records your input file paths. Remove
them before sharing that file.

## Experimental

- **`--cloud auto`** places each catalogued nebula in the field at the distance of the
  stars that light it, measured by Gaia: for example, the Flaming Star at 380 pc and
  the Tadpoles at 2.7 kpc in one frame. Each nebula's area follows its glowing gas
  outward from its centre. Stars dim only behind the dark lanes of nebulae that are
  really in front of them.
  - The nebulae come from a bundled list: 457 HII regions with their exciting stars,
    260 reflection nebulae with their illuminating stars, and a few famous extras. See
    [its README](src/starfield3d/data/README.md).
  - `--cloud "RA DEC [PC [RADIUS_DEG]]"` adds one by hand.
  - It works best with **`--surface joined`**, which uses Edenhofer up to 1.25 kpc
    and Bayestar beyond it. Each anchor is also checked against these maps, and the
    log says whether they see a cloud at that distance.
- **`--object "RA DEC"`** names the star that lights a compact nebula, such as WR 136 in the
  Crescent. The bright nebula around it becomes its own layer at **that star's Gaia
  distance**, instead of lying on the background surface. The hole it leaves is filled
  smoothly. `--object-pc` and `--object-radius` adjust it.
- **`--shell "RA DEC RADIUS_DEG" --shell-pc D`** treats a supernova remnant or bubble as a
  sphere:
  - the bright rim is seen edge-on, at the centre distance;
  - emission inside the rim lies on the near cap (`--shell-side far` for the far one);
  - real shells are only a few percent of their distance deep, so `--shell-gain`
    exaggerates them;
  - `--shell-bump` pulls a region forward by hand, for example a part known from published
    spectra to be approaching. No velocity data is read.

## Limitations

- Gaia lacks reliable parallaxes for some very bright stars. They fall back to
  Hipparcos and then to the median of their neighbours; `--star-pc "RA DEC PC"` fixes
  one by hand.
- Dust maps place a nebula's parent cloud, but not structure *within* a nebula.
  `--texture` adds a plausible shape read from the image; it is a guess, not a
  measurement. Supernova remnants have no parent cloud, so use `--shell`.
- Stars without a Gaia match, often faint ones and those in dense clusters, take a
  random distance from the field's faint stars.

## Credits and data licences

Please keep these credits when you share videos (`*_CREDITS.txt` has them ready to
paste).

- **Gaia**
  - This work has made use of data from the European Space Agency (ESA) mission
    [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis
    Consortium (DPAC). Gaia Collaboration, Prusti et al. 2016, A&A 595, A1; Vallenari et al.
    2023, A&A 674, A1.
  - Licence: [CC BY-NC 3.0 IGO](https://www.cosmos.esa.int/web/gaia-users/license).
    **Non-commercial sharing is fine with credit; commercial use needs prior permission
    from ESA.**
- **Distances:** Bailer-Jones, C. A. L., et al. 2021, AJ 161, 147.
- **Hipparcos:** ESA 1997, ESA SP-1200. Credit: ESA (CC BY-NC 3.0 IGO).
- **Services:** the ESA Gaia archive and the GAVO data center. This work is based
  in part on services provided by the GAVO data center.
- **Bayestar19:** Green, G. M., et al. 2019, ApJ 887, 93
  ([doi:10.7910/DVN/2EJ9TX](https://doi.org/10.7910/DVN/2EJ9TX), CC0).
- **Edenhofer 2024:** Edenhofer, G., et al. 2024, A&A 685, A82
  ([Zenodo 8187943](https://zenodo.org/records/8187943), CC BY 4.0).
- **dustmaps:** Green, G. M. 2018, JOSS 3(26), 695.
- **Software:** built on Astropy, NumPy, SciPy, scikit-image, Pillow and FFmpeg.

Star removal is up to you: StarXTerminator, StarNet and others each have their own
licences. starfield3d does not include any of them.

## Licence

The code is under the MIT licence; see [LICENSE](LICENSE). The data it downloads keeps
its own licences, listed above.
