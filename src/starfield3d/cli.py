"""Command line: starfield3d render | fetch-dust."""
import argparse
import json
import sys

from . import __version__

EPILOG = """examples:
  starfield3d render --name iris --starless starless_linear.xisf --stars stars_linear.xisf \\
      --final iris_final.xisf
  starfield3d render --config starfield3d-out/iris_wiggle.json --path circle
  starfield3d fetch-dust bayestar
"""


def _render_parser(sub):
    p = sub.add_parser("render", help="make a parallax video",
                       formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG)
    p.add_argument("--config", help="settings JSON written by an earlier render; flags given "
                   "on the command line override it")
    p.add_argument("--name", help="target name: names the cache folder and the output files")

    g = p.add_argument_group("inputs")
    g.add_argument("--starless", help="LINEAR starless image (e.g. StarXTerminator on the linear stack)")
    g.add_argument("--stars", help="LINEAR stars-only image (StarXTerminator's star image, unscreen off)")
    g.add_argument("--final", help="the finished, stretched image: the look of the video "
                   "(same crop and orientation as the linear images)")

    g = p.add_argument_group("plate solution")
    g.add_argument("--wcs-from", help="plate-solved FITS/XISF on the same pixel grid (e.g. the WBPP "
                   "master), or an astrometry.net/ASTAP .wcs file")
    g.add_argument("--ref", help="FITS/XISF whose header has RA, DEC, FOCALLEN, XPIXSZ (solve hint)")
    g.add_argument("--ra", type=float, help="solve hint: image centre RA, deg")
    g.add_argument("--dec", type=float, help="solve hint: image centre Dec, deg")
    g.add_argument("--scale", type=float, help="solve hint: arcsec/pixel")
    g.add_argument("--scale-search", default="1.0",
                   help="multipliers of the scale hint to try, e.g. 0.95,1,1.05 for a resampled mosaic")
    g.add_argument("--solve-rot", type=float, nargs=3, metavar=("START", "STOP", "STEP"),
                   help="restrict the rotation search, degrees")

    g = p.add_argument_group("stars")
    g.add_argument("--gmax", type=float, default=18.5, help="faintest Gaia G magnitude queried")
    g.add_argument("--star-pc", action="append", default=[],
                   help="'RA DEC PC': force a star's distance (repeatable)")
    g.add_argument("--check-stars", action="store_true",
                   help="report how bright stars were matched to distances, then stop")
    g.add_argument("--gaia-table", help="use this Gaia table (CSV/FITS/VOTable) instead of querying; "
                   "columns ra, dec, gmag (or phot_g_mean_mag), optional parallax, "
                   "parallax_over_error, r_med_geo, r_med_photogeo")
    g.add_argument("--tap-url", help="Gaia TAP sync endpoint serving gaiadr3.gaia_source and "
                   "external.gaiaedr3_distance (default: ESA Gaia archive, or $STARFIELD3D_GAIA_TAP)")

    g = p.add_argument_group("background depth")
    g.add_argument("--surface", choices=["laststars", "bayestar", "edenhofer", "joined", "flat"],
                   default="laststars",
                   help="laststars: farthest Gaia stars seen (no download); bayestar/edenhofer: "
                        "half-dust distance from a 3D dust map (starfield3d fetch-dust); flat: --flat-pc")
    g.add_argument("--flat-pc", type=float, help="--surface flat: distance of all nebulosity, pc")
    g.add_argument("--eden-range", nargs=2, type=float, metavar=("MIN_PC", "MAX_PC"),
                   help="edenhofer: only count dust between these distances (skip foreground clouds)")
    g.add_argument("--dust-dir", help="dust-map data folder (default $STARFIELD3D_DUST_DIR or "
                   "~/.cache/starfield3d/dustmaps)")
    g.add_argument("--depth-npy", help="custom nebula depth: .npy of log10(distance/pc), image aspect")
    g.add_argument("--texture", type=float, default=0.0,
                   help="texture depth from the starless image itself: dust lanes, emission fronts "
                   "and broad glow come forward (1 = lanes 0.08, fronts 0.04, glow 0.03 dex; 0 = off)")
    g.add_argument("--relief", type=float, default=None,
                   help="bright structure comes forward, dex (default 0.15, or 0 with --texture)")
    g.add_argument("--bg-gain", type=float, default=1.0,
                   help="exaggerate background depth variation about its median")

    g = p.add_argument_group("motion and look")
    g.add_argument("--path", choices=["wiggle", "vertical", "diagonal", "circle", "ellipse",
                                      "figure8"], default="wiggle",
                   help="camera path, one full cycle per render (all loop seamlessly): "
                        "wiggle = horizontal sine, vertical = vertical sine, "
                        "diagonal = 45° sine, circle = constant-speed circle, "
                        "ellipse = squashed circle, figure8 = Gerono lemniscate")
    g.add_argument("--path-angle", type=float, default=0.0,
                   help="rotate the camera path, degrees (positive = clockwise on screen; "
                        "e.g. --path wiggle --path-angle 90 is a vertical wiggle, "
                        "45 is a diagonal one)")
    g.add_argument("--path-aspect", type=float, default=None,
                   help="squash the camera path vertically, y *= value, before --path-angle "
                        "(ellipse defaults to 0.5; 1 = no squash)")
    g.add_argument("--amp", type=float, default=10.0, help="max parallax shift, output px")
    g.add_argument("--span", type=float, default=0.8, help="dex of distance that maps to --amp")
    g.add_argument("--pivot-pc", type=float, help="distance that stays still (default: background median)")
    g.add_argument("--fixed", choices=["pivot", "infinity"], default="pivot",
                   help="what stays still: the pivot distance, or infinity (real-parallax-like)")
    g.add_argument("--gamma", type=float, default=0.5, help="infinity mode: 1 = true 1/d parallax")
    g.add_argument("--ref-pc", type=float, help="infinity mode: distance that moves --amp px")
    g.add_argument("--max-shift", type=float, help="infinity mode: cap on any shift, px (default 4x amp)")
    g.add_argument("--cue-bright", type=float, default=0.0,
                   help="stars behind the nebula dimmer, x exp(-value) at --span behind (0.4 ~ -33%%)")
    g.add_argument("--cue-blur", type=float, default=0.0,
                   help="stars behind the nebula blurred by up to this many px")
    g.add_argument("--surface-dim", choices=["auto", "on", "off"], default="auto",
                   help="dim stars that slide behind dark lanes (auto: on unless --shell)")
    g.add_argument("--no-star-dim", action="store_true", help="never dim stars")
    g.add_argument("--lane-size", type=int, default=75, help="widest dark lane found, output px")
    g.add_argument("--nbins", type=int, default=32, help="star depth layers")

    g = p.add_argument_group("output")
    g.add_argument("--width", type=int, default=1920, help="output width before edge crop")
    g.add_argument("--frames", type=int, default=60)
    g.add_argument("--fps", type=int, default=30)
    g.add_argument("--loops", type=int, default=1, help="cycles in the file (1 loops seamlessly)")
    g.add_argument("--max-mb", type=float, default=50.0, help="cap on the MP4 size (Discord: 20)")
    g.add_argument("--tag", default="", help="suffix for the output name, e.g. v2 gives NAME_PATH_v2.mp4")
    g.add_argument("--out-dir", default="starfield3d-out")
    g.add_argument("--cache-dir", default="starfield3d-cache")
    g.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable")
    g.add_argument("--preset", default="slow",
                   choices=["ultrafast", "superfast", "veryfast", "faster", "fast", "medium",
                            "slow", "slower", "veryslow"],
                   help="x264 speed preset: faster presets encode quicker at a slightly bigger file "
                        "at the same quality (medium is a good trade)")
    g.add_argument("--keep-frames", action="store_true",
                   help="also write the PNG frames to the output folder (the video is piped to "
                        "ffmpeg either way)")
    g.add_argument("--no-encode", action="store_true", help="keep PNG frames only")
    g.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                   help="rotate the video clockwise by this many degrees (frames stay as rendered)")

    g = p.add_argument_group("experimental")
    g.add_argument("--object", help="'RA DEC' of the star powering a compact nebula: the nebula "
                   "becomes its own layer at that star's Gaia distance")
    g.add_argument("--object-pc", type=float, help="override the object's distance, pc")
    g.add_argument("--object-radius", type=float, help="cap on the object mask's extent, arcmin")
    g.add_argument("--object-thresh", type=float, default=0.05, help=argparse.SUPPRESS)
    g.add_argument("--cloud", action="append", default=[],
                   help="'RA DEC [PC [RADIUS_DEG]]' of the star or cluster lighting a nebula "
                        "(repeatable): the nebula around it is placed at that distance (the star's "
                        "Gaia distance unless PC is given), checked against the joined dust maps. "
                        "'auto' adds every catalogued nebula in the field (HII regions and their "
                        "exciting stars from Shen et al. 2025; reflection nebulae from van den "
                        "Bergh 1966 and Magakian 2003)")
    g.add_argument("--shell", help="'RA DEC RADIUS_DEG' of a supernova remnant or bubble: the "
                   "starless becomes a dome with its rim at --shell-pc")
    g.add_argument("--shell-pc", type=float, help="distance of the shell centre, pc")
    g.add_argument("--shell-gain", type=float, default=25.0, help="depth exaggeration of the shell")
    g.add_argument("--shell-side", choices=["near", "far"], default="near",
                   help="which cap the interior emission is put on")
    g.add_argument("--shell-bump", action="append", default=[],
                   help="'RA DEC RADIUS_DEG FRAC': pull a region towards us by FRAC*R (repeatable)")
    return p


def _parse_render(p, argv):
    pre, _ = p.parse_known_args(argv)
    if pre.config:
        with open(pre.config) as fh:
            saved = json.load(fh)
        dests = {a.dest for a in p._actions}
        p.set_defaults(**{k: v for k, v in saved.items() if k in dests and k != "config"})
    a = p.parse_args(argv)
    if not a.name:
        p.error("--name is required")
    return a


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="starfield3d", description=__doc__)
    ap.add_argument("--version", action="version", version=f"starfield3d {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = _render_parser(sub)
    fp = sub.add_parser("fetch-dust", help="download a 3D dust map (one-time, large)")
    fp.add_argument("map", choices=["bayestar", "edenhofer"])
    fp.add_argument("--dust-dir")
    gp = sub.add_parser("fetch-gaia", help="pre-fetch the Gaia stars for a field into the cache")
    gp.add_argument("--name", required=True)
    gp.add_argument("--ra", type=float, required=True, help="field centre RA, deg")
    gp.add_argument("--dec", type=float, required=True, help="field centre Dec, deg")
    gp.add_argument("--radius", type=float, required=True, help="cone radius, deg (half the diagonal)")
    gp.add_argument("--gmax", type=float, default=18.5)
    gp.add_argument("--cache-dir", default="starfield3d-cache")
    gp.add_argument("--tap-url")
    if argv and argv[0] == "render":
        from .pipeline import run
        return run(_parse_render(rp, argv[1:])) and 0
    a = ap.parse_args(argv)
    if a.cmd == "fetch-dust":
        from . import dust
        print(dust.fetch(a.map, a.dust_dir))
    elif a.cmd == "fetch-gaia":
        import os
        from .gaia import query_gaia
        from .paths import work_dir
        path = os.path.join(work_dir(a.cache_dir, a.name), "gaia.fits")
        t = query_gaia(a.ra, a.dec, a.radius, a.gmax, path, a.tap_url)
        print(f"{len(t)} stars -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
