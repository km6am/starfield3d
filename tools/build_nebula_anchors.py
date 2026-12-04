"""Build src/starfield3d/data/nebula_anchors.csv: nebulae and the stars that
light them, with the catalogue names astrophotographers use.

Sources (VizieR, read through the CfA mirror; SIMBAD through its CfA mirror):
  HII regions and their exciting stars   Shen et al. 2025, A&A 696, A67 (J/A+A/696/A67),
                                          regions from Anderson et al. 2014 (WISE catalogue)
  reflection nebulae and their stars     van den Bergh 1966, AJ 71, 990 (VII/21)
                                          Magakian 2003, A&A 399, 141 (J/A+A/399/141)
  names                                   Sharpless 1959 (VII/20), Lynds 1965 LBN (VII/9),
                                          Rodgers et al. 1960 RCW (VII/216), NGC/IC positions
                                          from NGC 2000.0 (VII/118; only the identifiers are kept)
  a few famous nebulae not in those       CURATED below, each star checked in SIMBAD

Only identifiers, positions (rounded), spectral types, sizes and published
region distances are written; no Gaia catalogue data is copied (the run-time
code looks each star up in the user's own Gaia query).

    python tools/build_nebula_anchors.py [raw_dir]
"""
import os
import sys
import csv
import io
import urllib.parse
import urllib.request
import numpy as np

VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
SIMBAD = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"
UA = {"User-Agent": "starfield3d-build (python-urllib)"}
OUT = os.path.join(os.path.dirname(__file__), "..", "src", "starfield3d", "data", "nebula_anchors.csv")

TABLES = {
    "shen_regions": "J/A+A/696/A67/table2", "shen_stars": "J/A+A/696/A67/tablea1",
    "sharpless": "VII/20/catalog", "vdb": "VII/21/catalog", "lbn": "VII/9/catalog",
    "rcw": "VII/216/rcw", "ngc2000": "VII/118/ngc2000", "magakian": "J/A+A/399/141/table1",
}

# Messier numbers of nebulae (by NGC number) and widely used common names
MESSIER = {"NGC 1976": "M 42", "NGC 1982": "M 43", "NGC 6523": "M 8", "NGC 6611": "M 16",
           "NGC 6618": "M 17", "NGC 6514": "M 20", "NGC 2068": "M 78"}
COMMON = {
    "M 42": "Orion Nebula", "M 43": "De Mairan's Nebula", "M 8": "Lagoon Nebula",
    "M 16": "Eagle Nebula", "M 17": "Omega Nebula", "M 20": "Trifid Nebula",
    "IC 405": "Flaming Star Nebula", "IC 410": "Tadpoles Nebula", "IC 417": "Spider Nebula",
    "NGC 1931": "Fly Nebula", "IC 1805": "Heart Nebula", "IC 1848": "Soul Nebula",
    "IC 1795": "Fishhead Nebula", "NGC 2237": "Rosette Nebula", "NGC 2244": "Rosette Nebula",
    "NGC 7000": "North America Nebula", "IC 5070": "Pelican Nebula", "IC 1396": "Elephant's Trunk region",
    "NGC 7635": "Bubble Nebula", "NGC 281": "Pacman Nebula", "NGC 1499": "California Nebula",
    "IC 2177": "Seagull Nebula", "NGC 2264": "Cone Nebula / Christmas Tree", "NGC 7380": "Wizard Nebula",
    "IC 2944": "Running Chicken Nebula", "NGC 3372": "Carina Nebula", "NGC 6357": "War and Peace Nebula",
    "NGC 6334": "Cat's Paw Nebula", "NGC 2024": "Flame Nebula", "IC 5146": "Cocoon Nebula",
    "Sh2-101": "Tulip Nebula", "Sh2-155": "Cave Nebula", "Sh2-106": "Snow Angel Nebula",
    "Sh2-157": "Lobster Claw Nebula", "NGC 3576": "Statue of Liberty Nebula",
    "NGC 2467": "Skull and Crossbones Nebula", "NGC 6188": "Fighting Dragons of Ara",
    "NGC 7023": "Iris Nebula", "NGC 1333": "Embryo Nebula", "NGC 1435": "Merope Nebula",
    "IC 4592": "Blue Horsehead Nebula", "IC 4604": "Rho Ophiuchi Nebula", "IC 2118": "Witch Head Nebula",
    "NGC 6888": "Crescent Nebula", "NGC 2359": "Thor's Helmet", "Sh2-308": "Dolphin Nebula",
    "IC 63": "Ghost of Cassiopeia", "NGC 2261": "Hubble's Variable Nebula", "NGC 2023": "",
}
# nebulae whose lighting star is well established but which none of the
# catalogues above pair with it: (name, kind, ra, dec, radius_deg, star identifier)
CURATED = [
    ("NGC 6888", "wr", 303.06, 38.35, 0.15, "WR 136"),
    ("NGC 2359", "wr", 109.27, -13.20, 0.12, "HD  56925"),
    ("Sh2-308", "wr", 103.90, -23.93, 0.33, "HD  50896"),
    ("IC 63", "hii", 14.75, 60.92, 0.17, "* gam Cas"),
    ("IC 59", "reflection", 14.08, 61.13, 0.17, "* gam Cas"),
    # large HII regions outside Shen et al. 2025
    ("NGC 7000", "hii", 314.70, 44.33, 1.0, "2MASS J20555125+4352246"),   # the "Bajamar star" (Comeron & Pasquali 2005)
    ("IC 5070", "hii", 312.75, 44.37, 0.6, "2MASS J20555125+4352246"),
    ("IC 1396", "hii", 324.75, 57.49, 1.4, "HD 206267"),
    ("IC 1848", "hii", 42.80, 60.43, 0.8, "HD  17505"),
    ("Sh2-155", "hii", 344.18, 62.62, 0.4, "HD 217086"),
    ("IC 4592", "reflection", 243.0, -19.46, 0.8, "* nu. Sco"),
    ("NGC 2261", "reflection", 99.80, 8.74, 0.03, "V* R Mon"),
]
BIB = dict(shen="2025A&A...696A..67S", vdb="1966AJ.....71..990V", magakian="2003A&A...399..141M",
           simbad="SIMBAD")


def fetch(raw, key):
    path = os.path.join(raw, key + ".tsv")
    if not os.path.exists(path):
        q = urllib.parse.urlencode({"-source": TABLES[key], "-out.max": "unlimited", "-out.all": "",
                                    "-out.add": "_RAJ2000,_DEJ2000", "-oc.form": "d"})
        with urllib.request.urlopen(urllib.request.Request(f"{VIZIER}?{q}", headers=UA), timeout=300) as r:
            open(path, "wb").write(r.read())
    lines = [l for l in open(path, encoding="utf-8", errors="replace") if not l.startswith("#") and l.strip()]
    hdr = lines[0].rstrip("\n").split("\t")
    return [dict(zip(hdr, (v.strip() for v in l.rstrip("\n").split("\t")))) for l in lines[3:]]


def num(v, default=np.nan):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def simbad(ids):
    """identifier -> (main_id, ra, dec, sp_type) from SIMBAD."""
    out = {}
    ids = sorted(set(ids))
    for i in range(0, len(ids), 200):
        chunk = ids[i:i + 200]
        lst = ",".join("'" + s.replace("'", "''") + "'" for s in chunk)
        q = ("SELECT i.id, b.main_id, b.ra, b.dec, b.sp_type FROM ident AS i JOIN basic AS b "
             f"ON i.oidref = b.oid WHERE i.id IN ({lst})")
        data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode()
        with urllib.request.urlopen(urllib.request.Request(SIMBAD, data=data, headers=UA), timeout=300) as r:
            for row in csv.DictReader(io.StringIO(r.read().decode())):
                if row["ra"]:
                    out[row["id"]] = (row["main_id"], float(row["ra"]), float(row["dec"]), row["sp_type"])
    return out


def sep_deg(ra1, de1, ra2, de2):
    r1, d1, r2, d2 = map(np.radians, (ra1, de1, ra2, de2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def name_catalogues(raw):
    """[(name, ra, dec, radius_deg)] for Sharpless, NGC/IC nebulae, LBN, RCW, vdB."""
    cats = []
    for r in fetch(raw, "sharpless"):
        cats.append((f"Sh2-{int(r['Sh2'])}", num(r["_RAJ2000"]), num(r["_DEJ2000"]), num(r["Diam"], 10) / 120))
    for r in fetch(raw, "ngc2000"):
        if r["Type"] not in ("Nb", "C+N"):
            continue
        n = r["Name"].replace(" ", "")
        name = f"IC {n[1:]}" if n.startswith("I") else f"NGC {n}"
        cats.append((name, num(r["_RAJ2000"]), num(r["_DEJ2000"]), num(r["size"]) / 120))
    for r in fetch(raw, "lbn"):
        cats.append((f"LBN {int(r['Seq'])}", num(r["_RAJ2000"]), num(r["_DEJ2000"]),
                     max(num(r["Diam1"], 5), num(r["Diam2"], 5)) / 120))
    for r in fetch(raw, "rcw"):
        cats.append((f"RCW {int(r['RCW'])}", num(r["_RAJ2000"]), num(r["_DEJ2000"]),
                     max(num(r["MajAxis"], 5), 1) / 120))
    for r in fetch(raw, "vdb"):
        cats.append((f"vdB {int(r['VdB'])}", num(r["_RAJ2000"]), num(r["_DEJ2000"]),
                     num(r["BRadMax"], 3) / 60))
    return cats


ORDER = ("M ", "NGC ", "IC ", "Sh2-", "vdB ", "RCW ", "LBN ")


def aliases(ra, dec, rad, cats, own=()):
    """Names of catalogue objects that coincide with this nebula."""
    hits = []
    for name, cra, cdec, crad in cats:
        if not np.isfinite(cra):
            continue
        s = sep_deg(ra, dec, cra, cdec)
        if not np.isfinite(crad):              # size not catalogued: must lie well inside
            if s <= 0.5 * rad + 2 / 60:
                hits.append((s, name))
            continue
        big, small = max(rad, crad), min(rad, crad)
        if s <= 0.7 * big + 1 / 60 and small >= 0.04 * big:
            hits.append((s, name))
    names = list(own) + [n for _, n in sorted(hits) if n not in own]
    names += [MESSIER[n] for n in names if n in MESSIER]
    rank = lambda n: next((i for i, p in enumerate(ORDER) if n.startswith(p)), len(ORDER))
    return sorted(dict.fromkeys(names), key=rank)


def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else "build-raw"
    os.makedirs(raw, exist_ok=True)
    cats = name_catalogues(raw)
    rows = []

    # --- HII regions with exciting stars (Shen et al. 2025)
    stars = {}
    for s in fetch(raw, "shen_stars"):
        stars.setdefault(s["WISE"], []).append(s)
    for r in fetch(raw, "shen_regions"):
        st = stars.get(r["WISE"], [])
        if not st:
            continue
        ra, dec, rad = num(r["_RAJ2000"]), num(r["_DEJ2000"]), num(r["R"], 60) / 3600
        names = aliases(ra, dec, rad, cats) + [f"WISE {r['WISE']}"]
        rows.append(dict(
            name=names[0], kind="hii", ra=ra, dec=dec, radius_deg=rad,
            star_names="; ".join(s["Stars"] if s["Stars"] not in ("-", "") else f"J{float(s['_RAJ2000']):.4f}{float(s['_DEJ2000']):+.4f}" for s in st),
            star_sptypes="; ".join(s["SpType"] for s in st),
            star_ra="; ".join(f"{num(s['_RAJ2000']):.4f}" for s in st),
            star_dec="; ".join(f"{num(s['_DEJ2000']):.4f}" for s in st),
            dist_pc=f"{num(r['Dist']) * 1000:.0f}" if np.isfinite(num(r["Dist"])) else "",
            quality=f"Shen group {r['Group']}", ref=BIB["shen"], aliases=names))

    # --- reflection nebulae (van den Bergh 1966; positions are the stars')
    for r in fetch(raw, "vdb"):
        ra, dec = num(r["_RAJ2000"]), num(r["_DEJ2000"])
        rad = max(num(r["BRadMax"], 3), num(r["RRadMax"], 0)) / 60
        star = f"HD {r['HD']}" if r["HD"] else (r["DM"] or f"vdB {r['VdB']} star")
        names = aliases(ra, dec, rad, cats, own=[f"vdB {int(r['VdB'])}"])
        rows.append(dict(name=names[0], kind="reflection", ra=ra, dec=dec, radius_deg=rad,
                         star_names=" ".join(star.split()), star_sptypes=r["SpType"],
                         star_ra=f"{ra:.4f}", star_dec=f"{dec:.4f}", dist_pc="", quality="vdB",
                         ref=BIB["vdb"], aliases=names))

    # --- Magakian 2003 reflection nebulae with an HD star, not already in vdB
    mag = [m for m in fetch(raw, "magakian") if m["HD"].isdigit() and not m["VdB"]]
    hd = lambda n: f"HD {int(n):>6}"                  # SIMBAD's padded identifier
    sim = simbad([hd(m["HD"]) for m in mag] + [c[5] for c in CURATED])
    for m in mag:
        hit = sim.get(hd(m["HD"]))
        if not hit:
            continue
        ra, dec = num(m["_RAJ2000"]), num(m["_DEJ2000"])
        s_ra, s_dec = hit[1], hit[2]
        rad = max(sep_deg(ra, dec, s_ra, s_dec) * 1.5, 3 / 60)
        own = []
        if m["NGC/IC"]:
            n = m["NGC/IC"]
            num_ = n.lstrip("NICnic").lstrip("0")          # "N7023", "IC426", "I426"
            own = [f"NGC {num_}" if n[0] == "N" else f"IC {num_}"]
        names = aliases(ra, dec, rad, cats, own=own) or [f"Magakian {int(m['Seq'])}"]
        rows.append(dict(name=names[0], kind="reflection", ra=ra, dec=dec, radius_deg=rad,
                         star_names=f"HD {m['HD']}", star_sptypes=hit[3], star_ra=f"{s_ra:.4f}",
                         star_dec=f"{s_dec:.4f}", dist_pc="", quality="Magakian",
                         ref=BIB["magakian"], aliases=names))

    # --- curated
    for name, kind, ra, dec, rad, sid in CURATED:
        hit = sim.get(sid)
        if not hit:
            raise SystemExit(f"SIMBAD does not know {sid}")
        cat = [c for c in cats if c[0] == name]        # centre from the catalogue, not by hand
        if cat:
            ra, dec = cat[0][1], cat[0][2]
        if sep_deg(ra, dec, hit[1], hit[2]) > rad:
            print(f"warning: {name}: {sid} lies {sep_deg(ra, dec, hit[1], hit[2]):.2f} deg from "
                  f"the centre, outside its {rad} deg radius")
        names = aliases(ra, dec, rad, cats, own=[name])
        rows.append(dict(name=names[0], kind=kind, ra=ra, dec=dec, radius_deg=rad, star_names=" ".join(sid.split()),
                         star_sptypes=hit[3], star_ra=f"{hit[1]:.4f}", star_dec=f"{hit[2]:.4f}",
                         dist_pc="", quality="curated", ref=BIB["simbad"], aliases=names))

    # merge duplicates (same primary name): keep the HII/curated entry, then the larger one
    pri = {"curated": 0, "Shen": 1, "vdB": 2, "Magakian": 3}
    rows.sort(key=lambda r: (pri[r["quality"].split()[0]], -r["radius_deg"]))
    curated = {c[0] for c in CURATED}
    seen, out = set(), []
    for r in rows:
        key = (r["name"], r["star_names"].split(";")[0])
        if key in seen or (r["quality"] != "curated" and r["name"] in curated):
            continue
        seen.add(key)
        common = next((COMMON[n] for n in r["aliases"] if COMMON.get(n)), "")
        out.append(dict(name=r["name"], common_name=common, kind=r["kind"],
                        ra=f"{r['ra']:.4f}", dec=f"{r['dec']:.4f}", radius_deg=f"{r['radius_deg']:.3f}",
                        star_names=r["star_names"], star_sptypes=r["star_sptypes"],
                        star_ra=r["star_ra"], star_dec=r["star_dec"], dist_pc=r["dist_pc"],
                        quality=r["quality"], ref=r["ref"], aliases="; ".join(r["aliases"])))
    out.sort(key=lambda r: float(r["ra"]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    kinds = {k: sum(r["kind"] == k for r in out) for k in ("hii", "reflection", "wr")}
    print(f"wrote {len(out)} nebulae to {os.path.normpath(OUT)}: {kinds}; "
          f"{sum(bool(r['common_name']) for r in out)} with a common name")


if __name__ == "__main__":
    main()
