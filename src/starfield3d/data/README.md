# nebula_anchors.csv

Nebulae and the stars that light them, for `--cloud auto`. Each nebula's
distance is looked up at run time: its listed stars are matched (within 2″) in
the Gaia stars already downloaded for your field. The published region distance
is used only when none of them has a good parallax.

Rebuild it with `python tools/build_nebula_anchors.py` (it reads VizieR and
SIMBAD through their CfA mirrors).

| column | meaning |
|---|---|
| `name` | preferred catalogue name: Messier, then NGC, IC, Sharpless, vdB, RCW, LBN, WISE |
| `common_name` | popular name, where there is a well-established one |
| `kind` | `hii` (emission, lit by O/B stars), `reflection`, or `wr` (Wolf-Rayet wind nebula) |
| `ra`, `dec`, `radius_deg` | centre and size (J2000, degrees) |
| `star_names`, `star_sptypes`, `star_ra`, `star_dec` | the lighting star(s), `;`-separated |
| `dist_pc` | published region distance (HII regions from Shen et al. 2025 only) |
| `quality` | `Shen group I`/`II`/`III` (I is the most robust), `vdB`, `Magakian` or `curated` |
| `ref` | bibcode of the star identification |
| `aliases` | every catalogue name found at that position and size |

## Sources

- **HII regions and their exciting stars (457):** Shen et al. 2025, A&A 696,
  A67 (VizieR J/A+A/696/A67). Its regions come from the WISE catalogue of
  Anderson et al. 2014, ApJS 212, 1, and its stars from the papers it cites.
- **Reflection nebulae and their illuminating stars:**
  - van den Bergh 1966, AJ 71, 990 (VizieR VII/21), 148 entries;
  - Magakian 2003, A&A 399, 141 (J/A+A/399/141): only the entries with an HD
    star and not already in van den Bergh (112). Those stars were located in SIMBAD.
- **Curated (12):** famous nebulae none of those catalogues pair with their
  star, such as the North America Nebula (lit by the "Bajamar star"), IC 1396,
  the Soul and the Crescent. Each star was checked in SIMBAD, and each centre
  taken from the catalogues below.
- **Names only:**
  - Sharpless 1959 (VII/20);
  - Lynds 1965, LBN (VII/9);
  - Rodgers, Campbell & Whiteoak 1960, RCW (VII/216);
  - NGC/IC positions from NGC 2000.0 (Sinnott 1988, VII/118). Only the
    identifiers are kept.

What is copied: identifiers, spectral types, sizes, positions rounded to
0.0001°, and the published HII region distances. No Gaia catalogue table is
copied.

This research has made use of the VizieR catalogue access tool and the SIMBAD
database, both operated at CDS, Strasbourg, France.
