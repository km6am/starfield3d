"""Credit lines for videos made with starfield3d (the data licences ask for them)."""

GAIA = ("This work has made use of data from the European Space Agency (ESA) mission Gaia "
        "(https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis "
        "Consortium (DPAC). Credit: ESA/Gaia/DPAC (CC BY-NC 3.0 IGO).")
DIST = "Distances: Bailer-Jones et al. 2021, AJ 161, 147."
HIP = "Bright stars: Hipparcos, ESA 1997, ESA SP-1200. Credit: ESA."
GAVO = "This work is based in part on services provided by the GAVO data center."
BAYESTAR = "Dust: Bayestar19, Green et al. 2019, ApJ 887, 93."
EDENHOFER = "Dust: Edenhofer et al. 2024, A&A 685, A82 (CC BY 4.0)."
TOOL = "Made with starfield3d (https://github.com/KM6AM/starfield3d)."
NC = ("Gaia and Hipparcos data are licensed CC BY-NC 3.0 IGO: non-commercial sharing is fine "
      "with this credit; commercial use needs prior permission from ESA (data.licences@esa.int).")


def credit_lines(surface="laststars"):
    lines = [GAIA, DIST, HIP, GAVO]
    if surface == "bayestar":
        lines.append(BAYESTAR)
    elif surface == "edenhofer":
        lines.append(EDENHOFER)
    return lines + [TOOL]


def write_credits(path, surface="laststars"):
    with open(path, "w") as fh:
        fh.write("\n".join(credit_lines(surface)) + "\n\nNote: " + NC + "\n")
