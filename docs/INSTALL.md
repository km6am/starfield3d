# Installing starfield3d

starfield3d is a Python program with a command-line interface. You need three
things:

1. **Python 3.10 or newer** (3.10 to 3.14 are tested).
2. **ffmpeg**, which writes the video.
3. **starfield3d itself**, installed with `pip` (or with conda for its dependencies).

Every dependency has ready-made packages for Windows, macOS (Intel and Apple
Silicon) and Linux (x86 and ARM), with two exceptions. Both concern the **3D dust
maps**, which need `healpy`:

- **Windows:** healpy has no Windows build. Everything else works, and the default
  background (`--surface laststars`) needs no dust map. For the dust maps, use
  WSL2 (see [Windows](#windows)).
- **Apple Silicon Macs on macOS 13 (Ventura) or older:** pip only has healpy for
  macOS 14 and newer. Use [conda](#option-b-conda) instead, which covers macOS 11
  and newer. Intel Macs are fine either way.

## 1. Python and ffmpeg

| system | Python | ffmpeg |
|---|---|---|
| **Windows** | Install from [python.org](https://www.python.org/downloads/windows/) and tick **"Add python.exe to PATH"** | `winget install Gyan.FFmpeg` in PowerShell, then open a new terminal |
| **macOS** | `brew install python` ([Homebrew](https://brew.sh)), or the python.org installer | `brew install ffmpeg` |
| **Ubuntu / Debian / WSL2** | usually installed; add `sudo apt install python3-venv python3-pip` | `sudo apt install ffmpeg` |
| **conda users** | see [Option B](#option-b-conda) | installed by conda |

Check both work in a **new** terminal:

```bash
python3 --version
```

```bash
ffmpeg -version
```

On Windows, use `py --version` instead of `python3 --version`.

## 2. Install starfield3d

### Option A: pip in a virtual environment (recommended)

A virtual environment keeps starfield3d and its packages apart from the rest of
your system. Make it once, in any folder:

```bash
python3 -m venv starfield3d-env
```

Activate it, each time you open a new terminal:

| system | command |
|---|---|
| macOS / Linux / WSL2 | `source starfield3d-env/bin/activate` |
| Windows PowerShell | `starfield3d-env\Scripts\Activate.ps1` |
| Windows cmd | `starfield3d-env\Scripts\activate.bat` |

If PowerShell refuses to run the activation script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

Then install everything (this needs no git):

```bash
pip install "starfield3d[all] @ https://github.com/KM6AM/starfield3d/archive/refs/heads/main.zip"
```

`[all]` adds three groups. You can install just the ones you need, e.g.
`starfield3d[xisf,tiff]`:

| extra | adds | needed for |
|---|---|---|
| `dust` | dustmaps, h5py, healpy | `--surface bayestar`, `edenhofer`, `joined`, and `--cloud` (skipped on Windows) |
| `xisf` | lz4, zstandard | compressed XISF files (PixInsight's default) |
| `tiff` | tifffile | 16/32-bit TIFF |

To upgrade later, run the same `pip install` with `--upgrade`.

### Option B: conda

starfield3d isn't on conda-forge, so install its dependencies from conda-forge
and starfield3d itself with pip:

```bash
conda create -n starfield3d -c conda-forge python=3.12 numpy scipy astropy pillow requests scikit-image ffmpeg dustmaps h5py healpy lz4 zstandard tifffile
```

```bash
conda activate starfield3d
```

```bash
pip install --no-deps "starfield3d @ https://github.com/KM6AM/starfield3d/archive/refs/heads/main.zip"
```

- `--no-deps` stops pip from installing second copies of what conda already installed.
- On Windows, conda-forge has no `dustmaps` build. Leave out `dustmaps` and `healpy` there.
- If pip says the folder you're running it from "can no longer be found", `cd ~` and run it again.

### Windows

Native Windows runs everything except the 3D dust maps. For those, install
**WSL2** with Ubuntu (`wsl --install` in an administrator PowerShell, then
restart). Then follow the Ubuntu rows above inside the Ubuntu terminal.

From WSL2, your Windows drives are under `/mnt/c`, `/mnt/d` and so on. For
example, `C:\Astro\M42` is `/mnt/c/Astro/M42`. Keep the dust maps inside WSL
(the default location) rather than on `/mnt/c`: they load much faster there.

## 3. Check it works

```bash
starfield3d --help
```

```bash
starfield3d render --help
```

## 4. Data starfield3d downloads

Only sky coordinates leave your computer, never your image.

| data | when | size | where it's kept |
|---|---|---|---|
| Gaia DR3 stars + distances (ESA archive) | first render of each field | 1–100 MB per field | `starfield3d-cache/<name>/` |
| Hipparcos (GAVO), for very bright stars | first render of each field | a few kB | same |
| Bayestar19 dust map (Harvard Dataverse) | `starfield3d fetch-dust bayestar` | 0.7 GB | `~/.cache/starfield3d/dustmaps` |
| Edenhofer 2024 dust map (Zenodo) | `starfield3d fetch-dust edenhofer` | 3.25 GB | same |

- **The dust maps download once.** Zenodo (Edenhofer) is slow, often under
  0.5 MB/s, so its 3.25 GB can take two to three hours. Start it when you can
  leave the computer on. Bayestar (0.7 GB) is usually much quicker. Use `--dust-dir`, or set `STARFIELD3D_DUST_DIR`, to keep them
  somewhere else.
- **Gaia queries** go in small pieces. The ESA archive stops anonymous queries
  after about a minute, so any piece that times out is split automatically.
  Typical times: a high-latitude galaxy field takes seconds, a 3° Milky Way field
  in Auriga about a minute, and a 2° field in the dense southern Milky Way (Carina)
  about 20 minutes. Progress is printed as it goes.
  - `--gmax 17.5` makes it faster.
  - `starfield3d fetch-gaia --name NAME --ra RA --dec DEC --radius DEG` fetches a
    field ahead of time, for example before going offline.

## Troubleshooting

| message | cause and fix |
|---|---|
| `Could not find a version that satisfies the requirement healpy`, or pip tries to compile healpy | Windows: an older starfield3d, so upgrade it. Apple Silicon on macOS 13 or older: use conda (Option B), or install without the dust maps: `starfield3d[xisf,tiff]` |
| `the 3D dust maps need the healpy package` | You're on native Windows. Use `--surface laststars`, or WSL2 |
| `ffmpeg not found` | Install ffmpeg (step 1) and open a new terminal |
| `No WCS found and no plate-solve hint` | Your images have no plate solution. See "What you need" in the README |
| `Error looking up DOI ... 403 Forbidden` from `fetch-dust bayestar` | An older starfield3d. Upgrade it |
| Gaia query keeps failing | ESA may be down. Retry later, or bring your own table with `--gaia-table` (README) |
| The video is upside down or mirrored compared with your image | Tell us which program saved the FITS. Meanwhile `--rotate 180` turns it |
