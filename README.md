# pvtend

[![PyPI](https://img.shields.io/pypi/v/pvtend.svg)](https://pypi.org/project/pvtend/)
[![Tests](https://github.com/yanxingjianken/pvtend/actions/workflows/test.yml/badge.svg)](https://github.com/yanxingjianken/pvtend/actions)
[![Documentation](https://readthedocs.org/projects/pvtend/badge/?version=latest)](https://pvtend.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/yanxingjianken/pvtend/blob/main/LICENSE)

**PV tendency decomposition for atmospheric blocking, propagating anticyclones, and all synoptic-scale cyclonic event lifecycle analysis.**

`pvtend` diagnoses the growth, propagation, and decay of mid-latitude weather events by decomposing potential vorticity (PV) tendencies from ERA5 pressure-level data onto physically meaningful components using an orthogonal basis framework. This is the Part I work of Yan et al. (in prep.) about blocking lifecycle analyses on onset, peak, decay stages.

## Gallery

<table>
<tr>
<td width="50%" align="center">
<img src="https://raw.githubusercontent.com/yanxingjianken/pvtend/main/docs/_static/reconstruction_demo.png" alt="A PV tendency, the sum of its five parts, the residual and the five parts" width="100%"/><br/>
<em>Idealized validation — the tendency of a Gaussian PV anomaly with prescribed
intensification, propagation and deformation is decomposed into five orthogonal
patterns and reconstructed with near-zero residual.</em>
</td>
<td width="50%" align="center">
<img src="https://raw.githubusercontent.com/yanxingjianken/pvtend/main/docs/_static/lifecycle_demo.gif" alt="Real blocking lifecycle decomposition" width="100%"/><br/>
<em>Real ERA5 blocking event (track 425) — animated lifecycle showing
total PV on a cartopy map (left) and the five projected basis components
(right) evolving from 13 h pre-onset to 12 h post-onset.
The PV fields are weighted averages over the 400, 300, 250 and 200 hPa levels.</em>
</td>
</tr>
<tr>
<td colspan="2" align="center">
<img src="https://raw.githubusercontent.com/yanxingjianken/pvtend/main/docs/_static/z_lifecycle_demo.gif" alt="Geopotential-height lifecycle decomposition" width="100%"/><br/>
<em>The same five-basis decomposition for the 500 hPa geopotential height of
track 425: height anomaly from the 1990–2020 hourly climatology (left) and
the five coefficients and patterns (right). See notebook
<code>03z_five_basis_projection_geopotential</code>.</em>
</td>
</tr>
</table>

### Event catalogues

Blocking and PRP-high events are identified as persistent anticyclonic anomalies in 500 hPa geopotential height.
We are using [**TempestExtremes** v2.1](https://gmd.copernicus.org/articles/14/5023/2021/) to track contiguous Z500 anomaly features that exceed a fixed threshold for ≥5 days, producing CSV catalogues with columns for event ID, centre lat/lon, onset/peak/decay timestamps, and area. Following the threshold as in [Drouard et al. (2021)](https://agupubs.onlinelibrary.wiley.com/doi/abs/10.1029/2020JD034082), we separate the tracked features into blocking and propagating (prp) high pressure systems.

> **Sample catalogue (ERA5, 1990–2020 blocking):** [`ERA5_TempestExtremes_z500_anticyclone_blocking.csv`](https://github.com/yanxingjianken/pvtend/raw/main/docs/_static/ERA5_TempestExtremes_z500_anticyclone_blocking.csv)

The CSVs are the inputs for `pvtend-pipeline compute`, which extracts event-centred patches and runs the full PV-tendency decomposition for each event in the blocking/prp catalogue.

## Features

- **Helmholtz-first architecture** (v2.0): Helmholtz decomposition on the **total wind** field; climatological Helmholtz pre-computed as 24 monthly NetCDF files; anomaly Helmholtz = total − clim (no separate anomaly solve)
- **53 cross-term PV tendency budget**: 20 primary + 16 alt-vertical + 16 div dry/moist horizontal + Q_LHR, all written per-timestep to NPZ
- **PV tendency computation**: RHS has zonal advection, baroclinic counter propagation, vertical advection, and approximated diabatic heating terms.
- **QG omega solver**: Hoskins Q-vector formulation with **two methods**: LOG20/SIP (default, Numba-accelerated 3-D elliptic, Li & O'Gorman 2020) and SP19 (Steinfeld & Pfahl 2019 empirical 1/3 scaling). Optional `center_lat` for dynamic f₀. **Divergence guard (v2.23)**: a SIP solve whose final residual ratio is not finite or above one (the 0.93 relaxation runs away on the anisotropic 75–85 N rows of some events and returns 1e38 Pa/s with no error) is restarted from the same initial state at α = 0.5; converged solves are untouched (byte-identical output), and every NPZ records `omega_sip_final_residual/alpha/iters/retried/diverged_{adiabatic,qg_diabatic,lhr_moist}` for the blow-up scan (`--fields sip`).
- **Helmholtz decomposition**: Spherical vorticity/divergence (with tan φ/a metric), conservative spherical Poisson solver (FFT in lon + tridiagonal in lat), spectral gradient for wind recovery — all on the full NH grid. Since v2.10 a **spherical-harmonic backend** (`pvtend.sh_ops`, via `pyspharm`) is the default (`method="spectral"`); legacy FFT path remains as `method="fft"`. NH inputs are parity-mirrored to the global sphere, giving a near-zero harmonic residual.
- **Four-way omega decomposition**: ω_dry (QG A+B), ω_qg_moist (term C via ∂T/∂t), ω_emanuel_moist (Emanuel LHR), ω_moist (full residual), with corresponding divergent winds recovered by **independent** spherical Poisson inversion (verified linear to machine precision)
- **Orthogonal basis decomposition**: Projects a PV tendency onto five patterns made from the PV anomaly q′: q′ itself (intensification, β), ∂q′/∂x and ∂q′/∂y (propagation, αx and αy), ∂²q′/∂x∂y (shear deformation, γ₁) and ∂²q′/∂x² − ∂²q′/∂y² (strain deformation, γ₂). The Laplacian ∇²q′ (diffusion, σ) is an optional sixth (`include_lap`). Optional **temporal down-scaling** (bi-linear interpolation with weight `interp_alpha`) from hourly to 15-minute evaluation instants via `_prev` keyword arguments. **Single-blob selection**: when the threshold mask produces multiple disconnected regions, only the connected component enclosing (or nearest to) the patch centre is retained
- **RWB detection**: Two classification methods — **bay** (path-order, recommended with circumpolar-cropped contours) and **tilt** (centerline slope ±0.15 dead zone). Circumpolar-first contour extraction for robust NH analysis. Each event-stage is labelled **AWB / CWB / Omega (both bays) / NEUTRAL**. The single-field public API `pvtend.classify.classify_z_field(z2d, x_rel, y_rel)` + `label_from_flags(...)` classifies one 2-D Z patch on any grid; `pvtend-pipeline classify --patches <.npz|.nc>` classifies a pre-extracted patch stack (e.g. CESM f09) to a label CSV (the NPZ tree → PKL stays the default).
- **Composite lifecycle**: Multi-stage ensemble averaging with onset/peak/decay staging
- **NaN-safe throughout**: All grid, derivative, solver, bootstrap, and plotting routines use `nanmean`/`nanpercentile` to handle partial-NaN edge events without corrupting composites or flipping projection signs
- **ω blowup detection** (v2.10.8): Per-event NPZ scan via `scripts/aggregate_qg_blowup.py`. Each event NPZ embeds `max_abs_w_{adiabatic,diabatic,qg_diabatic,lhr_moist}_300` scalars; tracks whose any-stage max exceeds **25 Pa/s** are flagged. Raw ERA5 ω is observationally bounded (1990-2020 hourly: max=22.4, 99.9th=19.9 Pa/s) so only the QG-solver output ever blows up. Replaces both the silent in-solver ±5 Pa/s clip used in pvtend ≤ 2.9 and the v2.10.1–7 raw-ERA5 glob scan.
- **Piecewise PV inversion (PPVI)**: attributes the balanced rotational-wind anomaly to its PV/θ sources across **9 levels 1000→100 hPa** (the 1000 hPa bottom-θ and 100 hPa top-θ pieces are Bretherton boundary sheets). The inversion is global: the vendored spectral Newton–Krylov solver (`ppvi/spherical/`, a verbatim copy of `pv_inversion_spherical`; adapter `ppvi/spherical_engine.py`) solves the nonlinear balance on the closed sphere — no lateral boundary and so no piece standing for one, ordinary points at the pole, float64, every catalogue event converging in ~4 Newton steps. Two decompositions, `--ppvi-pieces`: **`scale`** (default) gives four pieces `surface`/`lower`/`upper_p`/`upper_e`, splitting the upper levels into a planetary (zonal k≤4, confined to the tracked object) and an eddy part; `per_level` gives the 9 single-level pieces `u/v_rot_anom_ppvi_{L}(_3d)`. Both write `u/v_rot_anom_residual_ppvi(_3d)` (record's observed anomaly − Σ pieces), `pv_anom_wu(_3d)`, `u/v_rot_anom_sph(_3d)` (the engine's own observed anomaly, which the pieces close against exactly) and the `ppvi_*` convergence scalars. The pieces sum **exactly** to the all-sources solve (midpoint linearisation of a quadratic system). Enabled by default in `compute` (`--with-ppvi`); migrate existing NPZ with the `ppvi` subcommand. The two decompositions write different key sets — do not mix them in one output directory. In `scale` mode the writer also persists the **archive-PV split itself**: `pv_anom_p(_3d)` / `pv_anom_e(_3d)` and `pv_split_mask_3d`, seeded on the archive anomaly (v2.17).
  The solver grid is its own: `--ppvi-solver-grid NLAT NLON` sets the Gaussian grid and hence the truncation, independently of the archive grid the event is read from and cropped back onto. Below-ground levels (CESM f09 under high terrain) are gap-filled hydrostatically before the state is prepared; the `GridProfile` config (`ERA5_1P5_NH` default, `CESM_F09`) carries the grid metadata.
- **CLI pipeline**: End-to-end processing via `pvtend-pipeline` command (`compute`, `clim-helmholtz`, `classify`, `composite`, `blowup-scan`, `ppvi`)

## Installation

```bash
# From PyPI
pip install pvtend

# Or with uv (fast, Rust-based installer)
uv pip install pvtend

# From source (development)
git clone https://github.com/yanxingjianken/pvtend.git
cd pvtend
pip install -e ".[dev]"

# With micromamba
micromamba create -f environment.yml
micromamba activate pvtend_env
pip install -e ".[dev]"
```

### Spherical-harmonic backend (recommended)

The Helmholtz / QG-ω velocity-potential / mixed-second-derivative
operators default to a spherical-harmonic backend
(`pvtend.sh_ops`, built on `pyspharm` / `windspharm`).  These two
packages compile Fortran code at install time, so they are kept as an
**optional extra**:

```bash
# conda-forge ships pre-built packages (recommended)
micromamba install -c conda-forge windspharm pyspharm

# Or via pip with numpy already installed and a Fortran compiler:
pip install --no-build-isolation pyspharm windspharm
```

With these installed, ``method="spectral"`` (the default) is used.
Without them, callers fall back to the legacy FFT path or raise a clear
error directing the user to install the SH extras.

`pvtend-pipeline compute` also needs `dask`, which reads many files at once, and runs its
omega-equation solver much faster with `numba`:

```bash
micromamba install -c conda-forge dask numba
```

## Quick Start

```python
import numpy as np
import pvtend
from pvtend import compute_orthogonal_basis, ddt, ddx, ddy, project_field

# Bundled sample: a PV anomaly q' at three times, with known coefficients
d = pvtend.load_idealized_pv()
q, dx, dy, dt = d["q1"], d["dx_arr"], float(d["dy_m"]), float(d["dt"])
dq_dt = ddt(np.stack([d["q0"], q, d["q2"]]), dt)[1]

# First and second derivatives of the anomaly
q_x, q_y = ddx(q, dx, periodic=False), ddy(q, dy)
q_xx, q_xy, q_yy = ddx(q_x, dx, periodic=False), ddy(q_x, dy), ddy(q_y, dy)

# Five orthogonal patterns made from q', then the coefficients of the tendency
smoothing = dict(smoothing_deg=1.0, grid_spacing=float(d["grid_spacing_deg"]))
basis = compute_orthogonal_basis(
    q, q_x, q_y, d["x_deg"], d["y_deg"],
    pv_anom_dx_dy=q_xy, pv_anom_dx_dx=q_xx, pv_anom_dy_dy=q_yy,
    include_lap=False, **smoothing,
)
result = project_field(dq_dt, basis, apply_smoothing=True, **smoothing)

for name in ("beta", "ax", "ay", "gamma1", "gamma2"):
    true = float(d[f"{name}_true"])
    print(f"{name:7s}{result[name]:10.3g}   true value{true:10.3g}")
```

| Pattern | Coefficient | Meaning |
|---|---|---|
| Φ₁ = q′ | β (s⁻¹) | intensification |
| Φ₂ = ∂q′/∂x | αx (m s⁻¹) | eastward movement |
| Φ₃ = ∂q′/∂y | αy (m s⁻¹) | northward movement |
| Φ₄ = ∂²q′/∂x∂y | γ₁ (m² s⁻¹) | shear deformation |
| Φ₅ = ∂²q′/∂x² − ∂²q′/∂y² | γ₂ (m² s⁻¹) | strain deformation |

The tendency is approximated by βΦ₁ − αxΦ₂ − αyΦ₃ − γ₁Φ₄ − γ₂Φ₅. These five are the default
of `compute_orthogonal_basis`. `include_lap=True` adds the Laplacian ∇²q′ (diffusion, coefficient σ) as a sixth
pattern; it comes last in the orthogonalization, so the five coefficients stay the same. The
[quickstart](https://pvtend.readthedocs.io/en/latest/quickstart.html) plots every part.

### CLI Pipeline

```bash
# Step 0a: Pre-compute Helmholtz climatology (once, ~5 min)
pvtend-pipeline clim-helmholtz \
    --clim-dir /data/climatology/ \
    --output-dir /data/climatology/

# Step 1: Compute PV tendencies → per-event NPZ files
pvtend-pipeline compute \
    --event-type blocking \
    --events-csv events.csv \
    --era5-dir /data/era5/ \
    --clim-path /data/climatology/era5_hourly_clim_1990-2020 \
    --clim-helmholtz-dir /data/climatology/ \
    --out-dir /data/composite_blocking_tempest/ \
    --dh-range=-49:25 --skip-existing

# Step 2: RWB classification → variant tracksets PKL
#   --levels accepts integer hPa values or 'wavg' (weighted-average Z)
pvtend-pipeline classify \
    --npz-dir /data/composite_blocking_tempest/ \
    --output /data/outputs/rwb_variant_tracksets.pkl \
    --stages onset peak decay \
    --levels 500 400 300 200 --threshold 3

# Step 3: Variant-aware composite accumulation → composite PKL
pvtend-pipeline composite \
    --npz-dir /data/composite_blocking_tempest/ \
    --rwb-pkl /data/outputs/rwb_variant_tracksets.pkl \
    --pkl-out /data/outputs/composite.pkl
```

The composite is then projected onto the five patterns in Python: see the notebook
[`03_five_basis_projection_composite`](https://github.com/yanxingjianken/pvtend/blob/main/examples/03_five_basis_projection_composite.ipynb).

## Workflow

```mermaid
graph TD
    A[ERA5 Monthly NetCDF] --> B[pvtend.preprocessing]
    B --> C[Regridded NH Grid]
    C --> D[pvtend.climatology]
    D --> E[Monthly Climatology]
    E --> E2[pvtend.climatology — clim-helmholtz]
    E2 --> E3[24 Helmholtz Clim NetCDF]
    C & E & E3 --> F[pvtend.tendency.TendencyComputer]
    F --> G[PV Tendency Terms]
    F --> I[pvtend.helmholtz — Helmholtz on total wind]
    I --> I2[u_rot, u_div, v_rot, v_div]
    I2 & E3 --> I3[Anomaly Helmholtz = total − clim]
    G --> H[pvtend.omega — QG ω solver]
    H & I2 --> J[pvtend.moist_dry — ω splitting + 4 independent Poisson inversions]
    G & J & I3 --> K[Per-event NPZ patches — 53 cross-terms]
    C & E --> P1[pvtend.ppvi — piecewise PV inversion on the closed sphere]
    P1 --> P2[scale: surface lower upper_p upper_e default / per_level: 9 single-level pieces]
    P2 --> K
    K --> L1[pvtend.classify — RWB Pass 1]
    L1 --> L1a[rwb_variant_tracksets.pkl]
    K & L1a --> L2[pvtend.composite_builder — Pass 2]
    L2 --> L2a[composite.pkl]
    L2a --> W1[website/export_composite_web.py]
    L2a --> W2[website/build_and_export_clusters.py]
    W1 --> W3[blocking_export and prp_export JSON.gz]
    W2 --> W3
    W3 --> W4[blocking-plots viewer with contour and arrow overlays]
    L2a --> M[pvtend.decomposition — Orthogonal basis]
    M --> N[β, αx, αy, γ₁, γ₂ coefficients]
    N --> O[pvtend.plotting — Publication figures]
```

## Website Export

The repository also contains a lightweight website export pipeline for the blocking/PRP composite viewer. The JSON exports under `website/blocking_export/` and `website/prp_export/` are built from the latest per-event NPZ patches, RWB trackset pickles, and blowup-exclusion CSVs. The exports include grouped field metadata, basis payloads, and vector-overlay definitions so the viewer can switch between scalar contours and wind-arrow overlays.

`website/build_and_export_clusters.py` prefers `rwb_variant_tracksets_wavg.pkl` and applies `outputs/blowup_scan/exclude_tracks_{event_type}.csv` by default when the file exists. This keeps the web viewer's `All Events` count and fields consistent with the screened production composites and avoids uploading composites contaminated by QG-omega blowup tracks. The clustered export also writes parent total variants (`awb`, `cwb`, and `rwb`) for all events with anticyclonic, cyclonic, or either type of wave breaking, alongside the regional sub-clusters. `website/upload_to_hf.py --clean-figures` uploads the refreshed `blocking/` and `prp/` JSON trees, removes stale remote JSONs, deletes the old Hugging Face `figures/` folder, and uploads `website/README.md` as the dataset card.

```bash
micromamba run -n blocking python website/build_and_export_clusters.py --event-type blocking
micromamba run -n blocking python website/build_and_export_clusters.py --event-type prp
micromamba run -n blocking python website/upload_to_hf.py --clean-figures
```

```mermaid
graph TD
    A[outputs/era5_blocking and outputs/era5_prp NPZ patches] --> B[outputs/blowup_scan exclude CSVs]
    A --> C[rwb_variant_tracksets_wavg.pkl]
    B --> D[website/build_and_export_clusters.py]
    C --> D
    A --> D
    D --> E[website/blocking_export JSON.gz with total and clustered variants]
    D --> F[website/prp_export JSON.gz with total and clustered variants]
    E --> G[website/upload_to_hf.py --clean-figures]
    F --> G
    G --> H[Hugging Face dataset blocking-composites]
    H --> I[blocking-plots viewer]
```

## Publication Figures

The `paper/generals_paper_1/scripts/` directory contains the current paper Figure 5-8 generation workflow. Shared budget definitions live in `_paper_budget.py`, which centralizes the Eq. 11 term mapping, the pressure-weighted `wavg` level, the `q'<0` projection basis, p99.9 track-exclusion lists, and the Figure 7 bootstrap cache location.

- `fig5_beta_closure_qg_onset_wavg.py` renders the blocking-onset raw PV-tendency closure and corresponding `beta*Phi_1` projections in two four-column blocks. The stationary-flow and baroclinic advection terms are split into separate columns, with term subtitles, panel-specific colorbars, a shared range for the six process-projection colorbars, total-PV contours on the LHS panel, and wind arrows on the other raw-term panels.
- `fig6_beta_stacked_qg_wavg.py` renders the wavg-only onset lifecycle stacked-bar budget for `beta`, with the direct `partial q / partial t` projection overlaid as a black step curve and colors matched to `examples/05_stacked_bar_beta.ipynb` cell 14.
- `fig7_ax_bootstrap_blocking_vs_prp_qg_wavg.py` renders peak-stage blocking versus propagating-anticyclone `alpha_x` bootstrap bars from event NPZs after excluding p99.9 blowup tracks. Projections use the full event fields without a pre-projection significance mask, the `pv_dt` bars include simple mean-value labels, and repeated runs reuse `paper/generals_paper_1/scripts/cache/` when the inventory and settings match.
- `fig8_gamma_rwb_awb_cwb_onset_wavg.py` renders AWB/CWB onset raw maps and `-gamma_1*Phi_4 - gamma_2*Phi_5` deformation projections for four selected Eq. 11 terms (QG-diabatic paper definitions, one colorbar per panel). The tilt angle, stretch axis `alpha`, tilt tendency and aspect-ratio tendency of every Eq. 11 term come from the second moments of the full term over the connected `q'<0` anomaly, in a local metric frame at the mean event-centre latitude; the deformation part is put through the same formulas and printed beside it, with a check that the terms' tilt tendencies add up. Arrows mark the full-term stretch axis (outward) and the perpendicular axis (inward), converted to the longitude-latitude plane.

All four scripts write PNG and PDF files into `paper/generals_paper_1/figures/`, and `paper/generals_paper_1/main.tex` includes the generated PNGs.

```mermaid
graph TD
    A[outputs/era5_blocking/composite_blocking.pkl] --> B[_paper_budget.py]
    B --> C[fig5_beta_closure_qg_onset_wavg.py]
    B --> D[fig6_beta_stacked_qg_wavg.py]
    B --> M[fig8_gamma_rwb_awb_cwb_onset_wavg.py]
    E[outputs/era5_blocking and outputs/era5_prp event NPZs] --> B
    F[p99.9 exclude CSVs] --> B
    B --> G[fig7_ax_bootstrap_blocking_vs_prp_qg_wavg.py]
    G --> H[scripts/cache/bootstrap NPZ]
    C --> I[figures/fig5_beta_closure_qg_onset_wavg PNG/PDF]
    D --> J[figures/fig6_beta_stacked_qg_wavg PNG/PDF]
    G --> K[figures/fig7_ax_bootstrap_blocking_vs_prp_qg_wavg PNG/PDF]
    M --> N[figures/fig8_gamma_rwb_awb_cwb_onset_wavg PNG/PDF]
    I & J & K & N --> L[paper/generals_paper_1/main.tex]
```

## Package Structure

```
src/pvtend/
├── __init__.py          # Public API
├── _version.py          # Version
├── cli.py               # CLI entry point (clim-helmholtz, compute, classify, composite, ppvi, blowup-scan)
├── constants.py         # Physical constants
├── grid.py              # NH grid & event patches
├── preprocessing.py     # ERA5 loading & regridding
├── derivatives.py       # Finite difference operators
├── climatology.py       # Fourier-filtered climatology + Helmholtz climatology (compute/load)
├── omega.py             # QG omega solver (LOG20/SIP or SP19)
├── helmholtz.py         # Helmholtz decomposition (spherical Poisson + spectral gradient + laplacian_spherical_fft)
├── moist_dry.py         # Moist/dry omega split & independent Poisson wind recovery (solve_chi_from_omega, verify_div_additivity)
├── isentropic.py        # Isentropic PV-tendency diagnostics
├── tendency.py          # Main pipeline: Helmholtz-first, 53 cross-terms, data loading, derivatives, NPZ output
├── classify.py          # RWB classification Pass 1 (AWB/CWB/Omega/NEUTRAL → variant PKL; classify_z_field single-field API)
├── composite_builder.py # Variant-aware composite accumulation Pass 2
├── rwb.py               # RWB detection (bay & tilt methods, circumpolar-first)
├── composites.py        # Legacy composite lifecycle
├── data/                # Bundled sample data
│   ├── __init__.py      # load_idealized_pv() loader
│   └── idealized_pv.npz # Gaussian PV anomaly at three times with its true coefficients (scripts/make_idealized_pv.py)
├── decomposition/       # Orthogonal five-basis framework (Laplacian optional)
│   ├── __init__.py
│   ├── smoothing.py
│   ├── basis.py
│   ├── interpolation.py # Temporal bi-linear interpolation (lerp_fields)
│   └── projection.py
├── plotting/            # Visualization
│   ├── __init__.py
│   ├── basis_plots.py
│   ├── coefficient_plots.py
│   ├── field_plots.py
│   ├── composite_explorer.py  # plot_var: single-variable composite explorer with bootstrap
│   └── baroclinic.py          # plot_baroclinic_tilt: two-level v′ overlay
└── io/                  # File I/O
    ├── __init__.py
    ├── era5.py
    ├── npz.py
    └── pkl.py

website/
├── export_composite_web.py   # JSON.gz export for the blocking/PRP web viewer
├── build_and_export_clusters.py # Cluster-aware export and diagnostics generation
├── upload_to_hf.py           # Sync local website exports to Hugging Face
├── blocking_export/          # Exported blocking viewer payloads
├── prp_export/               # Exported PRP viewer payloads
└── cluster_diagnostics/      # Cluster composite diagnostics used for QA
```

## Example Notebooks

Notebooks using **real ERA5 blocking event data**: per-event NPZ files under `outputs/era5_blocking`, `outputs/era5_prp` and `outputs/era5_blocking_track425` (every hour around the onset of one event), and composite PKL files under `outputs/era5_blocking_onset_lifecycle` and `tempest_extreme_4_basis/outputs`:

| Notebook | Description |
|----------|-------------|
| [`00_idealized_5basis`](https://github.com/yanxingjianken/pvtend/blob/main/examples/00_idealized_5basis.ipynb) | Idealized negative Gaussian PV anomaly matching paper Figure 3: prescribed β/αx/αy/γ₁/γ₂, the five patterns, projection & reconstruction |
| [`01_rwb_and_derivatives`](https://github.com/yanxingjianken/pvtend/blob/main/examples/01_rwb_and_derivatives.ipynb) | Grid setup, `ddx`/`ddy`/`ddp` derivatives of the PV anomaly, RWB detection on a real event |
| [`02_helmholtz_and_qg_omega`](https://github.com/yanxingjianken/pvtend/blob/main/examples/02_helmholtz_and_qg_omega.ipynb) | 3-D Helmholtz decomposition, QG omega (LOG20 vs SP19), moist/dry ω split |
| [`03_five_basis_projection`](https://github.com/yanxingjianken/pvtend/blob/main/examples/03_five_basis_projection.ipynb) | Five orthogonal patterns from q′ and its derivatives (Φ₁–Φ₅), project ∂q/∂t → β/αx/αy/γ₁/γ₂, lifecycle curves of one blocking event |
| [`03_five_basis_projection_composite`](https://github.com/yanxingjianken/pvtend/blob/main/examples/03_five_basis_projection_composite.ipynb) | ↳ *Composite variant*: the same projection for the mean of many events |
| [`03c_five_basis_cyclone`](https://github.com/yanxingjianken/pvtend/blob/main/examples/03c_five_basis_cyclone.ipynb) | ↳ *Cyclone variant*: the same projection for a cyclone near the surface (1000 hPa, q′ > 0), lifecycle + budget closure |
| [`03z_five_basis_projection_geopotential`](https://github.com/yanxingjianken/pvtend/blob/main/examples/03z_five_basis_projection_geopotential.ipynb) | ↳ *Height variant*: the same projection for the 500 hPa **geopotential-height** anomaly z′ |
| [`04_single_var_composite`](https://github.com/yanxingjianken/pvtend/blob/main/examples/04_single_var_composite.ipynb) | Single-variable composite explorer on pressure levels using `pvtend.plotting.plot_var` |
| [`04i_single_var_isentropic_composite`](https://github.com/yanxingjianken/pvtend/blob/main/examples/04i_single_var_isentropic_composite.ipynb) | ↳ *Supplement*: same as 04 but on **isentropic (θ) surfaces** |
| [`05_stacked_bar_beta`](https://github.com/yanxingjianken/pvtend/blob/main/examples/05_stacked_bar_beta.ipynb) | Stacked-bar β decomposition by PV-tendency term across lifecycle hours |
| [`05b_grouped_terms_bootstrap`](https://github.com/yanxingjianken/pvtend/blob/main/examples/05b_grouped_terms_bootstrap.ipynb) | ↳ *Supplement*: grouped PV-tendency terms with **bootstrap resampling & significance** |
| [`06_baroclinic_structure`](https://github.com/yanxingjianken/pvtend/blob/main/examples/06_baroclinic_structure.ipynb) | 3-D composite PV anomaly, lon–p cross-sections, 2-PVU tropopause, v′ tilt via `plot_baroclinic_tilt` |
| [`07_facet_blocking_vs_prp`](https://github.com/yanxingjianken/pvtend/blob/main/examples/07_facet_blocking_vs_prp.ipynb) | Facet comparison of blocking vs PRP: bar charts with bootstrap significance, shared-cbar spatial maps, baroclinic tilt |

## Testing

```bash
pytest tests/ -v
```

## Documentation

Full documentation at [pvtend.readthedocs.io](https://pvtend.readthedocs.io).

Build locally:

```bash
cd docs && make html
```

## Citation

If you use this package in your research, please cite:

```bibtex
@software{yan2025pvtend,
  author = {Yan, Xingjian and Tamarin-Brodsky, Talia},
  title = {pvtend: PV tendency decomposition for atmospheric blocking},
  year = {2025},
  url = {https://github.com/yanxingjianken/pvtend}
}
```

## License

MIT — see [LICENSE](https://github.com/yanxingjianken/pvtend/blob/main/LICENSE).
