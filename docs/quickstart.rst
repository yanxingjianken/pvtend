Quickstart
==========

The five patterns
-----------------

``pvtend`` writes the tendency of a PV anomaly :math:`q'` as a sum of five patterns.
All five are built from the anomaly: :math:`q'` itself, its two gradients and two
combinations of its second derivatives.

.. list-table::
   :header-rows: 1
   :widths: 45 20 35

   * - Pattern
     - Coefficient
     - Meaning
   * - :math:`\Phi_1 = q'`
     - :math:`\beta` (s\ :sup:`-1`)
     - intensification
   * - :math:`\Phi_2 = \partial q'/\partial x`
     - :math:`\alpha_x` (m s\ :sup:`-1`)
     - eastward movement
   * - :math:`\Phi_3 = \partial q'/\partial y`
     - :math:`\alpha_y` (m s\ :sup:`-1`)
     - northward movement
   * - :math:`\Phi_4 = \partial^2 q'/\partial x\,\partial y`
     - :math:`\gamma_1` (m\ :sup:`2` s\ :sup:`-1`)
     - shear deformation
   * - :math:`\Phi_5 = \partial^2 q'/\partial x^2 - \partial^2 q'/\partial y^2`
     - :math:`\gamma_2` (m\ :sup:`2` s\ :sup:`-1`)
     - strain deformation

.. math::

   \frac{\partial q'}{\partial t} \approx
   \beta\,\Phi_1 - \alpha_x\,\Phi_2 - \alpha_y\,\Phi_3 - \gamma_1\,\Phi_4 - \gamma_2\,\Phi_5


Load the sample data and take the derivatives
---------------------------------------------

The package ships with an idealized anomaly: a Gaussian that strengthens, moves and
deforms at known rates, in three snapshots half an hour apart.

.. code-block:: python

   import numpy as np
   import matplotlib.pyplot as plt
   import pvtend

   # ── 1. Load the sample data (SI units) ───────────────────────────
   d = pvtend.load_idealized_pv()
   q0, q, q2 = d["q0"], d["q1"], d["q2"]          # PV anomaly q' at three times
   x_km, y_km = d["x_km"], d["y_km"]
   dx, dy, dt = d["dx_arr"], float(d["dy_m"]), float(d["dt"])      # m, m, s

   # ── 2. Tendency: centred difference at the middle time ───────────
   dq_dt = pvtend.ddt(np.stack([q0, q, q2]), dt)[1]

   # ── 3. First and second derivatives of q' ────────────────────────
   q_x  = pvtend.ddx(q, dx, periodic=False)
   q_y  = pvtend.ddy(q, dy)
   q_xy = pvtend.ddy(q_x, dy)
   q_xx = pvtend.ddx(q_x, dx, periodic=False)
   q_yy = pvtend.ddy(q_y, dy)

   # ── 4. Plot the tendency and the five patterns ───────────────────
   panels = [
       (dq_dt,       r"Tendency  $\partial q'/\partial t$"),
       (q,           r"$\Phi_1 = q'$"),
       (q_x,         r"$\Phi_2 = \partial q'/\partial x$"),
       (q_y,         r"$\Phi_3 = \partial q'/\partial y$"),
       (q_xy,        r"$\Phi_4 = \partial^2 q'/\partial x\,\partial y$"),
       (q_xx - q_yy, r"$\Phi_5 = \partial^2 q'/\partial x^2 - \partial^2 q'/\partial y^2$"),
   ]
   ticks = [-2000, 0, 2000]
   fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), layout="compressed")
   for ax, (field, title) in zip(axes.flat, panels):
       vmax = np.abs(field).max()
       im = ax.pcolormesh(x_km, y_km, field, vmin=-vmax, vmax=vmax, cmap="RdBu_r")
       ax.set(title=title, xlabel="km", ylabel="km", aspect="equal",
              xticks=ticks, yticks=ticks, xlim=(-2000, 2000), ylim=(-2000, 2000))
       fig.colorbar(im, ax=ax)
   plt.show()

.. image:: _static/quickstart_derivatives.png
   :alt: The tendency of the sample anomaly and the five patterns
   :width: 100%


Project the tendency onto the five patterns
-------------------------------------------

:func:`~pvtend.compute_orthogonal_basis` makes the patterns orthogonal to each other
(Gram-Schmidt, in the order of the table), and :func:`~pvtend.project_field` returns the
coefficients.  The sample data hold the true values, so the result can be checked.

.. code-block:: python

   from pvtend import compute_orthogonal_basis, project_field

   # ── 1. Orthogonal basis from q' and its derivatives ──────────────
   smoothing = dict(smoothing_deg=1.0, grid_spacing=float(d["grid_spacing_deg"]))
   basis = compute_orthogonal_basis(
       q, q_x, q_y, d["x_deg"], d["y_deg"],
       pv_anom_dx_dy=q_xy, pv_anom_dx_dx=q_xx, pv_anom_dy_dy=q_yy,
       mask="< 0",              # use only the points where q' is negative
       include_lap=False,       # the five patterns above
       **smoothing,
   )

   # ── 2. Project the tendency, smoothed like the patterns ──────────
   result = project_field(dq_dt, basis, apply_smoothing=True, **smoothing)

   for name, unit in [("beta", "s⁻¹"), ("ax", "m s⁻¹"), ("ay", "m s⁻¹"),
                      ("gamma1", "m² s⁻¹"), ("gamma2", "m² s⁻¹")]:
       true = float(d[f"{name}_true"])
       print(f"{name:7s}{result[name]:10.3g}   true value{true:10.3g}  {unit}")

   # ── 3. Plot the parts of the tendency on one colour scale ────────
   panels = [
       (np.where(basis.mask, dq_dt, np.nan), r"Tendency  $\partial q'/\partial t$"),
       (result["recon"], "Sum of the five parts"),
       (result["resid"], "Residual"),
       (result["int"],   r"Intensification  $\beta\,\Phi_1$"),
       (result["prop"],  r"Movement  $-\alpha_x\,\Phi_2 - \alpha_y\,\Phi_3$"),
       (result["def"],   r"Deformation  $-\gamma_1\,\Phi_4 - \gamma_2\,\Phi_5$"),
   ]
   vmax = np.abs(dq_dt).max()
   fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), layout="compressed")
   for ax, (field, title) in zip(axes.flat, panels):
       im = ax.pcolormesh(x_km, y_km, field, vmin=-vmax, vmax=vmax, cmap="RdBu_r")
       ax.set(title=title, xlabel="km", ylabel="km", aspect="equal",
              xticks=ticks, yticks=ticks, xlim=(-2000, 2000), ylim=(-2000, 2000))
   fig.colorbar(im, ax=axes, label=r"K m$^2$ kg$^{-1}$ s$^{-2}$")
   plt.show()

.. code-block:: text

   beta        1e-05   true value     1e-05  s⁻¹
   ax             15   true value        15  m s⁻¹
   ay          -8.03   true value        -8  m s⁻¹
   gamma1   9.05e+06   true value     9e+06  m² s⁻¹
   gamma2  -6.06e+06   true value    -6e+06  m² s⁻¹

.. image:: _static/quickstart_decomposition.png
   :alt: The tendency, the sum of its five parts, the residual and the parts
   :width: 100%

``result`` also holds each deformation part on its own (``def1`` and ``def2``).

.. note::

   The five patterns are the default of :func:`~pvtend.compute_orthogonal_basis`;
   before version 3.3 it was six.  ``include_lap=True`` adds the
   Laplacian :math:`\nabla^2 q'` as a sixth pattern, for diffusion (coefficient ``sigma``).
   It comes last in the orthogonalization, so the five coefficients above stay the same.

   For fields on the 1.5° grid of the example notebooks the default smoothing of 3° is used.
   Without the ``pv_anom_dx_dy``, ``pv_anom_dx_dx`` and ``pv_anom_dy_dy`` arguments the
   function takes the second derivatives itself, on a latitude-longitude patch centred at
   ``center_lat``.


Command-line pipeline
---------------------

The full production pipeline is a **three-pass** workflow:

0. **Pre-compute Helmholtz climatology** (one-time) — decompose the
   climatological (ū, v̄) into rotational / divergent parts for each month.
   Results are cached as 24 NetCDF files (~seconds).
1. **Compute** (Pass 0) — extract PV tendency terms for each tracked event into
   per-timestep NPZ files.  This is the most expensive step; with
   ``--n-workers 48`` it takes **~12 hours** for ~500 events.
2. **Classify** (Pass 1) — detect Rossby Wave Breaking on the NPZ
   patches and label each event as AWB, CWB, or neutral (~minutes).
3. **Composite** (Pass 2) — accumulate NPZ fields into variant-aware
   composites, stratified by RWB type (~seconds).

.. code-block:: bash

   # ── Pass 0a: Pre-compute Helmholtz climatology (one-time) ────────
   pvtend-pipeline clim-helmholtz \
       --clim-dir /path/to/climatology/ \
       --output-dir /path/to/climatology/ \
       --clim-stem era5_hourly_clim_1990-2020

   # ── Pass 0: Compute PV tendencies ────────────────────────────────
   # Recommended: 48 parallel workers → ~12 h for ~500 blocking events
   pvtend-pipeline compute \
       --event-type blocking \
       --events-csv tracked_events.csv \
       --era5-dir /path/to/era5/ \
       --clim-path /path/to/climatology/era5_hourly_clim_1990-2020 \
       --clim-helmholtz-dir /path/to/climatology/ \
       --out-dir /path/to/output/ \
       --dh-range='-49:25:1' \
       --center-mode eulerian \
       --year-range '1990:2011' \
       --stages onset peak decay \
       --n-workers 48 \
       --skip-existing

   # ── Pass 0, CESM2-LENS2 variant (6-hourly, noleap) ───────────────
   # Same pipeline, --source cesm. --era5-dir points at the member-year
   # archive (lens2_smbb_m{member}_{year}_plev.nc; CAM names U,V,OMEGA,
   # PV[PVU→SI on read],Z3,T,Q + PS); --clim-path at the single
   # slot-indexed climatology, which must carry the folded Helmholtz
   # bars u/v_rot_bar + u/v_div_bar (no --clim-helmholtz-dir needed).
   # One event CSV per member; --member selects the archive file and is
   # cross-checked against the CSV's m{member}_t{track} ids.
   pvtend-pipeline compute \
       --event-type blocking \
       --source cesm \
       --member 91 \
       --events-csv events_blocking_m091.csv \
       --era5-dir /path/to/cesm_archive/ \
       --clim-path /path/to/clim/LENS2_smbb91_100_wu9_clim_6hourly.nc \
       --out-dir /path/to/output/ \
       --dh-range='0:1' \
       --stages onset peak decay \
       --n-workers 64 \
       --skip-existing

   # ── Pass 1: RWB classification ───────────────────────────────────
   #   Detects overturning Z contours on multiple pressure levels and
   #   classifies each event-stage as AWB / CWB / Omega (both) / NEUTRAL.
   #   --levels accepts integer hPa values or 'wavg' (weighted-average Z).
   pvtend-pipeline classify \
       --npz-dir /path/to/output/ \
       --output /path/to/outputs/rwb_variant_tracksets.pkl \
       --levels 500 400 300 200 \
       --threshold 3

   # Single-field "wavg one level" mode (e.g. for the upper-trop 300/250/200
   # weighted-average Z): one field, threshold clamps to 1.
   pvtend-pipeline classify --npz-dir /path/to/output/ \
       --output /path/to/outputs/rwb_wavg.pkl --levels wavg --threshold 1

   # Second option — classify a pre-extracted patch file (.npz or .nc) of
   # single 2-D Z fields built on ANY grid (e.g. CESM f09), writing a per-event
   # AWB/CWB/Omega/NEUTRAL label CSV (npz tree stays the default):
   pvtend-pipeline classify \
       --patches /path/to/zwavg_patches.npz \
       --output /path/to/outputs/rwb_labels.csv
   # In Python, the same single-field classifier is the public
   #   pvtend.classify.classify_z_field(z2d, x_rel, y_rel) -> (awb, cwb)
   #   pvtend.classify.label_from_flags(awb, cwb) -> "AWB"/"CWB"/"Omega"/"NEUTRAL"

   # ── Pass 2: Variant-aware composite ──────────────────────────────
   #   Accumulates NPZ fields, separately for "original", "AWB_onset",
   #   "CWB_peak", etc.  Produces a single composite.pkl.
   pvtend-pipeline composite \
       --npz-dir /path/to/output/ \
       --rwb-pkl /path/to/outputs/rwb_variant_tracksets.pkl \
       --pkl-out /path/to/outputs/composite_blocking.pkl

The resulting ``composite_blocking.pkl`` holds a
:class:`~pvtend.composite_builder.CompositeResult` and is loaded with that
class:

.. code-block:: python

   from pvtend import CompositeResult

   comp = CompositeResult.load("composite_blocking.pkl")

   # Composite-mean PV at peak + 0 h for AWB events
   pv_awb = comp.mean_3d("pv_3d", "peak", 0, variant="AWB_peak")

   # 2-D reduction: a single level, or the exp(-z/H) weighted average
   pv_250 = comp.reduce_2d("pv_3d", "peak", 0, level_mode=250)
   pv_wavg = comp.reduce_2d("pv_3d", "peak", 0, level_mode="wavg")

   comp.stages, comp.variant_names, comp.available_dh("peak")

The notebook :doc:`notebooks/03_five_basis_projection_composite` projects such a
composite onto the five patterns.

.. note::

   Two composite formats exist and they need different loaders.
   ``pvtend-pipeline composite`` writes a
   :class:`~pvtend.composite_builder.CompositeResult`, read back with
   ``CompositeResult.load()`` and queried with ``mean_3d`` / ``reduce_2d``.
   :func:`~pvtend.load_composite_state` reads the older exported-globals
   format (:class:`~pvtend.composites.CompositeState`, queried with
   ``composite_mean_3d``), which is what the pre-CLI ERA5 notebooks
   produced. Pointing ``load_composite_state`` at a pipeline pickle raises
   ``TypeError``; pointing ``CompositeResult.load`` at a globals pickle
   raises ``AttributeError``.


Per-level piecewise PV inversion (PPVI)
---------------------------------------

The :mod:`pvtend.ppvi` subpackage adds **piecewise potential-vorticity
inversion** (Wu/Davis nonlinear balance) to each event NPZ: it decomposes the
balanced rotational-wind anomaly into the contribution induced by **each
pressure level's** PV / boundary-θ anomaly, across the **9 Wu levels
1000 → 100 hPa**.  The 1000 hPa (bottom-θ) and 100 hPa (top-θ) pieces are
Bretherton (1966) boundary sheets; levels 2–8 are interior PV.  Because the
perturbation balance is linear, the 9 single-level pieces sum **exactly** to the
full balanced field.

Per-event NPZ keys (for ``L`` in ``{1000, 850, 700, 500, 400, 300, 250, 200,
100}``):

* ``u_rot_anom_ppvi_{L}`` / ``v_rot_anom_ppvi_{L}`` (+ ``_3d``) — rotational-wind
  anomaly induced by inverting *only* level ``L``'s PV/θ piece;
* ``u/v_rot_anom_residual_ppvi`` — observed minus the sum of all per-level
  pieces (the unbalanced / divergent part);
* ``pv_anom_wu`` — the Wu PV anomaly that is inverted.

PPVI runs **by default** in ``compute`` (disable with ``--no-with-ppvi``); to
add it to *existing* NPZ (or recompute), use the ``ppvi`` subcommand.  The Wu
inversion can occasionally segfault on a few events; the fault-tolerant pool
retries and ``--skip-existing`` makes the run idempotent/resumable.  Because a
long-lived worker accumulates per-event reads, run very large migrations in
**chunks** (a few hundred events per invocation):

.. code-block:: bash

   # add / replace per-level PPVI fields in existing event NPZ (resumable)
   pvtend-pipeline ppvi \
       --event-type blocking \
       --events-csv tracked_events.csv \
       --era5-dir /path/to/era5/ \
       --clim-path /path/to/climatology/era5_hourly_clim_1990-2020 \
       --clim-helmholtz-dir /path/to/climatology/ \
       --out-dir /path/to/output/ \
       --dh-range='-12:13' \
       --n-workers 192 \
       --skip-existing

The per-level decomposition shows, e.g., that a blocking ridge's 250 hPa
circulation is driven mostly by the 250/200/300 hPa PV pieces, while the
warm-core 1000 hPa piece is weak and of opposite sign aloft.
