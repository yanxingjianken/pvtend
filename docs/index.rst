pvtend: PV Tendency Decomposition
=================================

Version |release| · `Source on GitHub <https://github.com/yanxingjianken/pvtend>`_ · `README <https://github.com/yanxingjianken/pvtend#readme>`_

**PV tendency decomposition for atmospheric blocking, propagating anticyclones,
and all synoptic-scale cyclonic event lifecycle analysis.**

``pvtend`` diagnoses the growth, propagation, and decay of mid-latitude weather
events by decomposing potential vorticity (PV) tendencies from ERA5
pressure-level data onto physically meaningful components using an orthogonal
basis framework.  This is the Part I work of Yan et al. (in prep.) about
blocking lifecycle analyses on onset, peak, decay stages.

Gallery
-------

.. raw:: html

   <style>
   .gallery-carousel { position: relative; max-width: 90%; margin: 0 auto 1.5em; }
   .gallery-slide { display: none; text-align: center; }
   .gallery-slide.active { display: block; }
   .gallery-slide img { max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; }
   .gallery-slide .caption { font-style: italic; font-size: 0.92em; margin-top: 0.4em; color: #555; }
   .gallery-nav { text-align: center; margin-top: 0.6em; }
   .gallery-nav button { font-size: 1.1em; padding: 0.3em 1.2em; margin: 0 0.4em;
     cursor: pointer; border: 1px solid #aaa; border-radius: 4px; background: #f7f7f7; }
   .gallery-nav button:hover { background: #e0e0e0; }
   .gallery-counter { text-align: center; font-weight: bold; margin-bottom: 0.3em; font-size: 0.95em; }
   </style>

   <div class="gallery-carousel" id="pvtend-gallery">
     <div class="gallery-counter" id="gallery-counter">1 / 3</div>
     <div class="gallery-slide active" data-idx="0">
       <img src="_static/reconstruction_demo.png"
            alt="A PV tendency, the sum of its five parts, the residual and the five parts"/>
       <div class="caption">
         Idealized validation: the tendency of a Gaussian PV anomaly with
         prescribed intensification, propagation and deformation is decomposed
         into five orthogonal patterns and reconstructed with near-zero residual.
       </div>
     </div>
     <div class="gallery-slide" data-idx="1">
       <img src="_static/lifecycle_demo.gif"
            alt="Real blocking lifecycle decomposition"/>
       <div class="caption">
         Real ERA5 blocking event (track 425) &mdash; animated lifecycle showing
         total PV on a cartopy map (left) and the five projected basis
         components (right) evolving from 13&thinsp;h pre-onset to 12&thinsp;h post-onset.
         The PV fields are weighted averages over the 400, 300, 250 and 200&thinsp;hPa levels.
       </div>
     </div>
     <div class="gallery-slide" data-idx="2">
       <img src="_static/z_lifecycle_demo.gif"
            alt="Geopotential-height lifecycle decomposition"/>
       <div class="caption">
         The same five-basis decomposition for the 500&thinsp;hPa geopotential
         height of track 425: height anomaly from the 1990&ndash;2020 hourly
         climatology (left) and the five coefficients and patterns (right).
         See notebook <code>03z_five_basis_projection_geopotential</code>.
       </div>
     </div>
     <div class="gallery-nav">
       <button onclick="pvtGallery(-1)">&larr; Prev</button>
       <button onclick="pvtGallery(1)">Next &rarr;</button>
     </div>
   </div>

   <script>
   (function(){
     var idx = 0, slides = document.querySelectorAll('#pvtend-gallery .gallery-slide'),
         counter = document.getElementById('gallery-counter');
     window.pvtGallery = function(d) {
       slides[idx].classList.remove('active');
       idx = (idx + d + slides.length) % slides.length;
       slides[idx].classList.add('active');
       counter.textContent = (idx+1) + ' / ' + slides.length;
     };
   })();
   </script>

Event catalogues
~~~~~~~~~~~~~~~~

Blocking and PRP-high events are identified as persistent anticyclonic anomalies
in 500 hPa geopotential height using
`TempestExtremes v2.1 <https://gmd.copernicus.org/articles/14/5023/2021/>`_
to track contiguous Z500 anomaly features that exceed a fixed threshold for
≥5 days, producing CSV catalogues with columns for event ID, centre lat/lon,
onset/peak/decay timestamps, and area.

**Sample catalogue (ERA5, 1990–2020 blocking):**
:download:`ERA5_TempestExtremes_z500_anticyclone_blocking.csv <_static/ERA5_TempestExtremes_z500_anticyclone_blocking.csv>`
(`view on GitHub <https://github.com/yanxingjianken/pvtend/blob/main/docs/_static/ERA5_TempestExtremes_z500_anticyclone_blocking.csv>`__)

Features
--------

- **PV tendency computation** — zonal advection, baroclinic counter propagation,
  vertical advection, and approximated diabatic heating terms.
- **QG omega solver** — Hoskins Q-vector formulation, solved in 3-D with the
  strongly implicit procedure (``log20``, default) or with the empirical
  scaling of Steinfeld and Pfahl (2019; ``sp19``).
- **Helmholtz decomposition** — spherical-harmonic backend (default,
  via ``pyspharm``) plus a legacy spherical-FFT solver, with a
  parity-mirror trick that lifts NH-only fields onto the global sphere
  for a near-zero harmonic residual.
- **Per-level piecewise PV inversion (PPVI)** — Wu/Davis nonlinear-balance
  inversion decomposing the balanced rotational-wind anomaly into the part
  induced by **each** pressure level's PV/θ anomaly (9 levels 1000→100 hPa;
  Bretherton boundary-θ at top/bottom). NPZ keys ``u/v_rot_anom_ppvi_{L}``;
  on by default in ``compute`` (``--with-ppvi``).
- **Moist/dry omega splitting** — decomposes vertical motion into moist and dry
  contributions.
- **Isentropic diagnostics** — PV-tendency analysis on isentropic surfaces.
- **Orthogonal basis decomposition** — projects a PV tendency onto five patterns
  made from the PV anomaly q′: q′ (intensification, β), ∂q′/∂x and ∂q′/∂y
  (propagation, αx and αy), ∂²q′/∂x∂y (shear deformation, γ₁) and
  ∂²q′/∂x² − ∂²q′/∂y² (strain deformation, γ₂).
- **Composite explorer** — ``plot_var`` for bootstrap-significant spatial maps
  with shared colorbars; ``plot_baroclinic_tilt`` for two-level v′ overlay.
- **RWB detection** — anticyclonic/cyclonic Rossby wave breaking classification.
- **Composite lifecycle** — multi-stage ensemble averaging with onset/peak/decay
  staging.
- **ω blowup detection** — post-hoc CSV scan flagging ERA5 timestamps
  whose 300 hPa absolute ω exceeds a fixed Pa s⁻¹ hard cutoff
  (canonical ±5 Pa/s); replaces the silent in-solver clip used in
  pvtend ≤ 2.9.
- **CLI pipeline** — end-to-end processing via ``pvtend-pipeline``.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   installation
   quickstart
   notebooks
   api

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
