"""Bundled sample data for pvtend quickstart and testing.

Provides :func:`load_idealized_pv` to load a synthetic Gaussian PV anomaly
that moves, intensifies and is deformed by both deformation patterns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

_DATA_DIR = Path(__file__).parent


def load_idealized_pv() -> Dict[str, np.ndarray]:
    """Load the idealized Gaussian PV evolution sample data.

    Three snapshots, half an hour apart, of a negative PV anomaly on a 101×121
    f-plane grid with 60 km spacing. The anomaly moves, intensifies and is deformed by both
    deformation patterns at once. The snapshots are the exact solution of

        ∂q/∂t = β q − αx ∂q/∂x − αy ∂q/∂y − γ₁ ∂²q/∂x∂y − γ₂ (∂²q/∂x² − ∂²q/∂y²)

    and the five coefficients are stored with them, so a decomposition can be
    compared with the truth. In the middle snapshot ``q1`` the anomaly is
    circular and lies at the grid centre (``scripts/make_idealized_pv.py``
    writes the file).

    Returns:
        Dict with keys:
            - ``q0``, ``q1``, ``q2``: PV anomaly at t = 0, 1 and 2 time-steps,
              shape (101, 121), SI units (K m² kg⁻¹ s⁻¹; 1 PVU = 10⁻⁶ of these)
            - ``beta_true`` [s⁻¹], ``ax_true``, ``ay_true`` [m s⁻¹],
              ``gamma1_true``, ``gamma2_true`` [m² s⁻¹]: the true coefficients
            - ``x_km``, ``y_km``: coordinate vectors in km
            - ``x_deg``, ``y_deg``: coordinate vectors in degrees
            - ``dx_arr``: zonal grid spacing per latitude row [m]
            - ``dx_m``, ``dy_m``: scalar grid spacings [m]
            - ``dt``: time-step [s]
            - ``grid_spacing_deg``: grid spacing in degrees
            - ``gx1``, ``gy1``: gradient of ``q1``
            - ``amp``, ``sigma_km``: amplitude and radius (standard deviation) of ``q1``

    Example:
        >>> from pvtend.data import load_idealized_pv
        >>> d = load_idealized_pv()
        >>> d['q0'].shape
        (101, 121)
    """
    path = _DATA_DIR / "idealized_pv.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Sample data not found at {path}.  "
            "Please reinstall pvtend."
        )
    npz = np.load(path, allow_pickle=False)
    return {k: npz[k] for k in npz.files}
