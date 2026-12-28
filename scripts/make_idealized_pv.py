"""Write the sample data of :func:`pvtend.load_idealized_pv`.

A Gaussian PV anomaly obeys

    dq/dt = beta q - ax q_x - ay q_y - gamma1 q_xy - gamma2 (q_xx - q_yy)

with constant coefficients. It stays a Gaussian: its centre moves with (ax, ay),
its amplitude grows with beta and its covariance matrix is

    C(t) = [[L^2 - 2 gamma2 t,  -gamma1 t       ],
            [-gamma1 t,          L^2 + 2 gamma2 t]].

The three snapshots are this exact solution at t = -1, 0 and +1 time-step, so the
coefficients stored with them are the true ones. In the middle one the anomaly is
circular: its five patterns are then orthogonal from the start, and a projection
returns the true coefficients.

Usage:
    python scripts/make_idealized_pv.py
"""
from pathlib import Path

import numpy as np

from pvtend import ddx, ddy

AMPLITUDE = -2e-6                     # SI PV units, i.e. -2 PVU
RADIUS = 600e3                        # m, standard deviation L of the Gaussian
TRUE = dict(beta_true=1.0e-5,         # 1/s
            ax_true=15.0,             # m/s
            ay_true=-8.0,             # m/s
            gamma1_true=9.0e6,        # m^2/s
            gamma2_true=-6.0e6)       # m^2/s
NX, NY, SPACING = 121, 101, 60e3      # points, points, m
DT = 1800.0                           # s
KM_PER_DEG = 111.0
OUT = Path(__file__).resolve().parents[1] / "src/pvtend/data/idealized_pv.npz"


def anomaly(t: float, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """PV anomaly at time ``t`` [s], circular and at the origin at t = 0, at ``X``, ``Y`` [m]."""
    x, y = X - TRUE["ax_true"] * t, Y - TRUE["ay_true"] * t
    cxx = RADIUS**2 - 2 * TRUE["gamma2_true"] * t
    cyy = RADIUS**2 + 2 * TRUE["gamma2_true"] * t
    cxy = -TRUE["gamma1_true"] * t
    det = cxx * cyy - cxy**2
    exponent = (cyy * x**2 - 2 * cxy * x * y + cxx * y**2) / (2 * det)
    return AMPLITUDE * np.exp(TRUE["beta_true"] * t) * RADIUS**2 / np.sqrt(det) * np.exp(-exponent)


def main() -> None:
    x = (np.arange(NX) - NX // 2) * SPACING
    y = (np.arange(NY) - NY // 2) * SPACING
    q0, q1, q2 = (anomaly(n * DT, *np.meshgrid(x, y)) for n in (-1, 0, 1))
    dx_arr = np.full(NY, SPACING)
    np.savez_compressed(
        OUT, q0=q0, q1=q1, q2=q2,
        gx1=ddx(q1, dx_arr, periodic=False), gy1=ddy(q1, SPACING),
        x_km=x / 1e3, y_km=y / 1e3,
        x_deg=x / 1e3 / KM_PER_DEG, y_deg=y / 1e3 / KM_PER_DEG,
        dx_arr=dx_arr, dx_m=SPACING, dy_m=SPACING, dt=DT,
        grid_spacing_deg=SPACING / 1e3 / KM_PER_DEG,
        sigma_km=RADIUS / 1e3, amp=AMPLITUDE, **TRUE,
    )
    print(f"{OUT.name}: {OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
