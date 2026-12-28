"""Stretch axis of the deformation projection (pvtend.decomposition).

A circular Gaussian q' < 0 advected by a pure strain of axis phi: the
physical-unit coefficients satisfy gamma2 = -s sigma^2 cos 2phi and
gamma1 = -2 s sigma^2 sin 2phi, so the stretch axis
0.5 * atan2(-gamma1 / 2, -gamma2) equals phi, and so does the stretch axis
0.5 * Arg(Zdot) of the second moments of the full tendency.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from pvtend import compute_orthogonal_basis, project_field

NX = NY = 160
DX = 50e3                       # m
GRID_DEG = DX / 111e3
SIGMA = 600e3                   # m
Q0 = 4e-6                       # SI PV
STRAIN = 1e-5                   # s-1


def _grid():
    x = (np.arange(NX) - 0.5 * (NX - 1)) * DX
    X, Y = np.meshgrid(x, x)
    return x, X, Y


def _ddx(f):
    return (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2 * DX)


def _ddy(f):
    return (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / (2 * DX)


@pytest.mark.parametrize("phi_deg", [30.0, -60.0, 75.0])
def test_pure_strain_stretch_axis(phi_deg):
    x, X, Y = _grid()
    q = -Q0 * np.exp(-(X**2 + Y**2) / (2 * SIGMA**2))
    c, s2 = np.cos(2 * np.deg2rad(phi_deg)), np.sin(2 * np.deg2rad(phi_deg))
    u = STRAIN * (c * X + s2 * Y)
    v = STRAIN * (s2 * X - c * Y)
    gx, gy = _ddx(q), _ddy(q)
    q_t = -(u * gx + v * gy)

    deg = x / 111e3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        basis = compute_orthogonal_basis(
            q, gx, gy, deg, deg,
            pv_anom_dx_dy=_ddy(gx), pv_anom_dx_dx=_ddx(gx), pv_anom_dy_dy=_ddy(gy),
            mask="< -5e-8", apply_smoothing=True, smoothing_deg=3.0,
            grid_spacing=GRID_DEG, include_lap=False,
        )
    res = project_field(q_t, basis, apply_smoothing=True, smoothing_deg=3.0,
                        grid_spacing=GRID_DEG)
    g1, g2 = res["gamma1"], res["gamma2"]

    # closed form for physical-unit coefficients
    alpha_closed = 0.5 * np.degrees(np.arctan2(-g1 / 2, -g2))
    assert abs(((alpha_closed - phi_deg + 90) % 180) - 90) < 2.0
    # the coefficients themselves
    np.testing.assert_allclose(g2, -STRAIN * SIGMA**2 * c, atol=0.03 * STRAIN * SIGMA**2)
    np.testing.assert_allclose(g1, -2 * STRAIN * SIGMA**2 * s2, atol=0.06 * STRAIN * SIGMA**2)

    # second moments of the full tendency over q' < 0
    H = q < 0
    w = np.where(H, -q, 0.0)
    zc = (X - (w * X).sum() / w.sum()) + 1j * (Y - (w * Y).sum() / w.sum())
    zdot = -(np.where(H, q_t, 0.0) * zc**2).sum()
    alpha_moment = 0.5 * np.degrees(np.angle(zdot))
    assert abs(((alpha_moment - phi_deg + 90) % 180) - 90) < 1.0


def test_negative_gamma1_stretches_sw_ne():
    """q' < 0 and gamma1 < 0, gamma2 = 0: the DEF tendency deepens q' along SW-NE."""
    x, X, Y = _grid()
    q = -Q0 * np.exp(-(X**2 + Y**2) / (2 * SIGMA**2))
    gx, gy = _ddx(q), _ddy(q)
    phi4 = _ddy(gx)
    q_def = -(-1.0) * phi4                          # gamma1 = -1
    i = NX // 2 + 10
    assert phi4[i, i] < 0                           # Phi4 < 0 on the SW-NE diagonal
    assert q_def[i, i] < 0                          # deepens q' there
    assert q_def[i, NX - 1 - i] > 0                 # erodes q' along NW-SE
