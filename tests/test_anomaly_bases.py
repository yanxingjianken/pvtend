"""The propagation and deformation bases are derivatives of the PV anomaly q'.

An anomaly that moves without changing shape has the tendency -c . grad q'; the
climatological PV gradient does not move with it. The bases therefore carry
grad q', and the drift comes back whatever the mean gradient is.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from pvtend import compute_orthogonal_basis, project_field
from pvtend.plotting.composite_explorer import plot_var

N, DX = 121, 50e3                      # points, m
GRID_DEG = DX / 111e3
RADIUS, AMPLITUDE = 600e3, 4e-6        # m, SI PV
CX, CY = 5.0, 1.0                      # m/s
MEAN_GRADIENT = 1.5e-12                # climatological dq/dy, SI PV per m
OPTIONS = dict(mask="< -2e-7", smoothing_deg=1.0, grid_spacing=GRID_DEG, include_lap=False)


def _ddx(f):
    return np.gradient(f, DX, axis=1)


def _ddy(f):
    return np.gradient(f, DX, axis=0)


@pytest.fixture(scope="module")
def anomaly():
    x = (np.arange(N) - N // 2) * DX
    X, Y = np.meshgrid(x, x)
    q = -AMPLITUDE * np.exp(-(X**2 + Y**2) / (2 * RADIUS**2))
    gx, gy = _ddx(q), _ddy(q)
    return dict(deg=x / 111e3, q=q, dx=gx, dy=gy, dx_dy=_ddy(gx), dx_dx=_ddx(gx), dy_dy=_ddy(gy),
                tendency=-(CX * gx + CY * gy))


def _coefficients(basis, tendency):
    return project_field(tendency, basis, apply_smoothing=True, smoothing_deg=1.0, grid_spacing=GRID_DEG)


@pytest.mark.filterwarnings("ignore:compute_orthogonal_basis")
def test_drift_is_recovered_from_the_anomaly_derivatives(anomaly):
    a = anomaly
    basis = compute_orthogonal_basis(
        a["q"], x_rel=a["deg"], y_rel=a["deg"], pv_anom_dx=a["dx"], pv_anom_dy=a["dy"],
        pv_anom_dx_dy=a["dx_dy"], pv_anom_dx_dx=a["dx_dx"], pv_anom_dy_dy=a["dy_dy"], **OPTIONS)
    c = _coefficients(basis, a["tendency"])
    assert c["ax"] == pytest.approx(CX, rel=0.02)
    assert c["ay"] == pytest.approx(CY, rel=0.02)
    assert abs(c["beta"]) < 1e-8


@pytest.mark.filterwarnings("ignore:compute_orthogonal_basis")
def test_a_mean_gradient_in_the_basis_would_shrink_the_meridional_drift(anomaly):
    a = anomaly
    basis = compute_orthogonal_basis(a["q"], a["dx"], a["dy"] + MEAN_GRADIENT, a["deg"], a["deg"], **OPTIONS)
    assert _coefficients(basis, a["tendency"])["ay"] < 0.9 * CY


@pytest.mark.filterwarnings("ignore:compute_orthogonal_basis")
def test_previous_keyword_names_give_the_same_basis_and_warn(anomaly):
    a = anomaly
    fields = {"dx": a["dx"], "dy": a["dy"], "dx_dy": a["dx_dy"], "dx_dx": a["dx_dx"], "dy_dy": a["dy_dy"]}

    def call(prefix):
        now = {f"{prefix}_{k}": v for k, v in fields.items()}
        before = {f"{prefix}_{k}_prev": 0.9 * v for k, v in fields.items()}
        return compute_orthogonal_basis(a["q"], x_rel=a["deg"], y_rel=a["deg"], pv_anom_prev=0.9 * a["q"],
                                        interp_alpha=0.75, **now, **before, **OPTIONS)

    with pytest.warns(DeprecationWarning, match="pv_dx_dy.*pv_anom_dx_dy"):
        old = call("pv")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        new = call("pv_anom")
    for name in ("phi_int", "phi_dx", "phi_dy", "phi_def", "phi_strain"):
        np.testing.assert_array_equal(getattr(old, name), getattr(new, name))


def test_a_gradient_given_under_both_names_is_refused(anomaly):
    a = anomaly
    with pytest.raises(TypeError, match="both pv_dx_dy and pv_anom_dx_dy"):
        compute_orthogonal_basis(a["q"], a["dx"], a["dy"], a["deg"], a["deg"],
                                 pv_dx_dy=a["dx_dy"], pv_anom_dx_dy=a["dx_dy"], **OPTIONS)


@pytest.mark.filterwarnings("ignore:compute_orthogonal_basis")
def test_plot_var_projects_on_the_anomaly_gradients_of_the_same_hour(anomaly, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    a = anomaly
    X, Y = np.meshgrid(a["deg"], a["deg"])
    folder = tmp_path / "peak" / "dh=+0"
    folder.mkdir(parents=True)
    for i in range(3):
        np.savez(folder / f"track_{i}_x.npz", X_rel=X, Y_rel=Y, levels=np.array([250.0]), pv_dt=a["tendency"],
                 pv_anom=a["q"], pv_anom_dx=a["dx"], pv_anom_dy=a["dy"],
                 pv_dx=a["dx"], pv_dy=a["dy"] + MEAN_GRADIENT)
    out = plot_var("pv_dt", data_root=str(tmp_path), stage="peak", projection=True, n_boot=20, smooth_deg=1.0,
                   grid_sp=GRID_DEG, use_sig_mask=False, mask="< -2e-7")
    assert out["ax"] == pytest.approx(CX, rel=0.02)
    assert out["ay"] == pytest.approx(CY, rel=0.02)


@pytest.mark.filterwarnings("ignore:compute_orthogonal_basis")
def test_a_row_at_the_pole_does_not_blow_up_the_second_derivatives():
    """A patch centred on 60 N that reaches +30 degrees has cos(lat) = 0 in its last row."""
    x, y = np.arange(-60, 60.1, 1.5), np.arange(-30, 30.1, 1.5)
    X, Y = np.meshgrid(x, y)
    gradient = 1e-12 * np.sin(X / 9) * np.cos(Y / 25)
    basis = compute_orthogonal_basis(-1e-6 * np.exp(-(X / 20) ** 2 - (Y / 9) ** 2), gradient, gradient, x, y,
                                     center_lat=60.0, include_lap=True)
    for field in (basis.phi_strain, basis.phi_lap):
        assert np.abs(field[-4:]).max() < 100 * np.abs(field[:-4]).max()
