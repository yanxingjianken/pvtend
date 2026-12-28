"""The plots and the sample data show all five patterns, both deformation patterns among them."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from pvtend import compute_orthogonal_basis, ddt, ddx, ddy, load_idealized_pv, project_field
from pvtend.plotting import plot_basis_with_contours, plot_coefficient_curves, plot_five_basis, plot_four_basis
from pvtend.plotting.composite_explorer import plot_var

pytestmark = pytest.mark.filterwarnings("ignore:compute_orthogonal_basis")
FIVE = ("phi_int", "phi_dx", "phi_dy", "phi_def", "phi_strain")
DEG = np.arange(-20, 21) * 1.5


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _slanted_anomaly():
    X, Y = np.meshgrid(DEG, DEG)
    q = -4e-6 * np.exp(-(X**2 + 0.8 * X * Y + 2 * Y**2) / 100)
    gy, gx = np.gradient(q, 1.5 * 111e3)
    return X, Y, q, gx, gy


def _basis(**options):
    _, _, q, gx, gy = _slanted_anomaly()
    return compute_orthogonal_basis(q, gx, gy, DEG, DEG, **options)


def _pictures(fig):
    return [np.asarray(ax.images[0].get_array()) for ax in fig.axes if ax.images]


def test_basis_plot_shows_the_five_patterns():
    basis = _basis(include_lap=False)
    shown = _pictures(plot_basis_with_contours(basis))
    assert len(shown) == 5
    for picture, name in zip(shown, FIVE):
        np.testing.assert_array_equal(picture, getattr(basis, name))


def test_basis_plot_adds_the_laplacian_only_if_the_basis_has_it():
    basis = _basis(include_lap=True)
    shown = _pictures(plot_basis_with_contours(basis))
    assert len(shown) == 6
    np.testing.assert_array_equal(shown[-1], basis.phi_lap)


def test_four_pattern_plot_still_works_and_points_to_the_five():
    basis = _basis(include_lap=False)
    with pytest.warns(DeprecationWarning, match="plot_five_basis"):
        fig = plot_four_basis(basis.phi_int, basis.phi_dx, basis.phi_dy, basis.phi_def, DEG, DEG)
    assert len(_pictures(fig)) == 4


def test_five_pattern_plot_takes_plain_arrays_and_titles():
    basis = _basis(include_lap=False)
    fig = plot_five_basis(*(getattr(basis, name) for name in FIVE), DEG, DEG, titles=list("abcde"))
    assert [ax.get_title() for ax in fig.axes if ax.images] == list("abcde")


@pytest.mark.parametrize("include_lap, count", [(False, 5), (True, 6)])
def test_the_basis_counts_its_patterns(include_lap, count):
    assert _basis(include_lap=include_lap).n_bases == count


def test_five_patterns_are_the_default():
    basis = _basis()
    assert basis.n_bases == 5
    assert not basis.phi_lap.any()


def test_curves_of_five_coefficients_label_the_hours_under_every_column():
    names = ("beta", "ax", "ay", "gamma1", "gamma2")
    fig = plot_coefficient_curves(np.arange(3), {k: np.ones(3) for k in names})
    fig.canvas.draw()
    shown = [ax for ax in fig.axes if ax.get_visible()]
    assert len(shown) == 5
    assert "Six" not in fig._suptitle.get_text()
    for lowest in shown[2:]:
        assert lowest.get_xlabel()
        assert any(t.get_visible() and t.get_text() for t in lowest.get_xticklabels())


def _plot_var_of_a_moving_anomaly(tmp_path, monkeypatch, **options):
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    X, Y, q, gx, gy = _slanted_anomaly()
    spreading = 1e6 * sum(np.gradient(g, 1.5 * 111e3, axis=a) for g, a in ((gx, 1), (gy, 0)))
    folder = tmp_path / "peak" / "dh=+0"
    folder.mkdir(parents=True)
    for i in range(3):
        np.savez(folder / f"track_{i}_x.npz", X_rel=X, Y_rel=Y, levels=np.array([250.0]),
                 pv_dt=-5 * gx + spreading, pv_anom=q, pv_anom_dx=gx, pv_anom_dy=gy)
    return plot_var("pv_dt", data_root=str(tmp_path), stage="peak", projection=True, n_boot=20,
                    use_sig_mask=False, **options)


@pytest.mark.parametrize("include_lap", [False, True])
def test_plot_var_draws_both_deformation_parts(tmp_path, monkeypatch, include_lap):
    out = _plot_var_of_a_moving_anomaly(tmp_path, monkeypatch, include_lap=include_lap)
    titles = [ax.get_title() for ax in plt.gcf().axes]
    text = " ".join(t.get_text() for t in plt.gcf().findobj(matplotlib.text.Text))
    for name in ("INT", "PRP", "DEF₁", "DEF₂", "Residual"):
        assert sum(t.startswith(name) for t in titles) == 1, name
    assert any(t.startswith("LAP") for t in titles) is include_lap
    assert ("σ=" in text) is include_lap
    assert any(t.startswith("Sum") for t in titles) is not include_lap
    assert out["sigma"] > 0 if include_lap else out["sigma"] == 0


def test_plot_var_titles_carry_the_signs_of_the_parts(tmp_path, monkeypatch):
    _plot_var_of_a_moving_anomaly(tmp_path, monkeypatch, include_lap=False)
    titles = [ax.get_title() for ax in plt.gcf().axes]
    for title in ("INT (β·Φ₁)", "PRP (−αx·Φ₂ − αy·Φ₃)", "DEF₁ (−γ₁·Φ₄)", "DEF₂ (−γ₂·Φ₅)"):
        assert title in titles, titles


@pytest.mark.filterwarnings("error:This figure includes Axes")
def test_plot_var_coefficients_do_not_lie_on_a_panel(tmp_path, monkeypatch):
    _plot_var_of_a_moving_anomaly(tmp_path, monkeypatch, include_lap=False)
    fig = plt.gcf()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    line = next(t for t in fig.findobj(matplotlib.text.Text) if "β=" in t.get_text())
    box = line.get_window_extent(renderer)
    assert not [ax.get_title() for ax in fig.axes if box.overlaps(ax.get_tightbbox(renderer))]


def test_sample_data_hold_both_deformations_and_give_them_back():
    d = load_idealized_pv()
    q, dx, dy, dt = d["q1"], d["dx_arr"], float(d["dy_m"]), float(d["dt"])
    gx, gy = ddx(q, dx, periodic=False), ddy(q, dy)
    smoothing = dict(smoothing_deg=1.0, grid_spacing=float(d["grid_spacing_deg"]))
    basis = compute_orthogonal_basis(
        q, gx, gy, d["x_deg"], d["y_deg"], pv_anom_dx_dy=ddy(gx, dy),
        pv_anom_dx_dx=ddx(gx, dx, periodic=False), pv_anom_dy_dy=ddy(gy, dy), include_lap=False, **smoothing)
    tendency = ddt(np.stack([d["q0"], q, d["q2"]]), dt)[1]
    found = project_field(tendency, basis, apply_smoothing=True, **smoothing)
    for name in ("beta", "ax", "ay", "gamma1", "gamma2"):
        truth = float(d[f"{name}_true"])
        assert abs(truth) > 0, name
        assert found[name] == pytest.approx(truth, rel=0.03), name
    assert -3e-6 < q.min() < -1e-6          # SI units, i.e. about -2 PVU


@pytest.mark.filterwarnings("ignore")
def test_plot_var_projects_onto_five_patterns_by_default(tmp_path, monkeypatch):
    assert _plot_var_of_a_moving_anomaly(tmp_path, monkeypatch)["sigma"] == 0
