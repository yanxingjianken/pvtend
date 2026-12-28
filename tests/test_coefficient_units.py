"""The plots name the unit that project_field returns: m^2 s^-1 for the second-derivative bases."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from pvtend.plotting import plot_coefficient_curves
from pvtend.plotting.composite_explorer import plot_var


def test_coefficient_curves():
    names = ("beta", "ax", "ay", "gamma1", "gamma2", "sigma")
    fig = plot_coefficient_curves(np.arange(3), {k: np.ones(3) for k in names})
    units = [ax.get_ylabel().rsplit("[", 1)[1].rstrip("]") for ax in fig.axes]
    plt.close(fig)
    assert units == ["s$^{-1}$", "m/s", "m/s"] + ["m$^2$/s"] * 3


@pytest.mark.filterwarnings("ignore:This figure includes Axes")
def test_composite_explorer(tmp_path, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    deg = np.arange(-20, 21) * 1.5
    X, Y = np.meshgrid(deg, deg)
    q = -4e-6 * np.exp(-(X**2 + Y**2) / 100)
    gy, gx = np.gradient(q, 1.5 * 111e3)
    folder = tmp_path / "peak" / "dh=+0"
    folder.mkdir(parents=True)
    for i in range(3):
        np.savez(folder / f"track_{i}_x.npz", X_rel=X, Y_rel=Y, levels=np.array([250.0]),
                 pv_dt=-5 * gx, pv_anom=q, pv_anom_dx=gx, pv_anom_dy=gy)
    plot_var("pv_dt", data_root=str(tmp_path), stage="peak", projection=True, n_boot=20, use_sig_mask=False,
             include_lap=True)
    text = " ".join(t.get_text() for t in plt.gcf().findobj(matplotlib.text.Text))
    plt.close("all")
    assert "σ=" in text and " m²/s" in text and "km²/s" not in text
