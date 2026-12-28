"""Draw the still pictures of the documentation from the bundled sample data.

- ``quickstart_derivatives.png`` and ``quickstart_decomposition.png`` are the two
  figures of ``docs/quickstart.rst``, made by running the code printed there.
- ``five_patterns.png`` shows the five patterns made from the sample anomaly.
- ``reconstruction_demo.png`` shows the tendency of the sample anomaly, its five
  parts and what is left over.

Usage:
    python scripts/make_docs_figures.py
"""
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOCS = Path(__file__).resolve().parents[1] / "docs"
STATIC = DOCS / "_static"
PVU_PER_HOUR = 1e6 * 3600.0


def run_quickstart(names: tuple[str, ...]) -> dict:
    """Run one Python block of the quickstart per name, save its figure, return the variables."""
    text = (DOCS / "quickstart.rst").read_text()
    blocks = re.findall(r"\.\. code-block:: python\n\n((?:   .*\n|\n)+)", text)
    variables: dict = {}
    for name, block in zip(names, blocks):
        exec(compile(textwrap.dedent(block), f"quickstart.rst ({name})", "exec"), variables)
        plt.gcf().savefig(STATIC / f"{name}.png", dpi=110)
        plt.close("all")
    return variables


def five_patterns(v: dict) -> None:
    """The anomaly and the four patterns made of its derivatives, each on its own scale."""
    panels = [
        (r"1.  $q'$", v["q"]),
        (r"2.  $\partial q'/\partial x$", v["q_x"]),
        (r"3.  $\partial q'/\partial y$", v["q_y"]),
        (r"4.  $\partial^2 q'/\partial x\,\partial y$", v["q_xy"]),
        (r"5.  $\partial^2 q'/\partial x^2 - \partial^2 q'/\partial y^2$", v["q_xx"] - v["q_yy"]),
    ]
    levels = np.linspace(-1.05, 1.05, 22)         # the band around zero stays white
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.1), layout="constrained")
    for ax, (title, field) in zip(axes, panels):
        ax.contourf(v["x_km"], v["y_km"], field / np.abs(field).max(), levels, cmap="RdBu_r")
        ax.set(xlim=(-2000, 2000), ylim=(-2000, 2000), xticks=[], yticks=[], aspect="equal")
        ax.set_title(title, fontsize=15)
    fig.savefig(STATIC / "five_patterns.png", dpi=110)
    plt.close(fig)


def reconstruction_demo(v: dict) -> None:
    """The tendency, the sum of the five parts and the rest (top); the five parts (bottom)."""
    result, basis, true = v["result"], v["basis"], v["d"]
    parts = [
        (r"Intensification  $\beta\,\Phi_1$", "beta", result["beta_raw"] * basis.phi_int, r"$\beta$", 1e-5, r"$10^{-5}$ s$^{-1}$"),
        (r"Eastward movement  $-\alpha_x\,\Phi_2$", "ax", -result["ax_raw"] * basis.phi_dx, r"$\alpha_x$", 1, r"m s$^{-1}$"),
        (r"Northward movement  $-\alpha_y\,\Phi_3$", "ay", -result["ay_raw"] * basis.phi_dy, r"$\alpha_y$", 1, r"m s$^{-1}$"),
        (r"Shear  $-\gamma_1\,\Phi_4$", "gamma1", -result["gamma1_raw"] * basis.phi_def, r"$\gamma_1$", 1e6, r"$10^6$ m$^2$ s$^{-1}$"),
        (r"Strain  $-\gamma_2\,\Phi_5$", "gamma2", -result["gamma2_raw"] * basis.phi_strain, r"$\gamma_2$", 1e6, r"$10^6$ m$^2$ s$^{-1}$"),
    ]
    tendency = np.where(basis.mask, result["recon"] + result["resid"], np.nan)
    top = [
        (r"Tendency  $\partial q'/\partial t$", tendency),
        ("Sum of the five parts", np.where(basis.mask, result["recon"], np.nan)),
        ("Residual", result["resid"]),
    ]

    x, y = v["x_km"] / 1e3, v["y_km"] / 1e3
    levels = np.arange(-0.21, 0.22, 0.02)      # the band around zero stays white
    fig = plt.figure(figsize=(15, 8.2), layout="constrained")
    upper, lower = fig.subfigures(2, 1, height_ratios=[1.25, 1])

    def draw(ax, field):
        filled = ax.contourf(x, y, field * PVU_PER_HOUR, levels, cmap="RdBu_r", extend="both")
        ax.contour(x, y, v["q"] * 1e6, [-1.5, -1.0, -0.5], colors="0.35", linewidths=0.7, linestyles="-")
        ax.set(xlim=(-2, 2), ylim=(-2, 2), xticks=[-2, 0, 2], yticks=[-2, 0, 2], aspect="equal")
        ax.tick_params(labelsize=9)
        return filled

    axes = upper.subplots(1, 3)
    for ax, (title, field) in zip(axes, top):
        filled = draw(ax, field)
        ax.set_title(title, fontsize=13)
    axes[0].set_ylabel("1000 km")
    upper.colorbar(filled, ax=axes, label="PVU per hour", ticks=[-0.2, -0.1, 0, 0.1, 0.2], shrink=0.9)

    axes = lower.subplots(1, 5)
    for ax, (title, key, field, symbol, scale, unit) in zip(axes, parts):
        draw(ax, field)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(f"{symbol} = {result[key] / scale:.2f}  (true {float(true[key + '_true']) / scale:.2f})\n{unit}", fontsize=11)
    axes[0].set_ylabel("1000 km")
    fig.suptitle(r"Decomposition of the tendency of a PV anomaly $q'$ (contours) into five patterns", fontsize=15)
    fig.savefig(STATIC / "reconstruction_demo.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    variables = run_quickstart(("quickstart_derivatives", "quickstart_decomposition"))
    five_patterns(variables)
    reconstruction_demo(variables)
