"""Time series and lifecycle plots of decomposition coefficients.

Plots β(t), αx(t), αy(t), γ₁(t), γ₂(t) and, if given, σ(t) for onset/peak/decay stages.
"""

from __future__ import annotations
from typing import Dict, Sequence

import numpy as np
import matplotlib.pyplot as plt

_KEYS = ("beta", "ax", "ay", "gamma1", "gamma2", "sigma")


def _label_hours(axes: np.ndarray, xlabel: str) -> None:
    """Label the hours under the lowest visible panel of each column."""
    for column in axes.T:
        for ax in column[::-1]:
            if ax.get_visible():
                ax.set_xlabel(xlabel, fontsize=10)
                ax.tick_params(labelbottom=True)
                break


def plot_coefficient_curves(
    dh_values: np.ndarray,
    coefficients: Dict[str, np.ndarray],
    *,
    labels: Dict[str, str] | None = None,
    colors: Dict[str, str] | None = None,
    title: str = "Decomposition Coefficients",
    figsize: tuple[float, float] = (16, 10),
    xlabel: str = "Hours relative to event",
    zero_line: bool = True,
) -> plt.Figure:
    """Plot coefficient time series in a 2×3 panel.

    Parameters:
        dh_values: Hour offsets (x-axis).
        coefficients: Dict with keys 'beta', 'ax', 'ay', 'gamma1',
            'gamma2' and optionally 'sigma', each an array of length
            len(dh_values). A missing one leaves its panel empty.
        labels: Custom axis labels for each coefficient.
        colors: Custom colors for each coefficient.
        title: Figure title.
        figsize: Figure size.
        xlabel: X-axis label.
        zero_line: Draw horizontal line at y=0.

    Returns:
        Matplotlib Figure.
    """
    default_labels = {
        "beta": r"$\beta$ (intensification) [s$^{-1}$]",
        "ax": r"$\alpha_x$ (zonal propagation) [m/s]",
        "ay": r"$\alpha_y$ (meridional propagation) [m/s]",
        "gamma1": r"$\gamma_1$ ($\partial^2/\partial x\partial y$ deformation) [m$^2$/s]",
        "gamma2": r"$\gamma_2$ ($\partial^2/\partial x^2-\partial^2/\partial y^2$ deformation) [m$^2$/s]",
        "sigma": r"$\sigma$ (Laplacian diffusion) [m$^2$/s]",
    }
    default_colors = {
        "beta": "C0",
        "ax": "C1",
        "ay": "C2",
        "gamma1": "C3",
        "gamma2": "C4",
        "sigma": "C5",
    }
    labels = labels or default_labels
    colors = colors or default_colors

    fig, axes = plt.subplots(2, 3, figsize=figsize, sharex=True)

    for ax, key in zip(axes.flat, _KEYS):
        if key not in coefficients:
            ax.set_visible(False)
            continue
        vals = np.asarray(coefficients[key])
        ax.plot(dh_values, vals, "o-", color=colors.get(key, "k"),
                lw=1.5, markersize=4)
        ax.set_ylabel(labels.get(key, key), fontsize=10)
        if zero_line:
            ax.axhline(0, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax.axvline(0, color="gray", ls=":", lw=0.6, alpha=0.4)
        ax.grid(True, alpha=0.3)

    _label_hours(axes, xlabel)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return fig


def plot_multi_variant_curves(
    dh_values: np.ndarray,
    variant_coefficients: Dict[str, Dict[str, np.ndarray]],
    *,
    title: str = "Coefficient Comparison",
    figsize: tuple[float, float] = (14, 10),
) -> plt.Figure:
    """Compare coefficient curves across RWB variants.

    Parameters:
        dh_values: Hour offsets.
        variant_coefficients: Dict of variant_name → coefficient dict.
        title: Figure title.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize, sharex=True)
    ylabels = [r"$\beta$", r"$\alpha_x$", r"$\alpha_y$",
               r"$\gamma_1$", r"$\gamma_2$", r"$\sigma$"]

    for ax, key, ylabel in zip(axes.flat, _KEYS, ylabels):
        if not any(key in coeffs for coeffs in variant_coefficients.values()):
            ax.set_visible(False)
            continue
        for vname, coeffs in variant_coefficients.items():
            if key in coeffs:
                ax.plot(dh_values, coeffs[key], "o-", label=vname,
                        markersize=3, lw=1.2)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.axhline(0, color="gray", ls="--", lw=0.6)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    _label_hours(axes, "Hours relative to event")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return fig
