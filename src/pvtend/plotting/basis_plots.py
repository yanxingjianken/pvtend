"""Plot the orthogonal basis fields, one panel per pattern.

The patterns are the PV anomaly q' (Φ₁), its two gradients (Φ₂, Φ₃), the two
deformation patterns (Φ₄, Φ₅) and, where the basis carries it, the Laplacian
(Φ₆). Geopotential contours can be drawn on top.
"""

from __future__ import annotations
import warnings
from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

_TITLES = (
    r"$\Phi_1$: PV anomaly $q'$",
    r"$\Phi_2$: $\partial q' / \partial x$",
    r"$\Phi_3$: $\partial q' / \partial y$",
    r"$\Phi_4$: $\partial^2 q' / \partial x \partial y$",
    r"$\Phi_5$: $\partial^2 q' / \partial x^2 - \partial^2 q' / \partial y^2$",
    r"$\Phi_6$: $\partial^2 q' / \partial x^2 + \partial^2 q' / \partial y^2$",
)


def _draw(fields, n_columns, x_rel, y_rel, geopotential, titles, cmap, figsize, suptitle) -> plt.Figure:
    """One map per field, each with its own symmetric colour range."""
    fig, axes = plt.subplots(2, n_columns, figsize=figsize, layout="compressed")
    for ax in axes.flat[len(fields):]:
        ax.set_axis_off()

    for ax, field, title in zip(axes.flat, fields, titles or _TITLES):
        vmax = np.nanmax(np.abs(field))
        if vmax < 1e-30:
            vmax = 1.0
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        im = ax.imshow(
            field, origin="lower", cmap=cmap, norm=norm,
            extent=[x_rel.min(), x_rel.max(), y_rel.min(), y_rel.max()],
            aspect="equal",
        )
        if geopotential is not None:
            ax.contour(
                x_rel, y_rel, geopotential,
                levels=12, colors="k", linewidths=0.6, alpha=0.5,
            )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Δlon (deg)")
        ax.set_ylabel("Δlat (deg)")
        plt.colorbar(im, ax=ax, pad=0.02)

    if suptitle:
        fig.suptitle(suptitle, fontsize=14)
    return fig


def plot_five_basis(
    phi_int: np.ndarray,
    phi_dx: np.ndarray,
    phi_dy: np.ndarray,
    phi_def: np.ndarray,
    phi_strain: np.ndarray,
    x_rel: np.ndarray,
    y_rel: np.ndarray,
    *,
    phi_lap: np.ndarray | None = None,
    geopotential: np.ndarray | None = None,
    titles: Sequence[str] | None = None,
    cmap: str = "coolwarm",
    figsize: tuple[float, float] = (18, 10),
    suptitle: str | None = None,
) -> plt.Figure:
    """Plot the five orthogonal basis fields in a 2×3 grid.

    Parameters:
        phi_int: Intensification basis (Φ₁).
        phi_dx: Zonal propagation basis (Φ₂).
        phi_dy: Meridional propagation basis (Φ₃).
        phi_def: First deformation basis (Φ₄, the cross derivative).
        phi_strain: Second deformation basis (Φ₅, the difference of the
            second derivatives).
        x_rel: 1D x-coordinates (relative degrees).
        y_rel: 1D y-coordinates (relative degrees).
        phi_lap: Optional Laplacian basis (Φ₆), drawn in the sixth panel.
        geopotential: Optional geopotential height for contour overlay.
        titles: Panel titles (default: mathematical notation).
        cmap: Colormap name.
        figsize: Figure size.
        suptitle: Super title for the figure.

    Returns:
        Matplotlib Figure.
    """
    fields = [phi_int, phi_dx, phi_dy, phi_def, phi_strain]
    if phi_lap is not None:
        fields.append(phi_lap)
    return _draw(fields, 3, x_rel, y_rel, geopotential, titles, cmap, figsize, suptitle)


def plot_four_basis(
    phi_int: np.ndarray,
    phi_dx: np.ndarray,
    phi_dy: np.ndarray,
    phi_def: np.ndarray,
    x_rel: np.ndarray,
    y_rel: np.ndarray,
    *,
    geopotential: np.ndarray | None = None,
    titles: Sequence[str] | None = None,
    cmap: str = "coolwarm",
    figsize: tuple[float, float] = (16, 12),
    suptitle: str | None = None,
) -> plt.Figure:
    """Plot Φ₁ to Φ₄ in a 2×2 grid, without the second deformation pattern Φ₅.

    .. deprecated:: 3.2
        Use :func:`plot_five_basis`, which shows both deformation patterns.

    The parameters are those of :func:`plot_five_basis`.
    """
    warnings.warn(
        "plot_four_basis leaves out the second deformation pattern; use plot_five_basis.",
        DeprecationWarning, stacklevel=2,
    )
    return _draw([phi_int, phi_dx, phi_dy, phi_def], 2, x_rel, y_rel, geopotential, titles, cmap, figsize, suptitle)


def plot_basis_with_contours(
    basis,  # OrthogonalBasisFields
    *,
    cmap: str = "coolwarm",
    figsize: tuple[float, float] = (18, 10),
    suptitle: str | None = None,
) -> plt.Figure:
    """Plot every pattern of an OrthogonalBasisFields object.

    Parameters:
        basis: OrthogonalBasisFields from decomposition.basis. The Laplacian
            is drawn only if the basis was built with it.
        cmap: Colormap.
        figsize: Figure size.
        suptitle: Super title.

    Returns:
        Matplotlib Figure.
    """
    return plot_five_basis(
        basis.phi_int, basis.phi_dx, basis.phi_dy, basis.phi_def, basis.phi_strain,
        basis.x_rel, basis.y_rel,
        phi_lap=basis.phi_lap if basis.n_bases == 6 else None,
        geopotential=basis.geopotential,
        cmap=cmap, figsize=figsize, suptitle=suptitle,
    )
