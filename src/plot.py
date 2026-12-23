"""Generic plotting from already evaluated scattered points."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def retain_component_grid(path, obsolete_components=()):
    """Retain the native subplot grid and remove old split copies for this run."""
    path = Path(path)
    for name in obsolete_components:
        path.with_name(f'{name}_{path.stem}.png').unlink(missing_ok=True)
    return [str(path.resolve())]

def scatter_field(points, values, path, title=None, cmap="coolwarm", size=8):
    x = np.asarray(points); y = np.asarray(values)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d") if x.shape[1] == 3 else fig.add_subplot(111)
    if x.shape[1] == 3:
        sc = ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=y.reshape(-1), s=size, cmap=cmap)
    else:
        sc = ax.scatter(x[:, 0], x[:, 1], c=y.reshape(-1), s=size, cmap=cmap)
    fig.colorbar(sc, ax=ax)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)

def scatter_exact_error(points, numerical, exact, path, title=None):
    scatter_field(points, np.asarray(numerical) - np.asarray(exact), path, title=title or "absolute error")

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_component_triptych(
    exact_fields: dict,
    numerical_fields: dict,
    component_names,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    mask: np.ndarray,
    path,
    cmap: str = 'coolwarm',
    suptitle: str | None = None,
    outline=None,
):
    """Save a figure with one row per component and columns: exact, numerical, abs error."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(component_names)
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 3.6 * len(names)), constrained_layout=True)
    if len(names) == 1:
        axes = np.asarray([axes])
    for i, name in enumerate(names):
        exact = np.array(exact_fields[name], dtype=float)
        num = np.array(numerical_fields[name], dtype=float)
        err = np.abs(num - exact)
        exact = np.where(mask, exact, np.nan)
        num = np.where(mask, num, np.nan)
        err = np.where(mask, err, np.nan)
        vmax = max(np.nanmax(np.abs(exact)), np.nanmax(np.abs(num)), 1.0e-12)
        emax = max(np.nanmax(err), 1.0e-12)
        panels = [
            (exact, 'Exact', -vmax, vmax),
            (num, 'Numerical', -vmax, vmax),
            (err, 'Absolute Error', 0.0, emax),
        ]
        for j, (field, title, vmin, vmax_) in enumerate(panels):
            ax = axes[i, j]
            im = ax.imshow(
                field,
                extent=[float(x_grid.min()), float(x_grid.max()), float(y_grid.min()), float(y_grid.max())],
                origin='lower',
                cmap=cmap,
                vmin=vmin,
                vmax=vmax_,
                interpolation='nearest',
                aspect='equal',
            )
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            if outline is not None:
                outline(ax)
            plt.colorbar(im, ax=ax, shrink=0.86)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return retain_component_grid(path, names)



