
# Author: Shakthi Angou
#
# Legacy vs. Current JAC Reconstruction Validation
#
# Purpose:
# Compare reconstructed conductivity changes on a common spatial grid,
# accounting for different mesh node counts and locations.
# Validate numerical consistency using regression thresholds.
#
# Outputs:
# - jac_comparison_metrics.csv
# - jac_sim_comparison.png
# - jac_real_comparison.png

from pathlib import Path
import csv

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

from OpenEIT.reconstruction.jac_legacy import JacReconstruction as LegacyJAC
from OpenEIT.reconstruction.jac import JacReconstruction as CurrentJAC

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "tests/comparison_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Provisional regression tolerances based on validated migration results.
MIN_CORRELATION = 0.99
MAX_NRMSE = 0.10


def load_frames(path, prefix=None):
    """Read comma-separated measurement frames from OpenEIT data files."""
    with open(path) as f:
        return [
            np.fromstring(
                line.split(":", 1)[1].strip().rstrip(","), sep=","
            )
            for line in f
            if ":" in line and (prefix is None or line.startswith(prefix))
        ]


def reconstruct(solver_class, n_el, frames, target_indices):
    """Return the solver mesh and reference-relative reconstructed images."""
    jac = solver_class(n_el)
    jac.eit_reconstruction(frames[0])  # Frame 0 is the shared reference.

    images = []
    for index in target_indices:
        image = np.asarray(jac.eit_reconstruction(frames[index])).copy()
        if image.size != len(jac.pts):
            raise ValueError("Reconstruction size does not match mesh nodes")
        if not np.all(np.isfinite(image)):
            raise ValueError("Non-finite reconstruction values")
        images.append(image)

    return jac, np.stack(images)


def interpolate(jac, image, grid_x, grid_y):
    """Evaluate a mesh reconstruction at shared 2D coordinates."""
    triangles = mtri.Triangulation(jac.pts[:, 0], jac.pts[:, 1], jac.tri)
    interpolator = mtri.LinearTriInterpolator(triangles, image)
    return interpolator(grid_x, grid_y).filled(np.nan)


def calculate_metrics(legacy, current):
    """Compare only grid points covered by both reconstructions."""
    valid = np.isfinite(legacy) & np.isfinite(current)
    a = legacy[valid]
    b = current[valid]
    if a.size < 3:
        raise ValueError("Insufficient overlapping grid points")

    rmse = np.sqrt(np.mean((b - a) ** 2))
    legacy_rms = np.sqrt(np.mean(a ** 2))
    nrmse = rmse / legacy_rms if legacy_rms > 0 else np.nan
    correlation = (
        np.corrcoef(a, b)[0, 1]
        if np.std(a) > 0 and np.std(b) > 0
        else np.nan
    )
    return {
        "correlation": correlation,
        "rmse": rmse,
        "nrmse": nrmse,
        "grid_points": a.size,
    }


def validate_metrics(name, frame_index, metrics):
    """Enforce per-frame numerical regression thresholds."""
    correlation = metrics["correlation"]
    nrmse = metrics["nrmse"]

    assert np.isfinite(correlation), (
        f"{name} Frame {frame_index}: correlation is not finite"
    )
    assert np.isfinite(nrmse), (
        f"{name} Frame {frame_index}: NRMSE is not finite"
    )

    assert correlation >= MIN_CORRELATION, (
        f"{name} Frame {frame_index}: "
        f"correlation {correlation:.4f} below {MIN_CORRELATION:.4f}"
    )
    assert nrmse <= MAX_NRMSE, (
        f"{name} Frame {frame_index}: "
        f"NRMSE {nrmse:.2%} exceeds {MAX_NRMSE:.2%}"
    )


def save_comparison(legacy, current, grid, title, filename):
    """Create matched spatial images on one symmetric color scale."""
    valid = np.isfinite(legacy) & np.isfinite(current)
    a = np.where(valid, legacy, np.nan)
    b = np.where(valid, current, np.nan)
    limit = np.nanmax(np.abs(np.stack([a, b])))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, data, label in zip(
        axes, (a, b), ("Legacy JAC", "Current JAC")
    ):
        plot = ax.imshow(
            data,
            extent=(grid.min(), grid.max(), grid.min(), grid.max()),
            origin="lower",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )
        ax.set_title(label)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.colorbar(
        plot,
        ax=axes.tolist(),
        shrink=0.75,
        label="Relative conductivity change (arbitrary units)",
    )
    fig.suptitle(title)
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)


def compare_dataset(name, n_el, frames, target_indices, results):
    legacy_jac, legacy_images = reconstruct(
        LegacyJAC, n_el, frames, target_indices
    )
    current_jac, current_images = reconstruct(
        CurrentJAC, n_el, frames, target_indices
    )

    grid = np.linspace(-0.95, 0.95, 101)
    grid_x, grid_y = np.meshgrid(grid, grid)
    inside_circle = grid_x ** 2 + grid_y ** 2 <= 0.95 ** 2

    for i, frame_index in enumerate(target_indices):
        legacy = interpolate(legacy_jac, legacy_images[i], grid_x, grid_y)
        current = interpolate(current_jac, current_images[i], grid_x, grid_y)
        legacy[~inside_circle] = np.nan
        current[~inside_circle] = np.nan

        metrics = calculate_metrics(legacy, current)
        results.append({"dataset": name, "frame": frame_index, **metrics})

        print(
            f"{name} Frame {frame_index}: "
            f"Correlation={metrics['correlation']:.4f}, "
            f"RMSE={metrics['rmse']:.6f}, "
            f"NRMSE={metrics['nrmse']:.2%}"
        )

        # Fail immediately if this frame violates regression thresholds.
        validate_metrics(name, frame_index, metrics)

        if i == (len(target_indices) - 1) // 2:
            save_comparison(
                legacy,
                current,
                grid,
                f"{name.title()} JAC - Frame {frame_index} vs. Frame 0",
                f"jac_{name}_comparison.png",
            )


def main():
    results = []

    sim_frames = load_frames(ROOT / "simdata.txt")
    assert len(sim_frames[0]) == 896, "Expected 896 simulated measurements"
    compare_dataset("sim", 32, sim_frames, [2], results)

    real_data = ROOT / "tests/data/real/rawdata_20261126_105948.txt"
    if real_data.exists():
        real_frames = load_frames(real_data, prefix="magnitudes:")
        assert len(real_frames) == 27, "Expected 27 real measurement frames"
        assert all(len(frame) == 192 for frame in real_frames), (
            "Expected 192 measurements per real frame"
        )
        compare_dataset("real", 16, real_frames, list(range(1, 27)), results)
    else:
        print(f"Skipping real Spectra comparison: {real_data} not found")

    with open(OUTPUT_DIR / "jac_comparison_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset", "frame", "correlation", "rmse", "nrmse", "grid_points"
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nJAC comparison regression checks passed.")


if __name__ == "__main__":
    main()
