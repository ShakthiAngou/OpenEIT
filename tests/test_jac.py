# Author: Shakthi Angou
#
# JAC Reconstruction Tests - Simulated and Real Spectra Data
#
# Purpose:
# Verify that JAC reconstructs simulated 32-electrode measurements
# and real 16-electrode Spectra measurements using Frame 0 as reference.
#
# Outputs:
# - tests/outputs/sim/jac_sim.npy, jac_sim.png
# - tests/outputs/real/jac_real.npy, jac_real.png

from pathlib import Path
import unittest

import matplotlib.pyplot as plt
import numpy as np

# Use the current implementation until it replaces the legacy jac.py.
from OpenEIT.reconstruction.jac import JacReconstruction

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "tests" / "outputs"
SIM_DATA_FILE = ROOT / "simdata.txt"
REAL_DATA_FILE = ROOT / "tests" / "data" / "real" / "rawdata_20261126_105948.txt"


def load_frames(path, prefix=None):
    with path.open() as file:
        frames = [
            np.fromstring(line.split(":", 1)[1].strip().rstrip(","), sep=",")
            for line in file
            if ":" in line and (prefix is None or line.startswith(prefix))
        ]
    return frames


def reconstruct_frames(n_el, frames, indices):
    jac = JacReconstruction(n_el)
    jac.eit_reconstruction(frames[0])  # Establish reference.

    images = []
    for index in indices:
        image = np.asarray(jac.eit_reconstruction(frames[index])).copy()
        if image.ndim != 1 or image.size != len(jac.pts):
            raise ValueError(f"Frame {index}: reconstructed values do not match mesh nodes")
        if not np.all(np.isfinite(image)):
            raise ValueError(f"Frame {index}: reconstruction contains invalid values")
        images.append(image)

    return jac, np.stack(images)


def save_simulated_plot(jac, image, output_dir):
    fig, ax = plt.subplots()
    plot = ax.tripcolor(
        jac.pts[:, 0], jac.pts[:, 1], jac.tri, image,
        shading="gouraud",  # Retain the original simulated-data look.
    )
    ax.set_aspect("equal")
    fig.colorbar(plot, ax=ax, label="Estimated conductivity change")
    ax.set_title("JAC Reconstruction - Simulated Data (Frame 2 vs. Frame 0)", pad=20)
    fig.savefig(output_dir / "jac_sim.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_real_plot(jac, images, output_dir):
    fig, axes = plt.subplots(7, 4, figsize=(16, 28))
    axes = axes.flatten()
    color_limit = np.max(np.abs(images))

    for index, image in enumerate(images, start=1):
        ax = axes[index - 1]
        plot = ax.tripcolor(
            jac.pts[:, 0], jac.pts[:, 1], jac.tri, image,
            shading="gouraud",
            vmin=-color_limit, vmax=color_limit, cmap="RdBu_r",
        )
        ax.set_title(f"Frame {index}")
        ax.set_aspect("equal")
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.tick_params(labelsize=8)

    for ax in axes[len(images):]:
        ax.axis("off")

    fig.colorbar(
        plot, ax=axes.tolist(), shrink=0.5,
        label="Relative conductivity change (arbitrary units)",
    )
    fig.text(
        0.45, 0.91,
        "JAC Reconstruction - Real Spectra Data (Frame 0 Reference)",
        ha="center", fontsize=18,
    )
    fig.savefig(output_dir / "jac_real.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


class TestJACReconstruction(unittest.TestCase):
    def test_simulated_reconstruction(self):
        frames = load_frames(SIM_DATA_FILE)
        self.assertGreaterEqual(len(frames), 3)
        self.assertTrue(all(len(frame) == 896 for frame in frames))

        jac, images = reconstruct_frames(32, frames, [2])
        output_dir = OUTPUT_DIR / "sim"
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "jac_sim.npy", images[0])
        save_simulated_plot(jac, images[0], output_dir)
        print("Simulated JAC reconstruction saved successfully.")

    def test_real_reconstruction(self):
        if not REAL_DATA_FILE.exists():
            self.skipTest("Local Spectra recording not available")

        frames = load_frames(REAL_DATA_FILE, prefix="magnitudes:")
        self.assertEqual(len(frames), 27)
        self.assertTrue(all(len(frame) == 192 for frame in frames))

        jac, images = reconstruct_frames(16, frames, range(1, 27))
        output_dir = OUTPUT_DIR / "real"
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "jac_real.npy", images)
        save_real_plot(jac, images, output_dir)
        print("Real Spectra JAC reconstruction saved successfully.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
