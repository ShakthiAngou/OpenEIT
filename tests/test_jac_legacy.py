# Author: Shakthi Angou
#
# Legacy JAC Reconstruction Tests - Simulated and Real Spectra Data
#
# Purpose:
# Preserve reproducible legacy JAC reconstructions for migration validation.
# Frame 0 is the reference in both tests.
#
# Inputs:
# - simdata.txt: simulated 32-electrode measurements (Frame 2 vs. Frame 0)
# - tests/data/real/rawdata_20261126_105948.txt: real 16-electrode
#   Spectra measurements (Frames 1-26 vs. Frame 0)
#
# Outputs (tests/legacy_outputs/):
# - jac_sim_legacy.npy / jac_sim_legacy.png
# - jac_real_legacy.npy / jac_real_legacy.png

from pathlib import Path
import unittest

import matplotlib.pyplot as plt
import numpy as np

from OpenEIT.reconstruction.jac_legacy import JacReconstruction

ROOT = Path(__file__).resolve().parents[1]
SIM_DATA = ROOT / "simdata.txt"
REAL_DATA = ROOT / "tests/data/real/rawdata_20261126_105948.txt"
OUTPUT_DIR = ROOT / "tests/legacy_outputs"


def load_frames(path, prefix=None):
    with path.open() as f:
        return [
            np.fromstring(line.split(":", 1)[1].strip().rstrip(","), sep=",")
            for line in f
            if ":" in line and (prefix is None or line.startswith(prefix))
        ]


def reconstruct_frames(n_el, frames, target_indices):
    jac = JacReconstruction(n_el)
    jac.eit_reconstruction(frames[0])

    images = []
    for index in target_indices:
        image = np.asarray(jac.eit_reconstruction(frames[index])).copy()
        if image.size == 0 or not np.all(np.isfinite(image)):
            raise ValueError(f"Invalid JAC reconstruction at Frame {index}")
        images.append(image)

    return jac, np.stack(images)


class TestLegacyJACReconstruction(unittest.TestCase):
    def test_simulated_reconstruction(self):
        self.assertTrue(SIM_DATA.exists(), f"Missing data: {SIM_DATA}")
        frames = load_frames(SIM_DATA)
        self.assertGreaterEqual(len(frames), 3)
        self.assertEqual(len(frames[0]), 896)
        self.assertEqual(len(frames[2]), 896)

        jac, images = reconstruct_frames(32, frames, [2])
        image = images[0]
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        np.save(OUTPUT_DIR / "jac_sim_legacy.npy", image)

        # Preserve the original simulated baseline visualization.
        fig, ax = plt.subplots()
        plot = ax.tripcolor(
            jac.pts[:, 0], jac.pts[:, 1], jac.tri,
            image, shading="gouraud",
        )
        ax.axis("equal")
        fig.colorbar(plot, ax=ax, label="Estimated conductivity change")
        ax.set_title(
            "Legacy JAC Reconstruction - Simulated Data (Frame 2 vs. Frame 0)",
            pad=20,
        )
        fig.savefig(OUTPUT_DIR / "jac_sim_legacy.png", dpi=150)
        plt.close(fig)
        print("Legacy simulated JAC baseline saved successfully.")

    def test_real_reconstruction(self):
        if not REAL_DATA.exists():
            self.skipTest("Local Spectra recording is unavailable (gitignored)")

        frames = load_frames(REAL_DATA, prefix="magnitudes:")
        self.assertEqual(len(frames), 27)
        self.assertTrue(all(len(frame) == 192 for frame in frames))

        jac, images = reconstruct_frames(16, frames, range(1, 27))
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        np.save(OUTPUT_DIR / "jac_real_legacy.npy", images)

        # Preserve the original 26-panel shared-scale visualization.
        fig, axes = plt.subplots(7, 4, figsize=(16, 28))
        axes = axes.flatten()
        color_limit = np.max(np.abs(images))

        for i, image in enumerate(images):
            plot = axes[i].tripcolor(
                jac.pts[:, 0], jac.pts[:, 1], jac.tri,
                image, shading="gouraud",
                vmin=-color_limit, vmax=color_limit, cmap="RdBu_r",
            )
            axes[i].set_title(f"Frame {i + 1}")
            axes[i].set_aspect("equal")
            axes[i].set_xlim(-1.1, 1.1)
            axes[i].set_ylim(-1.1, 1.1)
            axes[i].set_xticks([-1, 0, 1])
            axes[i].set_yticks([-1, 0, 1])
            axes[i].tick_params(labelsize=8)

        for ax in axes[len(images):]:
            ax.axis("off")

        fig.colorbar(
            plot, ax=axes.tolist(), shrink=0.5,
            label="Relative conductivity change (arbitrary units)",
        )
        fig.text(
            0.45, 0.91,
            "Legacy JAC Reconstruction - Real Spectra Data (Frame 0 Reference)",
            ha="center", fontsize=18,
        )
        fig.savefig(
            OUTPUT_DIR / "jac_real_legacy.png",
            dpi=150, bbox_inches="tight",
        )
        plt.close(fig)
        print("Real Spectra JAC baseline saved successfully.")


if __name__ == "__main__":
    unittest.main()
