# Author: Shakthi Angou
#
# Legacy JAC Reconstruction Baseline - Real Spectra Data
# Purpose:
# Reconstruct conductivity changes across 26 frames using
# real 16-electrode Spectra measurements and Frame 0 as reference.
#
# Input:
# - data/real/rawdata_20261126_105948.txt: raw Spectra voltage measurements from a 16-electrode setup
#
# Outputs:
# - jac_real_legacy.npy: Numerical reconstruction values
# - jac_real_legacy.png: Visual reconstruction

# 1. Imports and File Paths
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from OpenEIT.reconstruction import JacReconstruction

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "tests/data/real/rawdata_20261126_105948.txt"
OUTPUT_DIR = ROOT / "tests/legacy_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load Real Spectra Measurements
with open(DATA_FILE) as f:
    frames = [
        np.fromstring(line.split(":", 1)[1].strip().rstrip(","), sep=",")
        for line in f
        if line.startswith("magnitudes:")
    ]

assert len(frames) == 27, "Expected 27 measurement frames"
assert all(len(frame) == 192 for frame in frames), (
    "Expected 192 measurements per frame"
)


# 3. Initialize Legacy JAC for 16 Electrodes
jac = JacReconstruction(16)


# 4. Establish Reference and Reconstruct Remaining Frames
jac.eit_reconstruction(frames[0])

images = []

for frame in frames[1:]:
    image = np.asarray(jac.eit_reconstruction(frame)).copy()

    if image.size == 0 or not np.all(np.isfinite(image)):
        raise ValueError("Invalid JAC reconstruction output")

    images.append(image)

images = np.stack(images)


# 5. Save Numerical Results
np.save(OUTPUT_DIR / "jac_real_legacy.npy", images)


# 6. Generate Composite Visualization
fig, axes = plt.subplots(7, 4, figsize=(16, 28))
axes = axes.flatten()

# Use one symmetric color scale across all frames.
color_limit = np.max(np.abs(images))

for i, image in enumerate(images):
    plot = axes[i].tripcolor(
        jac.pts[:, 0],
        jac.pts[:, 1],
        jac.tri,
        image,
        shading="gouraud",
        vmin=-color_limit,
        vmax=color_limit,
        cmap="RdBu_r",
    )

    axes[i].set_title(f"Frame {i + 1}")
    axes[i].set_aspect("equal")
    axes[i].set_xlim(-1.1, 1.1)
    axes[i].set_ylim(-1.1, 1.1)
    axes[i].set_xticks([-1, 0, 1])
    axes[i].set_yticks([-1, 0, 1])
    axes[i].tick_params(labelsize=8)

# Hide the two unused subplot positions.
for ax in axes[len(images):]:
    ax.axis("off")

fig.colorbar(
    plot,
    ax=axes.tolist(),
    shrink=0.5,
    label="Relative conductivity change (arbitrary units)",
)

fig.text(
    0.45, 0.91,
    "Legacy JAC Reconstruction - Real Spectra Data (Frame 0 Reference)",
    ha="center",
    fontsize=18,
)

fig.savefig(
    OUTPUT_DIR / "jac_real_legacy.png",
    dpi=150,
    bbox_inches="tight",
)
plt.close(fig)

print("Real Spectra JAC baseline saved successfully.")
