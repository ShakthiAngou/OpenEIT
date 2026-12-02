# Author: Shakthi Angou
#
# JAC Reconstruction Upstream - Simulated Data
#
# Purpose:
# Establish a reproducible reference using OpenEIT's upstream JAC
# implementation and bundled simulated EIT measurements.
#
# Input:
# - simdata.txt: raw simulated voltage measurements in a 32-electrode setup
#
# Outputs:
# - jac_sim_upstream.npy: Numerical reconstruction values
# - jac_sim_upstream.png: Visual reconstruction

# 1. File Paths and Configuration
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from OpenEIT.reconstruction.jac_upstream import JacReconstruction

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "simdata.txt"
OUTPUT_DIR = ROOT / "tests" / "upstream_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load Simulated Measurements
with open(DATA_FILE) as f:
    frames = [
        np.fromstring(line.split(":", 1)[1].strip().rstrip(","), sep=",")
        for line in f
        if ":" in line
    ]

# 3. Initialise Upstream JAC with 32-electrode setup
jac = JacReconstruction(32)

# 4. Reconstruct Conductivity Changes
jac.eit_reconstruction(frames[0])
image = jac.eit_reconstruction(frames[2])

# 5. Save Numerical Results
np.save(OUTPUT_DIR / "jac_sim_upstream.npy", image)

# 6. Generate and Save Visualization
plt.tripcolor(
    jac.pts[:, 0],
    jac.pts[:, 1],
    jac.tri,
    image,
    shading="gouraud",
)
plt.axis("equal")
plt.colorbar(label="Estimated conductivity change")
plt.title("Upstream JAC Reconstruction - Simulated Data (Frame 2 vs. Frame 0)", pad=20)
plt.savefig(OUTPUT_DIR / "jac_sim_upstream.png", dpi=150)
plt.close()

print("Upstream simulated JAC baseline saved successfully.")