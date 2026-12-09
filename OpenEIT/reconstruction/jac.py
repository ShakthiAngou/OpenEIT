# Author: Shakthi Angou
#
# JAC Reconstruction - Upstream pyEIT 1.2.4
#
# Purpose:
# Implement JAC-based EIT reconstruction using pyEIT 1.2.4,
# preserving the existing OpenEIT reconstruction interface.
#
# Input:
# - EIT voltage measurements and reference frame
#
# Output:
# - Reconstructed conductivity changes at mesh nodes

import numpy as np

from pyeit import mesh
from pyeit.eit.jac import JAC
from pyeit.eit.protocol import create
from pyeit.eit.interp2d import sim2pts


class JacReconstruction:
    """JAC reconstruction using pyEIT 1.2.4."""

    def __init__(self, n_el):
        self.reset(n_el)

    def reset(self, n_el):
        self.n_el = n_el
        self.img = []
        self.ds = None
        self.f0 = None
        self.baseline_flag = 1

        self.mesh_obj = mesh.create(n_el=n_el)

        self.protocol = create(
            n_el=n_el,
            dist_exc=n_el // 2,
            step_meas=1,
        )

        self.eit = JAC(self.mesh_obj, self.protocol)
        self.eit.setup(p=0.5, lamb=0.4, method="kotre")

        self.pts = self.mesh_obj.node
        self.tri = self.mesh_obj.element

    def update_reference(self, data):
        self.baseline_flag = 1
        self.img = []

    def eit_reconstruction(self, data):
        frame = np.asarray(data)

        if frame.size != self.protocol.n_meas_tot:
            raise ValueError(
                f"Expected {self.protocol.n_meas_tot} measurements, "
                f"got {frame.size}"
            )

        if self.baseline_flag == 1:
            self.f0 = frame.copy()
            self.baseline_flag = 0
            return self.img

        self.ds = self.eit.solve(
            frame, self.f0, normalize=False
        )

        self.img = np.real(
            sim2pts(self.pts, self.tri, self.ds)
        )

        return self.img
