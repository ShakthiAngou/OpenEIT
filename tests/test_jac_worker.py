# Author: Shakthi Angou
#
# JAC Dashboard Worker Integration Tests
# Purpose:
# Verify the reconstruction worker handles JAC geometry, baseline
# establishment/reset, and simulated EIT measurements.

import queue
import time
import unittest
from pathlib import Path

import numpy as np

from OpenEIT.reconstruction.worker import ReconstructionWorker

ROOT = Path(__file__).resolve().parents[1]


def load_simulated_frames():
    with (ROOT / "simdata.txt").open() as f:
        frames = [
            np.fromstring(line.split(":", 1)[1].strip().rstrip(","), sep=",")
            for line in f
            if ":" in line
        ]
    if len(frames) < 3 or any(frame.size != 896 for frame in frames[:3]):
        raise ValueError("Expected at least three 32-electrode frames of 896 measurements")
    return frames


class TestJACWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = load_simulated_frames()

    def setUp(self):
        self.input_queue = queue.Queue()
        self.output_queue = queue.Queue()
        self.worker = ReconstructionWorker()
        self.worker.reset(self.input_queue, self.output_queue, "jac", 32)
        self.worker.start()

    def tearDown(self):
        self.worker.stop_reconstructing()

    def wait_for_reference(self, expected):
        # Wait for the worker thread to establish the reference.
        # Compare its stored reference rather than relying solely on a flag,
        # which is updated before reconstruction finishes.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            ref = self.worker._reconstruction.f0
            if ref is not None and np.array_equal(ref, expected):
                return
            time.sleep(0.01)
        self.fail("Worker did not establish the expected reference frame")

    def test_geometry(self):
        x, y, triangles, electrodes = self.worker.get_plot_params()
        self.assertEqual(len(x), len(y))
        self.assertEqual(len(x), self.worker._reconstruction.mesh_obj.n_nodes)
        self.assertEqual(len(triangles), self.worker._reconstruction.mesh_obj.n_elems)
        self.assertEqual(len(electrodes), 32)

    def test_first_frame_is_baseline_and_second_reconstructs(self):
        self.input_queue.put(self.frames[0])
        self.wait_for_reference(self.frames[0])
        with self.assertRaises(queue.Empty):
            self.output_queue.get(timeout=0.25)

        self.input_queue.put(self.frames[2])
        image = np.asarray(self.output_queue.get(timeout=10))
        self.assertEqual(image.shape, (len(self.worker.get_plot_params()[0]),))
        self.assertTrue(np.isfinite(image).all())

    def test_reset_baseline_uses_next_frame(self):
        self.input_queue.put(self.frames[0])
        self.wait_for_reference(self.frames[0])
        self.input_queue.put(self.frames[2])
        self.output_queue.get(timeout=10)

        self.worker.reset_baseline()
        self.input_queue.put(self.frames[1])
        self.wait_for_reference(self.frames[1])
        with self.assertRaises(queue.Empty):
            self.output_queue.get(timeout=0.25)

        self.input_queue.put(self.frames[2])
        image = np.asarray(self.output_queue.get(timeout=10))
        self.assertTrue(np.isfinite(image).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
