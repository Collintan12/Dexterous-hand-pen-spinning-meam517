"""Regression checks for transferring archived joint strokes into MPC candidates."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from stroke_library import StrokeLibrary


class StrokeLibraryTests(unittest.TestCase):
    def test_rejects_forward_archive_for_reverse_planner(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "strokes.npz"
            np.savez(path, sign=1)
            with self.assertRaisesRegex(ValueError, "direction"):
                StrokeLibrary.load(path, "cpu", sign=-1)

    def test_large_offsets_obey_limits_at_every_knot_and_padded_horizon(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "strokes.npz"
            q = np.zeros((1, 22), np.float32)
            offsets = np.ones((1, 4, 22), np.float32)
            offsets[:, 2:] = -1
            np.savez(path, q=q, pos=np.zeros((1, 3), np.float32),
                     axis=np.array([[1., 0., 0.]], np.float32),
                     offsets=offsets, loaded=np.ones((1, 5), bool),
                     source=["sample"], sign=1)
            library = StrokeLibrary.load(path, "cpu", sign=1)
            start = torch.as_tensor(q[0])
            state = dict(q=q[0], pen=np.array([0, 0, 0, 1, 0, 0, 0], np.float32))
            plans = library.plans(state, start, start.expand(6, -1), start - .3, start + .3)
        self.assertEqual(plans.shape, (2, 6, 22))
        self.assertLessEqual(float(plans.abs().max()), .300001)
        moved = torch.diff(plans, dim=1, prepend=start.expand(2, 1, -1))
        self.assertLessEqual(float(moved.abs().max()), .200001)
        self.assertTrue(bool((plans[:, 0] > 0).all()))
        self.assertTrue(bool((plans[:, -1] < 0).all()))
