"""CPU checks for distribution behavior, bounds, and shifted elite memory."""

import unittest
import numpy as np
import torch
from model_tools import shift_keyframes
from sampling import colored_noise, sample_icem


class SamplingTests(unittest.TestCase):
    def test_white_noise_identity(self):
        torch.manual_seed(7)
        expected = torch.randn(10, 8, 4)
        torch.manual_seed(7)
        actual = colored_noise(10, 8, 4, 0, device="cpu")
        torch.testing.assert_close(actual, expected)

    def test_colored_noise_smoothness_and_scale(self):
        torch.manual_seed(19)
        white = colored_noise(2048, 16, 4, 0, device="cpu")
        colored = colored_noise(2048, 16, 4, 2, device="cpu")
        self.assertLess(float(torch.diff(colored, dim=1).square().mean()),
                        float(torch.diff(white, dim=1).square().mean()) * 0.5)
        self.assertAlmostEqual(float(colored.square().mean()), 1.0, delta=0.05)
        self.assertAlmostEqual(float(colored.mean()), 0.0, delta=0.05)

    def test_odd_knots_and_short_horizon(self):
        for knots in (2, 3, 5):
            torch.manual_seed(23)
            sample = colored_noise(4096, knots, 2, 2, device="cpu")
            self.assertTrue(torch.isfinite(sample).all())
            self.assertAlmostEqual(float(sample.square().mean()), 1.0, delta=0.08)

    def test_bounds_and_reused_elites(self):
        mean = torch.zeros(4, 3)
        elites = torch.full((10, 4, 3), 0.123)
        points = sample_icem(mean, torch.ones_like(mean) * 10, -0.2, 0.2, 32, 2, elites, 0.3)
        self.assertTrue((points.abs() <= 0.2).all())
        torch.testing.assert_close(points[2:5], elites[:3])

    def test_batch_shift_uses_time_not_population_axis(self):
        points = np.array([[[0.2], [0.4], [0.6]], [[1.2], [1.4], [1.6]]])
        shifted = shift_keyframes(points, 6, 12)
        np.testing.assert_allclose(shifted, [[[0.3], [0.5], [0.6]], [[1.3], [1.5], [1.6]]])

    def test_sampling_refit_improves_known_quadratic(self):
        torch.manual_seed(42)
        mean, std = torch.zeros(4, 2), torch.ones(4, 2)
        target = torch.full((4, 2), 0.5)
        initial_error = float((mean - target).square().mean())
        retained = None
        for _ in range(8):
            points = sample_icem(mean, std, -1, 1, 512, 2, retained, 0.3)
            costs = (points - target).square().mean(dim=(1, 2))
            retained = points[costs.argsort()[:64]]
            mean = 0.25 * mean + 0.75 * retained.mean(0)
            std = (0.25 * std + 0.75 * retained.std(0)).clamp(min=0.04)
        self.assertLess(float((mean - target).square().mean()), initial_error * 0.05)


if __name__ == "__main__":
    unittest.main()
