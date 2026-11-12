"""CPU checks: python -m unittest discover -s pen/zero_shot -p 'test_*.py'."""

import math
import unittest
import numpy as np

from model_tools import continuous_metrics, shift_keyframes, transition_error


class ContinuousEvaluationTests(unittest.TestCase):
    def test_sustained_rotation(self):
        time = np.arange(601) / 60
        result = continuous_metrics(2 * math.pi * time, 1 / 60, 10, 1)
        self.assertTrue(result["completed_duration"])
        self.assertTrue(result["sustained_rotation"])
        self.assertAlmostEqual(result["min_window_rps"], 1)

    def test_initial_burst_then_stop_is_not_sustained(self):
        time = np.arange(601) / 60
        result = continuous_metrics(2 * math.pi * np.minimum(time * 4, 8), 1 / 60, 10, 1)
        self.assertTrue(result["completed_duration"])
        self.assertFalse(result["sustained_rotation"])
        self.assertAlmostEqual(result["min_window_rps"], 0)

    def test_early_termination_cannot_pass_duration(self):
        time = np.arange(181) / 60
        result = continuous_metrics(2 * math.pi * time, 1 / 60, 30, 1)
        self.assertTrue(result["sustained_rotation"])
        self.assertFalse(result["completed_duration"])

    def test_reverse_motion_is_reported(self):
        time = np.arange(601) / 60
        result = continuous_metrics(-2 * math.pi * time, 1 / 60, 10, 1)
        self.assertFalse(result["sustained_rotation"])
        self.assertAlmostEqual(result["reverse_turns"], 10)

    def test_not_enough_data_has_no_success(self):
        result = continuous_metrics([0], 1 / 60, 10, 1)
        self.assertFalse(result["sustained_rotation"])
        self.assertIsNone(result["min_window_rps"])


class PredictionTests(unittest.TestCase):
    def test_quaternion_sign_is_same_orientation(self):
        first = dict(q=np.zeros(22), pen=np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0.]))
        second = dict(q=np.zeros(22), pen=first["pen"].copy())
        second["pen"][3] = -1
        self.assertAlmostEqual(transition_error(first, second)["orientation_rad"], 0)

    def test_error_units_and_rotation(self):
        first = dict(q=np.zeros(22), pen=np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0.]))
        second = dict(q=np.ones(22) * 0.1, pen=first["pen"].copy())
        second["pen"][0] = 0.003
        second["pen"][3:7] = [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
        error = transition_error(first, second)
        self.assertAlmostEqual(error["position_m"], 0.003)
        self.assertAlmostEqual(error["orientation_rad"], math.pi / 2)
        self.assertAlmostEqual(error["joint_rmse_rad"], 0.1)

    def test_warm_start_preserves_remaining_linear_plan(self):
        points = np.array([[0.2, -0.2], [0.4, -0.4]])
        shifted = shift_keyframes(points, 6, 12)
        np.testing.assert_allclose(shifted, [[0.3, -0.3], [0.4, -0.4]])


if __name__ == "__main__":
    unittest.main()
