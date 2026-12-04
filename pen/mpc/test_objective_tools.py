"""Behavioral checks for near-term reverse scoring, without starting Isaac."""

import math
import unittest

import torch

from objective_tools import contact_rotation_increment, finger_pair_frame, grip_force_excess, relative_rotation_increment, execution_reverse_excess, path_tilt_excess, survival_order


class ExecutionReverseTests(unittest.TestCase):
    def test_later_payoff_no_longer_hides_immediate_reversal(self):
        # Baseline favors a reverse-then-forward candidate; the added cost
        # favors the slightly smaller total rotation that advances immediately.
        deltas = torch.zeros(48, 2)
        deltas[:6, 0] = -0.1
        deltas[6:, 0] = 0.05
        deltas[:, 1] = 0.025
        original = deltas.sum(0) * 20
        self.assertEqual(int(original.argmax()), 0)
        cost = execution_reverse_excess(deltas, 6, math.radians(0.5))
        self.assertEqual(int((original - 40 * cost).argmax()), 1)
        self.assertTrue(torch.equal(original - 0 * cost, original))

    def test_window_stops_at_last_executed_step(self):
        deltas = torch.zeros(48, 2)
        deltas[5, 0] = -0.2
        deltas[6, 1] = -0.2
        cost = execution_reverse_excess(deltas, 6, 0.01)
        torch.testing.assert_close(cost, torch.tensor([0.19, 0.0]))

    def test_micro_reversals_have_per_step_tolerance(self):
        deltas = torch.tensor([[-0.005, -0.02], [0.1, -0.02]])
        cost = execution_reverse_excess(deltas, 2, 0.01)
        torch.testing.assert_close(cost, torch.tensor([0.0, 0.02]))

    def test_requested_direction_determines_reverse(self):
        world_deltas = torch.tensor([[-0.2], [0.1]])
        forward = execution_reverse_excess(world_deltas, 2, 0.0)
        clockwise = execution_reverse_excess(-world_deltas, 2, 0.0)
        torch.testing.assert_close(forward, torch.tensor([0.2]))
        torch.testing.assert_close(clockwise, torch.tensor([0.1]))


class PathTiltTests(unittest.TestCase):
    def test_flat_endpoint_does_not_hide_mid_rollout_tilt(self):
        # Both candidates finish flat and advance equally. Only the first has
        # a large transient tilt, so endpoint-only scoring cannot distinguish it.
        tilt_deg = torch.tensor([[5., 5.], [54., 28.], [5., 5.]])
        axis_z = torch.deg2rad(tilt_deg).sin()
        terminal = path_tilt_excess(axis_z[-1], math.radians(30))
        peak = path_tilt_excess(axis_z.amax(0), math.radians(30))
        torch.testing.assert_close(terminal, torch.zeros(2))
        torch.testing.assert_close(peak, torch.tensor([math.radians(24), 0.]))
        self.assertEqual(int((torch.tensor([20., 20.]) - 40 * peak).argmax()), 1)

    def test_zero_cost_preserves_baseline_and_roundoff_stays_finite(self):
        peak = path_tilt_excess(torch.tensor([0., 0.5, 1.0000001]), math.radians(30))
        self.assertTrue(torch.isfinite(peak).all())
        score = torch.tensor([1., -2., 3.])
        self.assertTrue(torch.equal(score - 0 * peak, score))


class SurvivalPriorityTests(unittest.TestCase):
    def test_post_failure_payoff_cannot_outvote_longer_valid_motion(self):
        scores = torch.tensor([100000., -10., 5., 4.])
        safe_steps = torch.tensor([2, 48, 47, 47])
        self.assertEqual(survival_order(scores, safe_steps).tolist(), [1, 2, 3, 0])

    def test_equal_valid_horizons_keep_original_score_preference(self):
        scores = torch.tensor([1., 3., 2.])
        self.assertEqual(survival_order(scores, torch.full((3,), 48)).tolist(), [1, 2, 0])

    def test_when_every_candidate_fails_prefer_longest_prefix(self):
        scores = torch.tensor([200., 5., 8., 100.])
        safe_steps = torch.tensor([6, 20, 20, 0])
        self.assertEqual(survival_order(scores, safe_steps).tolist(), [2, 1, 0, 3])


class ContactRotationTests(unittest.TestCase):
    def test_large_unloaded_spin_cannot_outvote_supported_rotation(self):
        deltas = torch.tensor([[10., 35.], [90., 35.]])
        forces = torch.zeros(2, 2, 5)
        forces[0, :, 1] = .1
        forces[1, 1, 2] = .1
        self.assertEqual(int(deltas.sum(0).argmax()), 0)
        credit, loaded = contact_rotation_increment(deltas, forces)
        self.assertEqual(int(credit.sum(0).argmax()), 1)
        self.assertFalse(bool(loaded[1, 0]))

    def test_one_loaded_finger_is_enough_and_threshold_is_strict(self):
        delta = torch.tensor([-.2, .2, .3])
        forces = torch.zeros(3, 5)
        forces[0, 3] = .0101
        forces[1, :] = .01
        forces[2, 1] = .1
        credit, _ = contact_rotation_increment(delta, forces)
        torch.testing.assert_close(credit, torch.tensor([-.2, 0., .3]))


class GripForceTests(unittest.TestCase):
    def test_only_force_above_target_is_charged(self):
        forces = torch.tensor([[0., 1.5, 2.5, 6., 0.], [0., 0., 0., 0., 0.]])
        torch.testing.assert_close(grip_force_excess(forces, 2.), torch.tensor([4.5, 0.]))

    def test_light_rolling_support_beats_squeeze(self):
        light = torch.tensor([[0., 1., 1., 0., 0.]])
        squeeze = torch.tensor([[0., 6., 6., 0., 0.]])
        self.assertLess(float(grip_force_excess(light, 2.)), float(grip_force_excess(squeeze, 2.)))


class RelativeRotationTests(unittest.TestCase):
    def test_pair_frame_uses_two_most_loaded_fingers(self):
        tips = torch.zeros(1, 5, 2)
        tips[0, 1] = torch.tensor([0., 0.])
        tips[0, 2] = torch.tensor([0., 1.])
        force = torch.tensor([[0., 1., 2., .01, 0.]])
        angle, pair = finger_pair_frame(tips, force)
        self.assertEqual(int(pair), 5 * 1 + 2)
        self.assertAlmostEqual(float(angle), math.pi / 2, places=5)
        _, pair = finger_pair_frame(tips, torch.tensor([[0., 1., 0., 0., 0.]]))
        self.assertEqual(int(pair), -1)

    def test_twist_with_same_pair_earns_nothing(self):
        delta = torch.tensor([.2, .2, .2])
        angle = torch.tensor([.2, .2, .2])
        pair = torch.tensor([7, 8, -1])
        previous = torch.zeros(3)
        previous_pair = torch.tensor([7, 7, -1])
        out = relative_rotation_increment(delta, 1, angle, pair, previous, previous_pair)
        torch.testing.assert_close(out, torch.tensor([0., .2, .2]))

    def test_pen_turning_past_still_fingers_is_credited(self):
        out = relative_rotation_increment(torch.tensor([.3]), 1, torch.tensor([1.]), torch.tensor([7]),
                                          torch.tensor([1.]), torch.tensor([7]))
        torch.testing.assert_close(out, torch.tensor([.3]))


if __name__ == "__main__":
    unittest.main()
