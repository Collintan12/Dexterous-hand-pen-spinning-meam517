"""First-turn thumb preparation must preserve the carrying fingers and reward forward movement."""
import unittest

import torch

from handover_tools import thumb_preparation_plans, thumb_preparation_score, thumb_shaft_distance


class ThumbPreparationTests(unittest.TestCase):
    def test_only_thumb_targets_change_and_stay_within_limits(self):
        start = torch.full((22,), .5)
        samples = torch.linspace(.05, .95, 12 * 3 * 22).reshape(12, 3, 22)
        original = samples.clone()
        approach = torch.linspace(-.55, .55, 22)
        prepared = thumb_preparation_plans(samples, start, approach, torch.zeros(22), torch.ones(22))
        torch.testing.assert_close(samples, original)
        torch.testing.assert_close(prepared[:, :, 5:], original[:, :, 5:])
        self.assertTrue((prepared >= 0).all() and (prepared <= 1).all())
        self.assertGreater(prepared[0, 0, 0], prepared[1, 0, 0])
        self.assertGreater(prepared[0, 0, 0], prepared[0, 1, 0])

    def test_shaft_ends_bound_the_distance(self):
        offsets = torch.tensor([[0., .02, 0.], [.09, .04, 0.], [-.09, .04, 0.]])
        axis = torch.tensor([[1., 0., 0.]]).expand_as(offsets)
        distances = thumb_shaft_distance(offsets, axis, .06)
        torch.testing.assert_close(distances, torch.tensor([.02, .05, .05]))

    def test_approach_needs_both_forward_progress_and_continuous_support(self):
        gain = torch.tensor([.003, .003, .003, -.005, -.005, .003])
        advance = torch.tensor([.03, 0, -.02, .03, .03, .03])
        touching = torch.tensor([False, True, True, False, True, True])
        opposed = torch.tensor([False, True, True, False, True, True])
        support = torch.tensor([True, True, True, True, True, False])
        score = thumb_preparation_score(gain, advance, touching, opposed, support, .5)
        self.assertGreater(score[0], 0)
        torch.testing.assert_close(score[1:4], torch.zeros(3))
        self.assertGreater(score[4], score[0])
        self.assertLess(score[5], 0)
