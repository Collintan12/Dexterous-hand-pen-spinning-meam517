"""FingerPass slot geometry checks, without starting Isaac."""
import unittest

import torch

from fingerpass_tools import SlotTracker, desired_sides, finger_sides, side_match, slot_from_sides


def hand(heights):
    """Four straight fingers along +x at y = -0.03, -0.01, 0.01, 0.03 with the given z."""
    x = torch.tensor([0.10, 0.14, 0.17, 0.19])
    nodes = torch.zeros(1, 4, 4, 3)
    for f, (y, z) in enumerate(zip((-0.03, -0.01, 0.01, 0.03), heights)):
        nodes[0, f, :, 0] = x
        nodes[0, f, :, 1] = y
        nodes[0, f, :, 2] = z
    return nodes


class SideTests(unittest.TestCase):
    pen = torch.tensor([[0.15, 0.0, 0.0]])
    across = torch.tensor([[0.0, 1.0, 0.0]])

    def sides(self, heights, axis=None, pen=None):
        return finger_sides(hand(heights), self.pen if pen is None else pen, self.across if axis is None else axis, 0.07)[0]

    def test_slot_12_23_34(self):
        self.assertEqual(int(slot_from_sides(self.sides((0.01, -0.01, -0.01, -0.01)))), 1)
        self.assertEqual(int(slot_from_sides(self.sides((-0.01, -0.01, 0.01, 0.01)))), 2)
        self.assertEqual(int(slot_from_sides(self.sides((0.01, 0.01, 0.01, -0.01)))), 3)

    def test_resting_on_all_fingers_is_no_slot(self):
        self.assertEqual(int(slot_from_sides(self.sides((-0.01,) * 4))), 0)

    def test_three_finger_weave_is_transitional(self):
        self.assertEqual(int(slot_from_sides(self.sides((-0.01, 0.01, -0.01, -0.01)))), -1)

    def test_finger_beyond_pen_end_does_not_count(self):
        pen = torch.tensor([[0.15, -0.06, 0.0]])  # shaft spans y in [-0.13, 0.01]: misses ring and pinky
        sides = self.sides((0.01, -0.01, -0.01, -0.01), pen=pen)
        self.assertEqual(sides[0].tolist()[2:], [0.0, 0.0])
        self.assertEqual(int(slot_from_sides(sides)), 1)

    def test_far_finger_does_not_count(self):
        sides = self.sides((0.05, -0.01, -0.01, -0.01))
        self.assertEqual(float(sides[0, 0]), 0.0)


class SequenceTests(unittest.TestCase):
    def test_pivot_finger_keeps_its_side(self):
        start = torch.tensor([-1., 1., -1., -1.])            # index below, middle above, ring/pinky below
        torch.testing.assert_close(desired_sides(start, 1, 2), torch.tensor([1., 1., -1., -1.]))
        in23 = torch.tensor([1., 1., -1., -1.])
        torch.testing.assert_close(desired_sides(in23, 2, 3), torch.tensor([-1., -1., -1., 1.]))
        in34 = torch.tensor([-1., -1., -1., 1.])
        torch.testing.assert_close(desired_sides(in34, 3, 2), torch.tensor([1., 1., -1., -1.]))

    def test_match_prefers_desired_side(self):
        desired = torch.tensor([1., 1., -1., -1.])
        good = torch.tensor([[.02, .02, -.02, -.02]])
        bad = torch.tensor([[-.02, .02, -.02, -.02]])
        self.assertGreater(float(side_match(good, desired)), float(side_match(bad, desired)))

    def test_tracker_needs_a_stable_target_slot(self):
        tracker = SlotTracker(confirm_steps=3, min_turn=1.0)
        sides = torch.tensor([-1., 1., -1., -1.])
        self.assertFalse(tracker.update(sides, -1, 0.0))
        self.assertEqual(tracker.target, 2)
        in23 = torch.tensor([1., 1., -1., -1.])
        for k in range(5):                                    # fingers hop but the pen has not turned
            self.assertFalse(tracker.update(in23, 2, 0.1))
        self.assertFalse(tracker.update(in23, 2, 0.1, 1.2))   # now it has turned: counting starts
        self.assertFalse(tracker.update(in23, 3, 0.2))        # flicker resets the count
        for k in range(3):
            done = tracker.update(in23, 2, 0.3 + k)
        self.assertTrue(done)
        self.assertEqual((tracker.current, tracker.target), (2, 3))
        torch.testing.assert_close(tracker.desired, torch.tensor([-1., -1., -1., 1.]))


if __name__ == "__main__":
    unittest.main()
