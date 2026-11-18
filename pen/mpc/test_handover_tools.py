"""Temporal ownership must follow supported drive, reception, then release."""
import unittest
import torch
from handover_tools import DriveHandover, pair_evidence, release_proposals, pinch_rotation_increment, PAIRS, FLEXION_JOINTS


def contact(active=(0, 1), direction=(1, -1, 1, -1, 1)):
    forces = torch.zeros(1, 5)
    normals = torch.zeros(1, 5, 3)
    for digit in active:
        forces[0, digit] = .1
        normals[0, digit, 1] = .1 * direction[digit]
    return forces, normals, torch.tensor([[1., 0, 0]])


class DirectionTests(unittest.TestCase):
    def test_same_side_and_axial_forces_are_not_a_pinch(self):
        f, n, axis = contact()
        self.assertTrue(pair_evidence(f, n, axis)[0][0, 0])
        n[:, 1] = n[:, 0]
        self.assertFalse(pair_evidence(f, n, axis)[0].any())
        n.zero_(); n[0, 0, 0] = .1; n[0, 1, 0] = -.1
        self.assertFalse(pair_evidence(f, n, axis)[0].any())

    def test_extra_squeeze_cannot_increase_saturated_quality(self):
        f, n, axis = contact()
        torch.testing.assert_close(pair_evidence(f, n, axis)[1], pair_evidence(f * 100, n * 100, axis)[1])

    def test_large_single_finger_turn_cannot_outscore_pinched_rotation(self):
        f, n, axis = contact((0,))
        alone = pair_evidence(f, n, axis)[0]
        f, n, axis = contact((0, 1)); held = pair_evidence(f, n, axis)[0]
        credit = pinch_rotation_increment(torch.tensor([7., .2]), torch.cat((alone, held)))
        torch.testing.assert_close(credit, torch.tensor([0., .2]))

    def test_pinched_reverse_still_deducts_rotation_reward(self):
        f, n, axis = contact(); pinch = pair_evidence(f, n, axis)[0]
        torch.testing.assert_close(pinch_rotation_increment(torch.tensor([-.2]), pinch), torch.tensor([-.2]))


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.tracker = DriveHandover(1, 'cpu')

    def observe(self, active, delta=.2):
        return self.tracker.advance(*contact(active), torch.tensor([delta]))

    def establish(self):
        for _ in range(3): self.observe((0, 1))
        self.assertEqual(int(self.tracker.owner[0]), PAIRS.index((0, 1)))

    def test_drive_overlap_then_release_completes_once(self):
        self.establish()
        a = self.observe((0, 1, 2)); self.assertEqual(int(a['pending'][0]), -1)
        b = self.observe((0, 1, 2)); self.assertEqual(int(b['pending'][0]), PAIRS.index((1, 2)))
        self.assertTrue(b['lingering'][0]); self.assertFalse(b['completed'][0])
        self.assertFalse(self.observe((1, 2))['completed'][0])
        done = self.observe((1, 2)); self.assertTrue(done['completed'][0])
        self.assertEqual(int(done['owner'][0]), PAIRS.index((1, 2)))
        self.assertEqual(float(self.tracker.drive[0]), 0)
        self.assertFalse(self.observe((1, 2))['completed'][0])

    def test_release_before_receiver_dwell_is_not_a_transfer(self):
        self.establish(); self.observe((0, 1, 2))
        for _ in range(4):
            r = self.observe((1, 2))
            self.assertFalse(r['completed'][0]); self.assertTrue(r['premature'][0])

    def test_pair_switch_without_overlap_is_not_a_transfer(self):
        self.establish()
        for _ in range(4):
            r = self.observe((1, 2)); self.assertFalse(r['completed'][0])
        self.assertEqual(int(self.tracker.owner[0]), 0)

    def test_failed_sequence_can_reacquire_without_handover_credit(self):
        self.establish()
        for _ in range(9): r = self.observe((1, 2))
        self.assertTrue(r['lost_sequence'][0]); self.assertEqual(int(self.tracker.owner[0]), -1)
        for _ in range(2): r = self.observe((1, 2))
        self.assertTrue(r['acquired'][0]); self.assertFalse(r['completed'][0])
        self.assertEqual(int(self.tracker.owner[0]), PAIRS.index((1, 2)))

    def test_idle_swapping_and_net_reverse_earn_no_handover(self):
        for _ in range(3): self.observe((0, 1), delta=0)
        for delta in [0., -.3, .1, .1, 0.]:
            r = self.observe((0, 1, 2), delta=delta)
            self.assertFalse(r['completed'][0]); self.assertEqual(int(r['pending'][0]), -1)

    def test_receiver_loss_cancels_pending_and_requires_new_overlap(self):
        self.establish(); self.observe((0, 1, 2)); self.observe((0, 1, 2))
        self.assertGreaterEqual(int(self.tracker.pending[0]), 0)
        self.observe((0, 1)); self.assertEqual(int(self.tracker.pending[0]), -1)
        for _ in range(3): self.assertFalse(self.observe((1, 2))['completed'][0])

    def test_replan_carries_overlap_and_clones_without_mutating_actor(self):
        self.establish(); self.observe((0, 1, 2)); saved = self.tracker.export()
        clone = DriveHandover(2, 'cpu').restore(saved)
        f, n, axis = contact((0, 1, 2)); clone.advance(f.expand(2, -1), n.expand(2, -1, -1), axis.expand(2, -1), torch.full((2,), .2))
        f, n, axis = contact((1, 2))
        for _ in range(2): r = clone.advance(f.expand(2, -1), n.expand(2, -1, -1), axis.expand(2, -1), torch.zeros(2))
        self.assertTrue(r['completed'].all()); self.assertEqual(int(self.tracker.pending[0]), -1)
        self.assertEqual(int(self.tracker.overlap_ticks[0, PAIRS.index((1, 2))]), 1)


class ReleaseProposalTests(unittest.TestCase):
    def test_no_receiver_or_disjoint_pair_means_no_opening(self):
        q = torch.full((22,), .5); mean = q.repeat(4, 1)
        for owner, pending in [(-1, -1), (0, -1), (0, PAIRS.index((2, 3))), (0, 0)]:
            self.assertEqual(len(release_proposals(q, mean, owner, pending, torch.zeros(22), torch.ones(22))), 0)

    def test_only_donor_flexion_changes_and_input_is_not_mutated(self):
        q = torch.full((22,), .5); mean = q.repeat(4, 1); before = mean.clone()
        proposals = release_proposals(q, mean, PAIRS.index((0, 1)), PAIRS.index((1, 2)), torch.zeros(22), torch.ones(22))
        self.assertEqual(proposals.shape, (6, 4, 22))
        keep = [i for i in range(22) if i not in FLEXION_JOINTS[0]]
        torch.testing.assert_close(proposals[:, :, keep], mean[:, keep].expand(6, -1, -1))
        self.assertTrue((proposals[:, :, list(FLEXION_JOINTS[0])] < .5).all())
        self.assertTrue(torch.equal(mean, before))

    def test_pinky_donor_targets_respect_limits(self):
        q = torch.full((22,), .05); mean = q.repeat(4, 1)
        proposals = release_proposals(q, mean, PAIRS.index((3, 4)), PAIRS.index((2, 3)), torch.zeros(22), torch.ones(22))
        self.assertTrue((proposals >= 0).all()); self.assertTrue((proposals <= 1).all())
        torch.testing.assert_close(proposals[:, :, list(FLEXION_JOINTS[4])], torch.zeros(6, 4, 3))


if __name__ == '__main__': unittest.main()
