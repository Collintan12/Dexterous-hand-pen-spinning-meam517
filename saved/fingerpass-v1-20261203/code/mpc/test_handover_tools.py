"""Temporal ownership must follow supported drive, reception, then release."""
import unittest
import torch
from handover_tools import SupportedRoll, bounded_receiver_steps, receiver_stroke_plans, carry_pinch_plans, middle_yield_plans, middle_yield_score
from handover_tools import next_stroke_plans, THUMB_INDEX, thumb_index_feature, thumb_index_plans
from handover_tools import thumb_middle_opposed, thumb_drive_proposals, thumb_return_feature, thumb_return_proposals
from handover_tools import DriveHandover, INDEX_MIDDLE, pair_evidence, release_proposals, pinch_rotation_increment, PAIRS, FLEXION_JOINTS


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


class MiddleYieldTests(unittest.TestCase):
    def test_transport_moves_loaded_pair_together_as_middle_yields(self):
        start = torch.zeros(22)
        basis = torch.zeros(3, 22, 5)
        basis[0, 1, -1] = basis[1, 6, -1] = .2
        basis[2, 9, 0] = -.2
        plans = carry_pinch_plans(start, start, start.repeat(4, 1), basis, start - 1, start + 1)
        self.assertTrue(torch.equal(plans[:, :, 1], plans[:, :, 6]))
        self.assertTrue((plans[:, 0, 1] > 0).all())
        self.assertTrue((plans[:, -1, 9] < plans[:, 0, 9]).all())

    def test_single_contact_must_survive_substeps_and_cross_block_limits(self):
        tracker = SupportedRoll(1, "cpu")
        pinch = torch.zeros(1, len(PAIRS), dtype=torch.bool)
        pinch[:, THUMB_INDEX] = True
        both = torch.tensor([[True, True, False, False, False]])
        single = both.clone()
        single[:, 1] = False
        delta = torch.tensor([.04])
        flat = torch.zeros(1)
        def advance(t, contacts, supported, angle=delta, tilt=flat):
            return t.advance(supported, pinch, contacts, angle, tilt, .1)
        self.assertTrue(advance(tracker, both, pinch)[0].item())
        released = torch.zeros_like(pinch)
        self.assertTrue(advance(tracker, single, released)[1].item())
        continued = SupportedRoll(1, "cpu").restore(tracker.export())
        for _ in range(14):
            self.assertTrue(advance(continued, single, released)[1].item())
        self.assertFalse(advance(continued, single, released)[1].item())
        advance(continued, both, pinch)
        for _ in range(9):
            self.assertTrue(advance(continued, single, released, torch.tensor([.139]))[1].item())
        self.assertFalse(advance(continued, single, released, torch.tensor([.139]))[1].item())
        advance(continued, both, pinch)
        self.assertFalse(advance(continued, single, released, torch.tensor([.2]))[1].item())
        self.assertFalse(advance(continued, single, released, tilt=torch.ones(1))[1].item())
        # Losing support even inside a 60 Hz frame breaks the chain. A fresh
        # single touch on the following frame cannot resume the old pivot.
        self.assertFalse(advance(continued, both & False, released)[1].item())
        self.assertFalse(advance(continued, single, released)[1].item())

    def test_verified_receiver_rolls_while_former_donor_opens(self):
        start = torch.zeros(22)
        mean = start.repeat(4, 1)
        basis = torch.zeros(3, 22, 5)
        # A thumb with only radial freedom simulates an outgoing thumb,
        # while the two receiving digits have purely tangential freedom.
        basis[0, :5, 0] = .3
        basis[1, 5:9, 2] = .2
        basis[2, 9:13, 2] = .1
        plans = receiver_stroke_plans(start, start, mean, basis, INDEX_MIDDLE, start - 2, start + 2)
        self.assertTrue((plans[:, 0, 0] > 0).all())
        self.assertTrue((plans[:, 0, 5] > 0).any())
        self.assertTrue((plans[:, 0, 9] > 0).any())
        limited = bounded_receiver_steps(plans, start)
        increments = torch.diff(limited, dim=1, prepend=start.expand(len(limited), 1, -1))
        self.assertLessEqual(increments.abs().amax().item(), .24001)

    def test_wedge_and_release_spike_score_below_supported_roll(self):
        pinch = torch.zeros(5, len(PAIRS), dtype=torch.bool)
        pinch[:4, THUMB_INDEX] = True
        forces = torch.tensor([[2., 2., .25, 0, 0], [7., 9., 3., 0, 0],
                               [2., 2., .25, 0, 0], [2., 2., .25, 0, 0], [0., 0., 0., 0, 0]])
        delta = torch.tensor([.07, .07, -.10, .60, .60])
        score = middle_yield_score(pinch, forces, delta, pinch, .10)
        self.assertTrue((score[0] > score[1:]).all())
        self.assertLess(score[-1], 0)

    def test_receiver_needs_an_overlapping_sample(self):
        previous = torch.zeros(2, len(PAIRS), dtype=torch.bool)
        previous[:, THUMB_INDEX] = True
        previous[1, INDEX_MIDDLE] = True
        current = torch.zeros_like(previous)
        current[:, INDEX_MIDDLE] = True
        forces = torch.tensor([[0., 1., 1., 0., 0.]]).repeat(2, 1)
        score = middle_yield_score(current, forces, torch.full((2,), .07), previous, .10)
        self.assertLess(score[0], score[1])

    def test_middle_only_candidates_follow_measured_contact_geometry(self):
        start = torch.zeros(22)
        measured = start.clone()
        measured[11] = .05
        basis = torch.zeros(3, 22, 4)
        basis[2, 10, 0] = .2
        basis[2, 9, 2] = .1
        mean = start.repeat(3, 1)
        mean[:, 16] = .31
        plans = middle_yield_plans(start, measured, mean, basis, start - 1, start + 1)
        self.assertTrue(torch.all(plans[:, :, 11] == .05))
        self.assertTrue(torch.all(plans[:, :, 16] == .31))
        self.assertTrue((plans[:, -1, 10] > plans[:, 0, 10]).all())
        self.assertTrue((plans[:, :, 9] > 0).any())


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


class ThumbReturnTests(unittest.TestCase):
    def test_reception_changes_which_digit_the_proposal_opens(self):
        start = torch.full((22,), .5)
        limits = torch.zeros(22), torch.ones(22)
        samples = torch.full((8, 4, 22), .6)
        seek = thumb_return_proposals(start, samples, *limits, False)
        torch.testing.assert_close(seek[:4, :, 5:13], start[5:13].expand(4, 4, -1))
        ready = thumb_return_proposals(start, samples, *limits, True)
        self.assertTrue((ready[:, :, list(FLEXION_JOINTS[1])] < .5).all())
        torch.testing.assert_close(samples, torch.full_like(samples, .6))

    def test_physics_step_check_matches_existing_pinch_definition(self):
        torch.manual_seed(3)
        normals = torch.randn(120, 5, 3) * .02
        axis = torch.nn.functional.normalize(torch.randn(120, 3), dim=1)
        pinch, _ = pair_evidence(normals.norm(dim=-1), normals, axis)
        torch.testing.assert_close(thumb_middle_opposed(normals[:, (0, 2)], axis),
                                   pinch[:, PAIRS.index((0, 2))])

    def test_guided_clearing_uses_measured_index_to_remove_servo_preload(self):
        start = torch.full((22,), .7)
        q = torch.full((22,), .5)
        basis = torch.zeros(3, 22, 3)
        basis[1, 5, 0] = -.1
        basis[0, 0, 1:] = .3
        plans = thumb_drive_proposals(start, q, start.repeat(4, 1), basis,
                                     torch.zeros_like(q), torch.ones_like(q))
        self.assertTrue((plans[:, :, 5] < .5).all())
        self.assertTrue((plans[:, :, 0] > .7).all())
        self.assertTrue((plans <= 1.).all())
        torch.testing.assert_close(plans[:, :, 13:], start[13:].expand(12, 4, 9))

    def test_completion_credit_requires_correct_outgoing_pair(self):
        tracker = DriveHandover(1, 'cpu')
        direction = (-1, -1, 1, -1, 1)
        def observe(active):
            return tracker.advance(*contact(active, direction), torch.tensor([.2]))
        for _ in range(4):
            observe((1, 2))
        for _ in range(2):
            observe((0, 1, 2))
        observe((0, 2))
        owner = tracker.owner.clone()
        transfer = observe((0, 2))
        forces, _, axis = contact((0, 2), direction)
        def feature(old):
            return thumb_return_feature(transfer, old, forces, torch.zeros(1, 3), axis,
                                       torch.tensor([.2]), .0655)
        self.assertTrue(bool(transfer['completed'][0]))
        self.assertGreater(feature(owner).item(), feature(torch.tensor([-1])).item())


class ThumbIndexTests(unittest.TestCase):
    def test_only_the_named_pinch_earns_forward_drive(self):
        args = (torch.ones(1, 5), torch.zeros(1, 3), torch.tensor([[1., 0., 0.]]))
        def score(pair, angle):
            pinch = torch.zeros(1, len(PAIRS), dtype=torch.bool)
            pinch[0, pair] = True
            return thumb_index_feature({'pinch': pinch}, *args, torch.tensor([angle]), .0655)
        self.assertGreater(score(THUMB_INDEX, .3), score(THUMB_INDEX, 0.))
        self.assertGreater(score(THUMB_INDEX, 0.), score(THUMB_INDEX, -.3))
        other = PAIRS.index((0, 2))
        torch.testing.assert_close(score(other, .3), score(other, 0.))

    def test_paired_stroke_favors_turning_after_other_digits_unload(self):
        pinch = torch.zeros(1, len(PAIRS), dtype=torch.bool)
        pinch[0, THUMB_INDEX] = True
        forces = torch.tensor([[.1, .1, 0., 0., 0.]])
        args = (torch.zeros(1, 3), torch.tensor([[1., 0., 0.]]), torch.tensor([.15]), .0655)
        independent = thumb_index_feature({'pinch': pinch}, forces, *args, receiving=True)
        forces[0, 3] = .5
        assisted = thumb_index_feature({'pinch': pinch}, forces, *args, receiving=True)
        self.assertGreater(independent, assisted)

    def test_next_round_requires_a_recorded_forward_stroke(self):
        start = torch.full((22,), .2)
        lo, hi = torch.zeros_like(start), torch.ones_like(start)
        history = [(0., start.clone()) for _ in range(10)]
        self.assertEqual(len(next_stroke_plans(start, history, 0., 4, lo, hi)), 0)
        history = [(i * .15, start + i * .02) for i in range(10)]
        plans = next_stroke_plans(start, history, 6.3, 4, lo, hi)
        self.assertEqual(plans.shape[1:], (4, 22))
        self.assertTrue((plans[:, -1] > plans[:, 0]).all())

    def test_index_keeps_driving_when_middle_clears(self):
        start = torch.full((22,), .5)
        basis = torch.zeros(5, 22, 5)
        basis[1, 5, 1:3] = .1
        basis[2, 9, 0] = -.1
        plans = thumb_index_plans(start, start, start.repeat(4, 1), basis, True,
                                 torch.zeros(22), torch.ones(22))
        self.assertTrue((plans[:, :, 5] > .5).all())
        self.assertTrue((plans[:, :, 9] < .5).any())
        self.assertTrue((plans[:, :, 9] <= .5).all())


if __name__ == '__main__': unittest.main()
