"""Geometry and joint targets for the middle/ring to thumb/ring transfer."""
import unittest
from types import SimpleNamespace

import torch

from handover_tools import THUMB_MIDDLE, THUMB_RING, receiver_stroke_plans, return_motion_basis


class RingReceiverTests(unittest.TestCase):
    def test_geometry_uses_measured_ring_contact_as_pivot(self):
        # Translational identity Jacobians expose the Cartesian vector directly.
        body_pos = torch.zeros(1, 7, 3)
        body_pos[0, 1, 0] = .04
        body_pos[0, 4, 1] = .02
        ring_contact = torch.tensor([[0., .05, 0.]])
        jac = torch.zeros(1, 6, 6, 22)
        jac[:, :, :3, :3] = torch.eye(3)
        robot = SimpleNamespace(data=SimpleNamespace(body_pos_w=body_pos, body_com_pos_w=body_pos),
                                root_physx_view=SimpleNamespace(get_jacobians=lambda: jac),
                                body_names=['base', 'thumb', 'index', 'middle', 'ring', 'pinky', 'ring_pad'])
        contact_data = (torch.ones(1), ring_contact, None, None, torch.tensor([1]), torch.tensor([0]))
        sensor = SimpleNamespace(cfg=SimpleNamespace(prim_path='/ring_pad'),
                                 contact_physx_view=SimpleNamespace(get_contact_data=lambda dt: contact_data))
        env = SimpleNamespace(robot=robot, tip_frames=torch.arange(1, 6), jmap=torch.arange(22),
                              contact_sensors=[(3, sensor)], device='cpu',
                              _pen_state=lambda: (None, None, torch.tensor([[1., 0., 0.]])),
                              pen=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(1, 3))),
                              cfg=SimpleNamespace(sim=SimpleNamespace(dt=1/240)))
        basis = torch.from_numpy(return_motion_basis(env, 1, bridge=3, receiver_pivot=True))
        self.assertEqual(basis.shape, (4, 22, 5))
        torch.testing.assert_close(basis[3, :, 1], torch.zeros(22))
        expected = .35 * torch.tensor([.05, .04, 0.]) / (1 + .008**2)
        torch.testing.assert_close(basis[0, :3, 1], expected)
        following = torch.from_numpy(return_motion_basis(env, 1, bridge=0, receiver_pivot=True, donor=3))
        self.assertEqual(following.shape, (4, 22, 5))
        torch.testing.assert_close(following[0, :, 1], torch.zeros(22))
        torch.testing.assert_close(following[3, :3, 1], -expected)
        legacy = return_motion_basis(env, 1, bridge=1, include_reach=True, receiver_pivot=True)
        self.assertEqual(legacy.shape, (3, 22, 6))

    def test_receiver_drives_while_only_middle_unloads(self):
        measured = torch.zeros(22)
        commanded = measured.clone()
        commanded[9] = -.25  # Existing servo preload on the outgoing middle.
        mean = torch.full((3, 22), .12)
        basis = torch.zeros(4, 22, 5)
        basis[0, 1, 1] = .16    # Thumb tangent about ring.
        basis[3, 14, 2] = .18   # Ring tangent about pen center.
        basis[2, 9, 0] = .11    # Outgoing middle's radial clearance.
        basis[0, 0, 4] = .03    # A correction to level a tilted shaft.
        basis[3, 13, 4] = .02
        plans = receiver_stroke_plans(commanded, measured, mean, basis, THUMB_RING,
                                      measured - 2, measured + 2, donor=2, level=True)
        self.assertEqual(plans.shape, (36, 3, 22))
        self.assertTrue((plans[:, 0, 9] > measured[9]).all())
        self.assertTrue((plans[:, -1, 9] > plans[:, 0, 9]).all())
        self.assertTrue((plans[:, 0, 1] > 0).any())
        self.assertTrue((plans[:, 0, 14] > 0).any())
        torch.testing.assert_close(plans[18:, :, 0] - plans[:18, :, 0],
                                   (.03 * torch.arange(1, 4)).expand(18, -1))
        torch.testing.assert_close(plans[:, :, 5:9], mean[:, 5:9].expand(36, -1, -1))
        torch.testing.assert_close(plans[:, :, 17:], mean[:, 17:].expand(36, -1, -1))
        for wrong_donor in (None, 0, 1, 3):
            with self.assertRaises(ValueError):
                receiver_stroke_plans(commanded, measured, mean, basis, THUMB_RING,
                                      measured - 2, measured + 2, donor=wrong_donor)

    def test_thumb_middle_stroke_releases_the_actual_ring_donor(self):
        measured = torch.zeros(22)
        mean = torch.full((3, 22), .2)
        basis = torch.zeros(4, 22, 5)
        basis[2, 10, 1] = .12   # Middle follows the pen around the shared thumb.
        basis[0, 1, 2] = .15    # Alternative center stroke also moves thumb.
        basis[3, 13, 0] = .1    # Outgoing ring finger's radial clearance.
        basis[0, 0, 4] = .02
        basis[2, 9, 4] = .03
        plans = receiver_stroke_plans(measured, measured, mean, basis, THUMB_MIDDLE,
                                      measured - 2, measured + 2, donor=3, level=True)
        self.assertTrue((plans[:, 0, 13] > 0).all())
        self.assertTrue((plans[:, -1, 13] > plans[:, 0, 13]).all())
        self.assertTrue((plans[:, 0, 10] > 0).any())
        self.assertTrue((plans[:, 0, 1] > 0).any())
        torch.testing.assert_close(plans[18:, :, 9] - plans[:18, :, 9],
                                   (.03 * torch.arange(1, 4)).expand(18, -1))
        torch.testing.assert_close(plans[:, :, 5:9], mean[:, 5:9].expand(36, -1, -1))
        torch.testing.assert_close(plans[:, :, 17:], mean[:, 17:].expand(36, -1, -1))
