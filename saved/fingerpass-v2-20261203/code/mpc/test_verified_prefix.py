import tempfile
import unittest
from pathlib import Path

import numpy as np

from verified_prefix import VerifiedPrefix, pack_prefix


class VerifiedPrefixTests(unittest.TestCase):
    def test_pack_preserves_metadata_and_checks_each_live_measured_field(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            row = {key: np.array([.5], dtype=np.float32)
                   for key in ("q", "qd", "pen", "targets", "ref", "net", "roll_travel")}
            for i in range(2):
                if i == 1:
                    row["index_motion_basis"] = np.ones((3, 22, 5))
                np.savez(root / f"request-{i:04d}.npz", **row)
                (root / f"response-{i:04d}.json").write_text('{"points":[[0]],"prediction_steps":6}')
            path = root / "packed.npz"
            pack_prefix(root, 2, path)
            prefix = VerifiedPrefix(path, 2)
            first = {k:v for k,v in row.items() if k != "index_motion_basis"}
            self.assertEqual(prefix.response(0, first), {"points":[[0]], "prediction_steps":6})
            # Geometry can be skipped by an actor executing a prerecorded prefix.
            self.assertEqual(prefix.response(1, first), prefix.response(1, row))
            for key in ("q", "roll_travel", "index_motion_basis"):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    prefix.response(1, {**row, key: row[key] + 1})
            with self.assertRaisesRegex(ValueError, "length"):
                VerifiedPrefix(path, 3)
            with self.assertRaisesRegex(ValueError, "Missing live physical"):
                prefix.response(0, {k:v for k,v in first.items() if k != "q"})

    def test_packaged_acceptance_prefix_has_all_blocks_and_joint_targets(self):
        root = Path(__file__).resolve().parent / "presets/middle_yield"
        archive = VerifiedPrefix(root / "prefix.npz", 135)
        for i in range(135):
            response = archive.response(i, archive.requests[i])
            self.assertEqual(np.asarray(response["points"]).shape[1], 22)
            self.assertGreaterEqual(response["predicted_safety"]["safe_prefix_steps"], 6)
            self.assertIn("predicted_after_exec", response)
        with np.load(root / "strokes.npz", allow_pickle=False) as strokes:
            self.assertEqual(int(strokes["sign"]), 1)
            self.assertEqual(strokes["offsets"].shape[-1], 22)
