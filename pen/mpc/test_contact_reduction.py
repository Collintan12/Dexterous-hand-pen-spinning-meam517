"""Contact reduction must preserve penetration gates, including ragged buffers."""
import sys
from pathlib import Path
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from contact_reduction import deepest_penetration


class ContactReductionTests(unittest.TestCase):
    def test_ragged_gaps_empty_and_over_average(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            # Contact count 5 exceeds the average capacity 12/4=3.
            counts = torch.tensor([[0, 5, 1, 0], [2, 0, 1, 2]], device=device)
            starts = torch.tensor([[0, 2, 9, 0], [6, 0, 1, 10]], device=device)
            sep = torch.full((2, 12), float("nan"), device=device)
            sep[0, 2:7] = torch.tensor([.01, -.002, -.001, 0, -.003], device=device)
            sep[0, 9] = -.004
            sep[1, 6:8] = -.005
            sep[1, 1] = -.006
            sep[1, 10:12] = .01
            expected = torch.tensor([.005, .003, .006, 0], device=device)
            torch.testing.assert_close(deepest_penetration(sep, counts, starts), expected)

    def test_all_empty_ignores_unused_negative_and_nan_values(self):
        counts = torch.zeros((2, 3), dtype=torch.int)
        starts = torch.zeros_like(counts)
        for sep in [torch.full((2, 12), -100.), torch.full((2, 12), float("nan")), torch.empty(2, 0)]:
            torch.testing.assert_close(deepest_penetration(sep, counts, starts), torch.zeros(3))


if __name__ == "__main__":
    unittest.main()
