"""Regression checks for the original scripts (no camera or GUI required)."""
import unittest

import numpy as np

from experiments import classify_videos, classifyskipframe
from experiments.fivesegment.forvideos import get_regions


class BasicsTests(unittest.TestCase):
    def test_redundant_inner_box_is_removed_instead_of_outer_box(self):
        for module in (classify_videos, classifyskipframe):
            with self.subTest(module=module.__name__):
                self.assertEqual(
                    module.reject_redundant_rois([(0, 0, 100, 100), (20, 20, 30, 30)]),
                    [(0, 0, 100, 100)],
                )

    def test_duplicate_boxes_keep_one_representative(self):
        for module in (classify_videos, classifyskipframe):
            with self.subTest(module=module.__name__):
                self.assertEqual(
                    module.reject_redundant_rois([(10, 10, 40, 40)] * 2),
                    [(10, 10, 40, 40)],
                )

    def test_fifth_region_spans_the_middle_half_of_each_dimension(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        self.assertEqual(get_regions(frame)[4], (25, 75, 50, 150))


if __name__ == "__main__":
    unittest.main()
