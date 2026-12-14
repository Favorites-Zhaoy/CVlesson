"""Regression coverage for keeping two people separate in a single PAF output."""
import unittest

import numpy as np

from backend.pose_association import decode_body25


class PoseAssociationTests(unittest.TestCase):
    def test_parallel_people_are_not_merged(self):
        tensor = np.zeros((78, 28, 36), dtype=np.float32)
        for center in (10, 26):
            for part, x, y in ((1, center, 7), (8, center, 16), (2, center + 4, 7), (3, center + 7, 7)):
                tensor[part, y, x] = .9
            tensor[27, 7:17, center] = 1
            tensor[40, 7, center:center + 5] = 1
            tensor[42, 7, center + 4:center + 8] = 1

        people = decode_body25(tensor, 360, 280)
        self.assertEqual(len(people), 2)
        for row in people:
            body = row["body25"]
            self.assertEqual(body[1][0], body[8][0])
            self.assertEqual(body[2], row["coco17"][6])
        self.assertEqual({person["body25"][1][0] for person in people}, {105.0, 265.0})

    def test_peaks_alone_do_not_make_people(self):
        tensor = np.zeros((78, 12, 12), dtype=np.float32)
        tensor[:25, 4, 4] = .9
        self.assertEqual(decode_body25(tensor, 120, 120), [])


if __name__ == "__main__":
    unittest.main()
