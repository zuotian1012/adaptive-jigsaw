import unittest

import cv2
import numpy as np

from adaptive_jigsaw.solvers.frame_edges import split_frame_edges
from adaptive_jigsaw.solvers.smoke import run_isolated
from pathlib import Path


class FrameEdgeTests(unittest.TestCase):
    def contour(self):
        mask = np.zeros((190, 190), np.uint8)
        mask[31:159, 31:159] = 1
        cv2.circle(mask, (95, 31), 28, 1, -1)  # north head
        cv2.circle(mask, (158, 95), 28, 0, -1)  # east hole
        return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]

    def test_body_corners_keep_tabs_and_partition_the_whole_contour(self):
        contour = self.contour()
        result = split_frame_edges(contour)
        self.assertEqual(result['frame']['bounds_xyxy_inclusive'], [31, 31, 158, 158])
        self.assertEqual(dict(zip(result['directions'], result['edge_types'])),
                         {'N': 'HEAD', 'E': 'HOLE', 'S': 'BORDER', 'W': 'BORDER'})
        self.assertEqual(set(map(tuple, contour[:, 0])), set(map(tuple, np.concatenate(result['edges']))))
        self.assertEqual(sum(len(x)-1 for x in result['edges']), len(contour))
        for i, edge in enumerate(result['edges']):
            np.testing.assert_array_equal(edge[-1], result['edges'][(i+1) % 4][0])
        self.assertTrue(np.all(result['corner_distances'] == 0))

    def test_translation_startpoint_and_traversal_do_not_change_physical_sides(self):
        contour = self.contour()
        expected = {'N': 'HEAD', 'E': 'HOLE', 'S': 'BORDER', 'W': 'BORDER'}
        for transformed in (contour+[1000, 700], np.roll(contour, 57, axis=0), contour[::-1]):
            result = split_frame_edges(transformed)
            self.assertEqual(dict(zip(result['directions'], result['edge_types'])), expected)

    def test_mixed_inward_outward_side_is_not_silently_classified(self):
        mask = np.zeros((190,190),np.uint8); mask[31:159,31:159] = 1
        cv2.circle(mask,(65,31),9,1,-1); cv2.circle(mask,(120,31),9,0,-1)
        contour = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0]
        with self.assertRaisesRegex(ValueError,'inward and outward'):
            split_frame_edges(contour)

    def test_frame_mode_requires_prepared_fixed_orientation_input(self):
        with self.assertRaisesRegex(ValueError,'requires prepared input'):
            run_isolated(Path('unused.png'),edge_extraction='mask-frame-v1')


if __name__ == '__main__':
    unittest.main()
