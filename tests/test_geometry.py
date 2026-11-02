from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from adaptive_jigsaw.solvers.geometry import infer_frame, common_cell, coverage, place_on_mask_grid
from adaptive_jigsaw.solvers.translation import snapshot_piece, verify_translation
from adaptive_jigsaw.solvers.smoke import run_isolated


class Piece:
    def __init__(self, left, top, color):
        self.pixels = {(y, x): np.array(color) for y in range(top, top+16)
                       for x in range(left, left+20)}
        corners = [(left, top), (left+19, top), (left+19, top+15), (left, top+15)]
        self.edges_ = [SimpleNamespace(shape=np.array([corners[i], corners[(i+1) % 4]]), direction=d)
                       for i, d in enumerate("NESW")]

    def translate(self, dr, dc):
        self.pixels = {(r+dr, c+dc): color for (r, c), color in self.pixels.items()}


def move(piece, dr, dc):
    piece.translate(dr, dc)
    for edge in piece.edges_:
        edge.shape += (dc, dr)


class GeometryTests(unittest.TestCase):
    def test_infer_body_with_tab_blank_and_arbitrary_input_translation(self):
        p = Piece(103, -19, [255, 255, 255])
        # Short tab on the left; matching-sized notch on the right.
        for y in range(-13, -9):
            for x in range(100, 103):
                p.pixels[y, x] = np.array([255, 255, 255])
            for x in range(120, 123):
                del p.pixels[y, x]
        f = infer_frame(p.pixels)
        self.assertEqual(f["bounds_xyxy_inclusive"], [103, -19, 122, -4])
        self.assertEqual(f["cell_size_wh"], [20, 16])
        move(p, 917, -84)
        self.assertEqual(infer_frame(p.pixels)["bounds_xyxy_inclusive"], [19, 898, 38, 913])

    def test_unsupported_masks_and_unequal_cells_fail(self):
        with self.assertRaises(ValueError):
            infer_frame([(i, i) for i in range(20)])
        with self.assertRaises(ValueError):
            infer_frame([(0.5, 1), (1, 2), (2, 3), (3, 4)])
        with self.assertRaises(ValueError):
            common_cell({"a": {"cell_size_wh": [20, 16]}, "b": {"cell_size_wh": [21, 16]}})

    def test_coverage_counts_white_pixels_overlap_and_outside(self):
        a, b = Piece(0, 0, [255]*3), Piece(10, 0, [255]*3)
        stats, counts = coverage([a, b], (0, 0), (25, 16))
        self.assertEqual(stats["empty_pixels"], 0)
        self.assertEqual(stats["overlap_pixels"], 160)
        self.assertEqual(stats["outside_pixel_instances"], 80)
        self.assertEqual(int(counts.max()), 2)

    def test_moves_follow_predicted_graph_preserve_texture_and_missing_pixels(self):
        a, b = Piece(73, 46, [1, 2, 3]), Piece(-41, 94, [9, 8, 7])
        del a.pixels[50, 79]  # Missing input pixel must not be filled or fabricated.
        initial = {p: snapshot_piece(p) for p in (a, b)}
        frames = {p: infer_frame(p.pixels) for p in (a, b)}
        move(a, 300, -80)
        move(b, -30, 215)
        # IDs are unrelated to location; deliberately put b to the left of a.
        graph = [((9, -7), a), ((8, -7), b)]
        puzzle = SimpleNamespace(pieces_=[b, a], connected_directions=graph.copy(), allow_rotation=False)
        with tempfile.TemporaryDirectory() as tmp:
            report = place_on_mask_grid(puzzle, initial, frames, {a: "opaque-z", b: "opaque-a"}, Path(tmp))
        self.assertEqual(puzzle.connected_directions, graph)
        self.assertEqual(report["cell_size_wh"], [20, 16])
        self.assertEqual(report["after"]["empty_pixels"], 1)
        self.assertEqual(report["after"]["overlap_pixels"], 0)
        self.assertEqual(report["after"]["outside_pixel_instances"], 0)
        np.testing.assert_array_equal(a.pixels[0, 20], [1, 2, 3])
        np.testing.assert_array_equal(b.pixels[0, 0], [9, 8, 7])
        self.assertNotIn((4, 26), a.pixels)
        for p in (a, b):
            self.assertEqual(verify_translation(initial[p], p)["rotation_degrees"], 0)

    def test_incomplete_duplicate_or_rotating_graphs_rejected_before_mutation(self):
        a, b = Piece(1, 2, [0]*3), Piece(6, 7, [1]*3)
        initial = {p: snapshot_piece(p) for p in (a, b)}
        frames = {p: infer_frame(p.pixels) for p in (a, b)}
        cases = [([((0, 0), a)], False), ([((0, 0), a), ((0, 0), b)], False),
                 ([((0, 0), a), ((1, 0), b)], True),
                 ([((0.5, 0), a), ((1, 0), b)], False)]
        for graph, rotation in cases:
            puzzle = SimpleNamespace(pieces_=[a, b], connected_directions=graph, allow_rotation=rotation)
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                place_on_mask_grid(puzzle, initial, frames, {}, Path(tmp))
            for p in (a, b):
                self.assertEqual(verify_translation(initial[p], p)["translation_row_col"], [0, 0])

    def test_runner_rejects_mask_grid_without_fixed_orientation(self):
        with self.assertRaisesRegex(ValueError, "requires --no-rotation"):
            run_isolated(Path("not-read.png"), alignment="mask-grid")


if __name__ == "__main__":
    unittest.main()
