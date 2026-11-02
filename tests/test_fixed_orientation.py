import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/Zolver"))
from Puzzle.Edge import Edge
from Puzzle.Enums import Directions as D, Strategy, TypeEdge
from Puzzle.Mover import stick_pieces
from Puzzle.Puzzle import Puzzle
from Puzzle.PuzzlePiece import PuzzlePiece
from adaptive_jigsaw.solvers.translation import snapshot_piece, verify_translation

module = importlib.import_module("Puzzle.Puzzle")


def piece():
    # Uneven chords make an accidental geometric rotation detectable.
    corners = [(21, 32), (34, 30), (35, 44), (20, 45)]
    edges = [Edge(np.array([corners[i], corners[(i+1) % 4]]), [],
                  edge_type=TypeEdge.UNDEFINED, direction=d)
             for i, d in enumerate([D.N, D.E, D.S, D.W])]
    return PuzzlePiece(edges, {(33, 23): np.array([1, 2, 3]),
                              (34, 25): np.array([7, 8, 9]),
                              (36, 22): np.array([9, 1, 2])})


class FixedOrientationTests(unittest.TestCase):
    def test_actual_and_tentative_moves_do_not_rotate_or_resample(self):
        anchor = Edge(np.array([[2, 3], [2, 15]]), [])
        for final in [False, True]:
            p = piece()
            before = snapshot_piece(p)
            with patch("Puzzle.Mover.rotate", side_effect=AssertionError("rotation")):
                stick_pieces(anchor, p, p.edges_[3], final_stick=final, allow_rotation=False)
            if final:
                self.assertEqual(verify_translation(before, p)["rotation_degrees"], 0)
            else:
                for xy, color in before["pixels"].items():
                    np.testing.assert_array_equal(p.pixels[xy], color)
                delta = p.edges_[0].shape[0] - before["shapes"][0][0]
                for old, edge in zip(before["shapes"], p.edges_):
                    np.testing.assert_array_equal(old+delta, edge.shape)

    def test_both_scoring_paths_filter_orientation_and_restore_shapes(self):
        for operation in ["compute_diffs", "add_to_diffs"]:
            puzzle = Puzzle.__new__(Puzzle)
            puzzle.allow_rotation, puzzle.green_ = False, False
            anchor, candidate = piece(), piece()
            for edge in anchor.edges_[1:]:
                edge.connected = True
            before = snapshot_piece(candidate)
            puzzle.diff = {anchor.edges_[0]: {}}
            def score(a, b):
                self.assertEqual((a.direction, b.direction), (D.S, D.N))
                for old, edge in zip(before["shapes"], candidate.edges_):
                    np.testing.assert_array_equal(np.diff(old, axis=0), np.diff(edge.shape, axis=0))
                return 3.0
            with patch.object(module, "generated_edge_compute", side_effect=score) as scoring:
                if operation == "compute_diffs":
                    result = puzzle.compute_diffs([candidate], {}, anchor)
                else:
                    result = puzzle.add_to_diffs([candidate])
            self.assertEqual(scoring.call_count, 1)
            self.assertEqual(result[anchor.edges_[0]], {candidate.edges_[2]: 3.0})
            self.assertEqual(verify_translation(before, candidate)["translation_row_col"], [0, 0])

    def test_fill_border_and_naive_search_do_not_rotate_edge_labels(self):
        for strategy in [Strategy.FILL, Strategy.BORDER, Strategy.NAIVE]:
            puzzle = Puzzle.__new__(Puzzle)
            puzzle.allow_rotation, puzzle.strategy = False, strategy
            puzzle.extremum, puzzle.viewer = (1, 0, 1, 0), None
            anchor, candidate = piece(), piece()
            diff = {anchor.edges_[1]: {candidate.edges_[3]: 2.0}}
            with patch.object(PuzzlePiece, "rotate_edges", side_effect=AssertionError("rotation")), \
                 patch.object(PuzzlePiece, "is_border_aligned", return_value=True):
                selected = puzzle.best_diff(diff, [((0, 0), anchor)], [candidate])
            self.assertEqual(selected, (anchor.edges_[1], candidate.edges_[3]))

    def test_image_direction_assignment_does_not_move_geometry(self):
        p = piece()
        before = snapshot_piece(p)
        for edge in p.edges_:
            edge.direction = D.W
        Puzzle.set_input_directions(p)
        self.assertEqual(verify_translation(before, p)["translation_row_col"], [0, 0])

    def test_ambiguous_directions_and_incompatible_connections_fail(self):
        p = piece()
        for edge in p.edges_:
            edge.shape = np.array([[0, 0], [1, 1]])
        with self.assertRaises(ValueError):
            Puzzle.set_input_directions(p)
        puzzle = Puzzle.__new__(Puzzle)
        puzzle.allow_rotation = False
        a, b = piece(), piece()
        with self.assertRaises(ValueError):
            puzzle.update_direction(a.edges_[0], b, b.edges_[0])

    def test_audit_rejects_texture_changes_and_geometric_rotation(self):
        for change in ["texture", "geometry", "direction"]:
            p = piece()
            before = snapshot_piece(p)
            if change == "texture":
                p.pixels[33, 23] = np.array([0, 0, 0])
            elif change == "geometry":
                p.edges_[0].shape[1] += (1, 1)
            else:
                p.rotate_edges(1)
            with self.assertRaises(ValueError):
                verify_translation(before, p)


if __name__ == "__main__":
    unittest.main()
