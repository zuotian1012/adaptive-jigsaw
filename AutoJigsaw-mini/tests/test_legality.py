import unittest
import numpy as np
from autojigsaw.legality import as_board, repair_board


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.pieces = [dict(piece_id=str(i), row=i//2-3, col=i%2+7, rotation_quarters=0)
                       for i in range(4)]
        self.kinds = np.array([[2,1,1,2], [2,2,1,0], [0,1,2,2], [0,2,2,0]])
        self.table = np.full((4,4,4), np.inf)
        for side, i, j in [(1,0,1), (1,2,3), (2,0,2), (2,1,3)]:
            self.table[side,i,j] = self.table[(side+2)%4,j,i] = 1

    def test_translation(self):
        np.testing.assert_array_equal(as_board(self.pieces[::-1],2), [[0,1],[2,3]])

    def test_bad_records(self):
        self.assertIsNone(as_board(self.pieces[:-1],2))
        for change in [dict(piece_id="1"), dict(piece_id="4"), dict(col=8),
                       dict(col=5), dict(row=-3.5), dict(rotation_quarters=1)]:
            with self.subTest(change=change):
                self.assertIsNone(as_board([dict(self.pieces[0],**change),*self.pieces[1:]],2))

    def test_collision(self):
        self.pieces[0]["col"] = 8
        board, details = repair_board(self.pieces,self.kinds,self.table)
        np.testing.assert_array_equal(board, [[0,1],[2,3]])
        self.assertEqual(details, dict(border_mismatches=0,incompatible_seams=0))

    def test_infeasible_geometry(self):
        self.table.fill(np.inf)
        self.kinds.fill(2)
        board, details = repair_board([],self.kinds,self.table)
        self.assertEqual(sorted(board.ravel()),list(range(4)))
        self.assertEqual(details['incompatible_seams'],4)

    def test_missing_id(self):
        self.pieces[0]['piece_id']='3'
        board,_=repair_board(self.pieces,self.kinds,self.table)
        np.testing.assert_array_equal(board, [[0,1],[2,3]])
