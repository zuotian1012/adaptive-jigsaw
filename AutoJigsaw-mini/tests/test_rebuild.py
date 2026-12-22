from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from autojigsaw.assembly import _as_pieces
from autojigsaw.legality import as_board
from autojigsaw.rebuild import _grid, _orders, rebuild


class RebuildTests(unittest.TestCase):
    def setUp(self):
        self.board = np.arange(16).reshape(4,4)
        (side,i,j),_,frame = _grid(4)
        self.kinds = np.where(frame,2,0)
        self.table = np.full((4,16,16),10.)
        self.table[side,i,j] = 0.
        self.table[(side+2)%4,j,i] = 0.

    def solve(self,board,**kwargs):
        e3 = dict(status="ok",pieces=_as_pieces(board))
        result = rebuild(e3,self.kinds,self.table,**kwargs)
        self.assertEqual(e3["pieces"],_as_pieces(board))
        return as_board(result["pieces"],4),result["rebuild"]

    def test_consistent_board_skipped(self):
        out,info = self.solve(self.board)
        np.testing.assert_array_equal(out,self.board)
        self.assertEqual(info["regions"],0)

    def test_joint_cycle_and_frozen_exterior(self):
        damaged = self.board.copy()
        damaged.flat[[5,6,9]] = [6,9,5]
        out,info = self.solve(damaged,max_rounds=1)
        np.testing.assert_array_equal(out,self.board)
        move = info["moves"][0]
        self.assertEqual(move["cells"],[[1,1],[1,2],[2,1]])
        self.assertGreater(move["support_gain"],0)
        self.assertGreater(move["energy_gain"],0)
        swapped,_ = self.solve(damaged,max_rounds=1,swaps_only=True)
        self.assertFalse(np.array_equal(swapped,self.board))

    def test_budget_and_ties(self):
        damaged = self.board[::-1].copy()
        out,_ = self.solve(damaged,max_rounds=0)
        np.testing.assert_array_equal(out,damaged)
        self.table.fill(np.inf)
        out,info = self.solve(damaged)
        np.testing.assert_array_equal(out,damaged)
        self.assertFalse(info["moves"])

    def test_invalid_input_and_failure(self):
        with self.assertRaises(ValueError):
            self.solve(np.zeros_like(self.board))
        failed = dict(status="solve_failed",pieces=[])
        self.assertIs(rebuild(failed,self.kinds,self.table),failed)

    def test_search_sizes(self):
        self.assertEqual(len(_orders(6,False)),720)
        self.assertEqual(len(_orders(6,True)),16)
