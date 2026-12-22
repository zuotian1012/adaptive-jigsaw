import unittest
import numpy as np
from autojigsaw.cycles import affinities, loop_support, board_support, refine_cycles


class CycleTest(unittest.TestCase):
    def setUp(self):
        self.fit = np.zeros((4,4,4))
        self.fit[1,0,1] = self.fit[2,0,2] = self.fit[2,1,3] = self.fit[1,2,3] = 1.
        self.board = np.arange(4).reshape(2,2)

    def test_full_loop_and_symmetry(self):
        support = loop_support(self.fit)
        self.assertEqual(support.sum(),8)
        np.testing.assert_array_equal(support[1],support[3].T)
        np.testing.assert_array_equal(support[2],support[0].T)
        self.assertEqual(board_support(self.board,self.fit),1.)
        self.assertEqual(board_support(self.board.T,self.fit),0.)

    def test_broken_loop(self):
        self.fit[2,1,3] = 0
        self.assertFalse(loop_support(self.fit).any())
        self.assertEqual(board_support(self.board,self.fit),0.)

    def test_repeated_piece_is_not_a_cycle(self):
        self.fit[1,2,3] = self.fit[2,1,3] = 0
        self.fit[1,2,0] = self.fit[2,1,0] = 1
        self.assertFalse(loop_support(self.fit).any())

    def test_no_candidates_preserves_e1(self):
        table = np.full_like(self.fit,np.inf)
        self.assertFalse(affinities(table,1.).any())
        def result(board):
            return dict(status="ok",pieces=[dict(piece_id=str(board[r,c]),row=r,col=c,
                        rotation_quarters=0) for r,c in np.ndindex(board.shape)])
        e1 = result(self.board)
        out = refine_cycles(e1,result(self.board.T),np.full((4,4),2),table)
        self.assertEqual(out["pieces"],e1["pieces"])
        self.assertFalse(out["cycle"]["e2_accepted"])

    def test_alternative_restores_supported_square(self):
        from autojigsaw.legality import as_board
        table = np.where(self.fit>0,1.,10.)
        table[0] = table[2].T
        table[3] = table[1].T
        kinds = np.array([[2,1,1,2],[2,2,1,0],[0,1,2,2],[0,2,2,0]])
        e1 = dict(status="ok",pieces=[dict(piece_id=str(i),row=i%2,col=i//2,
                  rotation_quarters=0) for i in range(4)])
        out = refine_cycles(e1,e1,kinds,table,[("square",self.board)])
        np.testing.assert_array_equal(as_board(out["pieces"],2), self.board)
        self.assertEqual(out["cycle"]["choice"],"square")
