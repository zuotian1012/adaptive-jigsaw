import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from autojigsaw.assembly import _as_pieces
from autojigsaw.legality import as_board
from autojigsaw.planner import Problem, Score, State, _plan, plan
from autojigsaw.rebuild import _grid


class Valley:
    use_cycles = True
    """Two legal swaps. The first costs one unit, the second gains four."""
    size = 2
    boards = np.array([[0,1,2,3],[1,0,2,3],[2,0,1,3]])
    values = [Score(5,1,0,0), Score(6,0,0,1), Score(2,2,0,0)]

    def proposals(self,board):
        # Always offer the reverse move to exercise state memory.
        next_ids = [[1],[0,2],[1]][board[0]]
        return self.boards[next_ids], ["swap"]*len(next_ids)

    def scores(self,boards):
        return [self.values[b[0]] for b in boards]


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.start = State(Valley.boards[0],Valley.values[0],())
        self.board = np.arange(16).reshape(4,4)
        (side,i,j),_,frame = _grid(4)
        self.kinds = np.where(frame,2,0)
        self.table = np.full((4,16,16),10.)
        self.table[side,i,j] = self.table[(side+2)%4,j,i] = 0.

    def test_ablation_signals(self):
        problem = Problem(self.kinds,self.table,use_mutual=False,use_cycles=False)
        self.assertTrue((problem.preferred==-1).all())
        board = self.board.reshape(1,-1)
        score = problem.scores(board)[0]
        self.assertEqual(score.support,0)
        self.assertEqual(score.energy,0)
        self.assertTrue(score.improves(self.start.score,use_cycles=False))
        self.assertFalse(score.improves(self.start.score))
        self.assertGreater(Problem(self.kinds,self.table).scores(board)[0].support,0)

    def test_cross_valley_and_skip_revisited_states(self):
        best,trace,visited = _plan(Valley(),self.start,6,4,True)
        self.assertEqual(visited,3)
        self.assertEqual(len(trace),2)
        self.assertEqual([m["uphill"] for m in best.path],[True,False])
        self.assertEqual(best.score,Valley.values[2])
        self.assertIs(_plan(Valley(),self.start,6,4,False)[0],self.start)

    def test_rollback_if_budget_exhausted(self):
        self.assertIs(_plan(Valley(),self.start,1,4,True)[0],self.start)
        self.assertFalse(Score(1,2,0,1).improves(self.start.score))
        self.assertFalse(Score(1,2,1,0).improves(self.start.score))
        self.assertFalse(Score(1,0,0,0).improves(self.start.score))

    def test_safe_inputs(self):
        e4 = dict(status="ok",pieces=_as_pieces(self.board))
        result = plan(e4,self.kinds,self.table)
        self.assertEqual(result["pieces"],e4["pieces"])
        self.assertEqual(result["agent"]["steps"],[])
        failed = dict(status="solve_failed",pieces=[])
        self.assertIs(plan(failed,self.kinds,self.table),failed)
        with self.assertRaises(ValueError):
            plan(dict(status="ok",pieces=[]),self.kinds,self.table)
        with self.assertRaises(ValueError):
            plan(e4,self.kinds,self.table,width=0)

    def test_replay_real_moves_and_preserve_inputs(self):
        flat = self.board.ravel().copy()
        flat[[5,6,9]] = [6,9,5]
        e4 = dict(status="ok",pieces=_as_pieces(flat.reshape(4,4)))
        problem = Problem(self.kinds,self.table)
        boards,actions = problem.proposals(flat)
        self.assertEqual(set(actions),{"swap","rotate_three","block_swap"})
        self.assertTrue((np.sort(boards,axis=1)==np.arange(16)).all())
        result = plan(e4,self.kinds,self.table)
        self.assertEqual(e4["pieces"],_as_pieces(flat.reshape(4,4)))
        replay = flat.reshape(4,4)
        for move in result["agent"]["moves"]:
            idx = tuple(np.array(move["cells"]).T)
            self.assertEqual(replay[idx].tolist(),move["before"])
            replay[idx] = move["after"]
        np.testing.assert_array_equal(replay,as_board(result["pieces"],4))
        np.testing.assert_array_equal(replay,self.board)
