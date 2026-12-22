from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from autojigsaw.reciprocal import mutual_confidence, refine
from autojigsaw.legality import as_board


class ReciprocalTest(unittest.TestCase):
    def setUp(self):
        self.costs = np.full((4,4,4), np.inf)
        self.costs[1,0,1] = 1.
        self.costs[1,0,2] = 5.
        self.costs[1,3,1] = 3.
        self.costs[3] = self.costs[1].T

    def test_weaker_margin_and_symmetry(self):
        conf, scale = mutual_confidence(self.costs)
        self.assertEqual(scale,3.)
        self.assertAlmostEqual(conf[1,0,1],2/5)
        np.testing.assert_array_equal(conf[1],conf[3].T)
        self.assertEqual(np.count_nonzero(conf),2)

    def test_ties_forced_and_one_way(self):
        for cost in (1.,np.inf,0.):
            self.costs[1,3,1] = self.costs[3,1,3] = cost
            self.assertFalse(mutual_confidence(self.costs)[0].any())

    def test_vertical_and_scale_invariance(self):
        expected = mutual_confidence(self.costs)[0]
        vertical = np.roll(self.costs*5,1,axis=0)
        np.testing.assert_allclose(mutual_confidence(vertical)[0],np.roll(expected,1,axis=0))

    def test_no_geometry_regression_or_mutation(self):
        kinds=np.array([[2,1,1,2],[2,2,1,0],[0,1,2,2],[0,2,2,0]])
        pieces=[dict(piece_id=str(i),row=i//2,col=i%2,rotation_quarters=0) for i in range(4)]
        for side,i,j in [(1,0,1),(1,2,3),(2,0,2),(2,1,3)]:
            self.costs[side,i,j]=self.costs[(side+2)%4,j,i]=1
        initial=self.costs.copy()
        for enabled in (True,False):
            r=refine(dict(status="ok",pieces=pieces),kinds,self.costs,use_confidence=enabled)
            self.assertEqual(r["pieces"],pieces)
            self.assertEqual(r["reciprocal"]["incompatible_seams"],0)
            self.assertIsNotNone(as_board(r["pieces"],2))
        np.testing.assert_equal(initial,self.costs)
