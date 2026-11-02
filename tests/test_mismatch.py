import unittest
from adaptive_jigsaw.evaluation.mismatch import parse_log, layout_diagnostics, rank_interval, edge_type_diagnostics


class MismatchTests(unittest.TestCase):
    def test_duplicate_and_fallback_attribution(self):
        log = '''>>> START solving puzzle
Placed: TypePiece.BORDER at (0, 1)
>>> START solve middle
Fall back to a worst Strategy.FILL
Fail to solve the puzzle with Strategy.FILL falling back to Strategy.NAIVE
Placed: TypePiece.CENTER at (0, 0)'''
        d = parse_log(log)
        self.assertEqual(d['placement_count'],3)
        self.assertTrue(d['duplicate_placements'][0]['fallback'])
        self.assertEqual(d['duplicate_placements'][0]['step'],3)
        self.assertEqual(parse_log('extraction failed')['placement_count'],0)

    def test_first_error_and_components(self):
        truth = {'a':[1,0],'b':[0,0],'c':[0,1],'d':[1,1]}
        p = [{'piece_id':k,'upstream_xy':v} for k,v in [('a',[0,0]),('b',[0,1]),('d',[1,1]),('c',[1,0])]]
        result = layout_diagnostics(p,truth)
        self.assertEqual(result['first_anchor_relative_error']['step'],3)
        self.assertEqual(result['correct_undirected_links'],1)
        self.assertEqual(result['correct_neighbor_components'],[2,1,1])

    def test_rank_ties_and_missing_candidate(self):
        scores = [{'piece_id':k,'score':v} for k,v in [('a',1.),('b',1.),('c',2.)]]
        self.assertEqual(rank_interval(scores,'a'),[1,2])
        self.assertEqual(rank_interval(scores,'c'),[3,3])
        self.assertIsNone(rank_interval(scores,'unknown'))

    def test_edge_type_vs_target_boundary(self):
        truth = {'a':[0,0],'b':[0,1]}
        a = {'edge_types':[{'piece_id':sid,'edges':[{'direction':d,'type':t} for d,t in types.items()]} for sid,types in [('a',{'N':'BORDER','S':'BORDER','W':'BORDER','E':'HEAD'}),('b',{'N':'BORDER','S':'BORDER','E':'BORDER','W':'HOLE'})]]}
        self.assertEqual(edge_type_diagnostics(a,truth)['incompatible_true_directed_edges'],[])


if __name__ == '__main__':
    unittest.main()
