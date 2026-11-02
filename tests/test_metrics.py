import copy
import unittest

from adaptive_jigsaw.evaluation.metrics import evaluate


def layout(with_rotations=False):
    pieces = [{"piece_id": key, "row": row, "col": col,
               "rotation_quarters": 0 if with_rotations else None}
              for key, row, col in [("a",0,0),("b",0,1),("c",1,0),("d",1,1)]]
    truth = {"schema_version":1,"puzzle_id":"test","grid_shape":[2,2],"pieces":pieces}
    pred = {"schema_version":1,"puzzle_id":"test","status":"ok","pieces":copy.deepcopy(pieces)}
    return pred, truth


class EvaluationTests(unittest.TestCase):
    def test_perfect_and_unknown_rotation_labels(self):
        pred, truth = layout()
        score = evaluate(pred,truth)["strict"]
        self.assertEqual(score["position_accuracy"],1)
        self.assertEqual(score["adjacency_f1"],1)
        self.assertEqual(score["expected_directed_adjacencies"],8)
        self.assertTrue(score["exact_match"])
        self.assertIsNone(score["rotation_accuracy"])
        self.assertEqual(score["exact_match_scope"],"positions_only")

    def test_swap_top_row(self):
        pred,truth=layout()
        pred["pieces"][0]["col"],pred["pieces"][1]["col"]=1,0
        score=evaluate(pred,truth)["strict"]
        self.assertEqual(score["position_accuracy"],.5)
        self.assertEqual(score["adjacency_recall"],.25)
        self.assertEqual(score["adjacency_precision"],.25)
        self.assertFalse(score["exact_match"])

    def test_missing_piece_and_empty_prediction(self):
        pred,truth=layout()
        pred["pieces"].pop()
        score=evaluate(pred,truth)["strict"]
        self.assertEqual(score["position_accuracy"],.75)
        self.assertEqual(score["adjacency_precision"],1)
        self.assertEqual(score["adjacency_recall"],.5)
        self.assertAlmostEqual(score["adjacency_f1"],2/3)
        self.assertFalse(score["valid_layout"])
        pred["pieces"]=[]
        score=evaluate(pred,truth)["strict"]
        self.assertEqual(score["position_accuracy"],0)
        self.assertEqual(score["adjacency_precision"],0)

    def test_duplicate_id_and_coordinate_conflict(self):
        pred,truth=layout()
        pred["pieces"].append(dict(pred["pieces"][0]))
        score=evaluate(pred,truth)["strict"]
        self.assertEqual(score["correct_positions"],3)
        self.assertFalse(score["valid_layout"])
        pred,truth=layout()
        pred["pieces"][3].update(row=0,col=0)
        score=evaluate(pred,truth)["strict"]
        self.assertEqual(score["correct_positions"],2)
        self.assertEqual(score["adjacency_recall"],0)

    def test_unknown_id_generates_false_adjacency(self):
        pred,truth=layout()
        pred["pieces"].append({"piece_id":"extra","row":2,"col":0,"rotation_quarters":None})
        score=evaluate(pred,truth)["strict"]
        self.assertEqual(score["position_accuracy"],1)
        self.assertEqual(score["adjacency_precision"],.8)
        self.assertEqual(score["adjacency_recall"],1)
        self.assertFalse(score["exact_match"])

    def test_translation_and_clockwise_rotation(self):
        pred,truth=layout(True)
        coords=[(0,1),(1,1),(0,0),(1,0)]
        for p,(r,c) in zip(pred["pieces"],coords):
            p.update(row=r+5,col=c-3,rotation_quarters=1)
        result=evaluate(pred,truth)
        self.assertEqual(result["strict"]["position_accuracy"],0)
        aligned=result["rotation_aligned_supplement"]
        self.assertEqual(aligned["transform"]["clockwise_quarters"],3)
        self.assertTrue(aligned["exact_match"])
        self.assertEqual(aligned["rotation_accuracy"],1)
        self.assertEqual(aligned["adjacency_recall"],1)

    def test_reflection_is_not_an_allowed_alignment(self):
        pred,truth=layout()
        for p in pred["pieces"]:
            p["col"]=1-p["col"]
        result=evaluate(pred,truth)["rotation_aligned_supplement"]
        self.assertLess(result["position_accuracy"],1)
        self.assertFalse(result["exact_match"])

    def test_single_piece_rotation_and_missing_rotation(self):
        pred,truth=layout(True)
        pred["pieces"][0]["rotation_quarters"]=1
        score=evaluate(pred,truth)["strict"]
        self.assertEqual(score["position_accuracy"],1)
        self.assertEqual(score["rotation_accuracy"],.75)
        self.assertFalse(score["exact_match"])
        pred["pieces"][0]["rotation_quarters"]=None
        self.assertEqual(evaluate(pred,truth)["strict"]["rotation_accuracy"],.75)

    def test_illegal_types_and_rotations(self):
        for changes in [{"row":True},{"col":1.0},{"rotation_quarters":4},{"rotation_quarters":False}]:
            pred,truth=layout()
            pred["pieces"][0].update(changes)
            score=evaluate(pred,truth)["strict"]
            self.assertFalse(score["valid_layout"])
            self.assertEqual(score["correct_positions"],3)

    def test_failure_kept_and_zero_scored(self):
        pred,truth=layout(True)
        pred["status"]="timeout"
        score=evaluate(pred,truth)["strict"]
        self.assertTrue(score["valid_layout"])
        self.assertEqual(score["position_accuracy"],0)
        self.assertEqual(score["adjacency_f1"],0)
        self.assertEqual(score["rotation_accuracy"],0)
        self.assertFalse(score["exact_match"])

    def test_single_piece_and_tie_order(self):
        pred,truth=layout()
        pred["pieces"]=pred["pieces"][:1]
        truth["pieces"]=truth["pieces"][:1]
        truth["grid_shape"]=[1,1]
        result=evaluate(pred,truth)
        self.assertIsNone(result["strict"]["adjacency_f1"])
        self.assertTrue(result["strict"]["exact_match"])
        self.assertEqual(result["rotation_aligned_supplement"]["transform"]["clockwise_quarters"],0)

    def test_bad_truth_and_mismatched_identity_rejected(self):
        pred,truth=layout()
        pred["puzzle_id"]="other"
        with self.assertRaisesRegex(ValueError,"IDs differ"):
            evaluate(pred,truth)
        pred,truth=layout()
        truth["pieces"][1]["piece_id"]="a"
        with self.assertRaisesRegex(ValueError,"Invalid ground truth"):
            evaluate(pred,truth)


if __name__ == "__main__":
    unittest.main()
