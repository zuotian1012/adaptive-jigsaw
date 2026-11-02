import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_jigsaw.batch import summarize, run_batch, validate_manifest
from adaptive_jigsaw.evaluation.metrics import evaluate


def truth(pid):
    return {"schema_version": 1, "puzzle_id": pid, "grid_shape": [2, 2],
            "pieces": [{"piece_id": str(i), "row": i//2, "col": i%2, "rotation_quarters": None}
                       for i in range(4)]}


def record(sid, status="ok"):
    t = truth(sid)
    p = {"schema_version": 1, "puzzle_id": sid, "status": status, "pieces": copy.deepcopy(t["pieces"])}
    return {"sample_id": sid, "status": status, "metrics": evaluate(p, t)}


class BatchTests(unittest.TestCase):
    def test_failures_remain_in_all_denominators(self):
        rows = [record("a"), record("b", "geometry_failed"), record("c", "timeout")]
        s = summarize(rows, ["a", "b", "c"])
        self.assertEqual(s["expected_pieces"], 12)
        self.assertEqual(s["correct_positions"], 4)
        self.assertEqual(s["expected_directed_adjacencies"], 24)
        self.assertEqual(s["position_accuracy"], 1/3)
        self.assertEqual(s["adjacency_recall"], 1/3)
        self.assertEqual(s["exact_position_rate"], 1/3)
        self.assertEqual(s["completed"], 1)

    def test_missing_duplicate_and_unexpected_rows_rejected(self):
        for rows in [[record("a")], [record("a"), record("a")], [record("a"), record("c")]]:
            with self.assertRaises(ValueError):
                summarize(rows, ["a", "b"])

    def test_geometry_failure_is_valid_zero_score_envelope(self):
        s = record("a", "geometry_failed")["metrics"]["strict"]
        self.assertEqual(s["correct_positions"], 0)
        self.assertFalse(s["exact_match"])

    def test_manifest_rejects_test_split_and_duplicate_ids(self):
        for manifest in [{"sample_ids": ["a"], "split": "test"},
                         {"sample_ids": ["a", "a"], "split": "train"}]:
            with self.assertRaises(ValueError):
                validate_manifest(manifest, Path("not-read"))

    def test_preparation_failure_kept_and_next_sample_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            regions = root/"regions"
            regions.mkdir()
            manifest = {"sample_ids": ["A", "B"], "grid_size": 2,
                        "solver": {"timeout_seconds": 3, "alignment": "mask-grid", "no_rotation": True}}
            manifest_path = root/"manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            for sid in manifest["sample_ids"]:
                pid = f"train/grid_2x2/{sid}"
                (regions/(sid+".json")).write_text(json.dumps({"puzzle_id": pid, "input_path": pid+"/layout.png"}))
                gt = root/pid/"ground_truth.json"
                gt.parent.mkdir(parents=True)
                gt.write_text("{}")
            pid = "train/grid_2x2/B"
            prediction = {"schema_version": 1, "puzzle_id": pid, "status": "ok",
                          "pieces": truth(pid)["pieces"], "timing_seconds": {}}
            with patch("adaptive_jigsaw.batch.ROOT", root), \
                 patch("adaptive_jigsaw.batch.validate_manifest"), \
                 patch("adaptive_jigsaw.batch.snapshot_sources"), \
                 patch("adaptive_jigsaw.batch.prepare_sample", side_effect=[ValueError("bad ROI"), root/"sample.json"]), \
                 patch("adaptive_jigsaw.batch.load_prepared", return_value=({"checks": {}, "pieces": []}, np.zeros((2, 2)))), \
                 patch("adaptive_jigsaw.batch.run_prepared", return_value=(root/"solver", prediction)) as solver, \
                 patch("adaptive_jigsaw.batch.load_jigshape_truth", side_effect=lambda p, pid: truth(pid)):
                # Empty frames are unsupported, but should not prevent attempting the worker.
                with patch("adaptive_jigsaw.solvers.geometry.common_cell", side_effect=ValueError("unsupported")):
                    out = run_batch(manifest_path, regions, root)
            summary = json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["statuses"], {"preprocess_failed": 1, "ok": 1})
            self.assertEqual(summary["position_accuracy"], 0.5)
            self.assertEqual(solver.call_count, 1)
            self.assertTrue((out/"A"/"predictions.json").exists())
            self.assertTrue((out/"B"/"metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
