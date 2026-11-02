import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from adaptive_jigsaw.data.prepare import (canonical, load_prepared, prepare_pixels,
                                          prepare_sample, sha256)
from adaptive_jigsaw.solvers.identity import match_pixels


def fixture():
    rgb = np.full((36, 64, 3), 240, dtype=np.uint8)
    expected = np.zeros((36, 64), dtype=np.uint16)
    expected[6:22, 6:24] = 1
    expected[6:22, 38:56] = 2
    expected[10:14, 38:42] = 0  # Concave edge must remain background.
    rgb[expected != 0] = [120, 70, 30]
    rgb[9:12, 10:13] = 240  # Enclosed texture matching the background.
    rgb[14:16, 14:18] = 255  # White texture must not disappear.
    rgb[29:32, 12:17] = 0  # Labels outside the piece ROIs.
    rgb[29:32, 44:49] = 0
    config = {"schema_version": 1, "puzzle_id": "synthetic", "input_path": "layout.png",
              "input_sha256": "pending", "image_size_wh": [64, 36],
              "background_rgb": [240, 240, 240], "minimum_piece_area": 30,
              "identity_source": {"type": "test_input_labels", "ground_truth_used": False},
              "regions": [{"piece_id": "zeta", "roi_xyxy": [1, 1, 31, 27]},
                          {"piece_id": "A4", "roi_xyxy": [33, 1, 63, 27]}]}
    return rgb, expected, config


class PreparationTests(unittest.TestCase):
    def test_mask_texture_and_text_removal(self):
        rgb, expected, config = fixture()
        result, labels, pieces = prepare_pixels(rgb, config)
        np.testing.assert_array_equal(labels, expected)
        np.testing.assert_array_equal(result[expected != 0], rgb[expected != 0])
        self.assertTrue(np.all(result[expected == 0] == 255))
        self.assertEqual([p["piece_id"] for p in pieces], ["zeta", "A4"])
        self.assertEqual(pieces[0]["prepared_bbox_xyxy"], [6, 6, 24, 22])

    def test_empty_clipped_and_contaminated_regions_fail(self):
        rgb, _, config = fixture()
        empty = rgb.copy()
        empty[:27, :31] = 240
        with self.assertRaisesRegex(ValueError, "found 0"):
            prepare_pixels(empty, config)
        clipped = rgb.copy()
        clipped[1, 10] = 0
        with self.assertRaisesRegex(ValueError, "touches ROI"):
            prepare_pixels(clipped, config)
        contaminated = rgb.copy()
        contaminated[24, 10] = 0
        with self.assertRaisesRegex(ValueError, "found 2"):
            prepare_pixels(contaminated, config)

    def test_duplicate_ids_overlaps_and_bad_size_fail(self):
        rgb, _, config = fixture()
        duplicate = copy.deepcopy(config)
        duplicate["regions"][1]["piece_id"] = "zeta"
        with self.assertRaisesRegex(ValueError, "duplicate piece ID"):
            prepare_pixels(rgb, duplicate)
        overlapping = copy.deepcopy(config)
        overlapping["regions"][1]["roi_xyxy"][0] = 30
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            prepare_pixels(rgb, overlapping)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            prepare_pixels(rgb[:-1], config)

    def test_solution_fields_rejected(self):
        rgb, _, config = fixture()
        config["id_to_position"] = {"zeta": [0, 0]}
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            prepare_pixels(rgb, config)

    def test_reproducible_without_truth_and_no_overwrites(self):
        rgb, expected, config = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            Image.fromarray(rgb).save(raw / "layout.png")
            config["input_sha256"] = sha256(raw / "layout.png")
            path = root / "regions.json"
            path.write_text(canonical(config), encoding="utf-8")
            # There is no source.png or ground_truth.json anywhere in this fixture.
            first = prepare_sample(path, raw, root / "first")
            second = prepare_sample(path, raw, root / "second")
            self.assertEqual(first.read_bytes(), second.read_bytes())
            metadata, actual = load_prepared(first)
            np.testing.assert_array_equal(actual, expected)
            for entry in metadata["files"]:
                self.assertEqual((first.parent / entry["path"]).read_bytes(),
                                 (second.parent / entry["path"]).read_bytes())
            timestamp = first.stat().st_mtime_ns
            self.assertEqual(prepare_sample(path, raw, root / "first"), first)
            self.assertEqual(first.stat().st_mtime_ns, timestamp)
            self.assertEqual(sha256(raw / "layout.png"), config["input_sha256"])
            output_image = first.parent / "input.png"
            output_image.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare_sample(path, raw, root / "first")
            self.assertEqual(output_image.read_bytes(), b"corrupted")
            (raw / "layout.png").write_bytes(b"wrong input")
            with self.assertRaisesRegex(ValueError, "Input checksum"):
                prepare_sample(path, raw, root / "third")

    def test_missing_input(self):
        _, _, config = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "regions.json"
            path.write_text(canonical(config), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                prepare_sample(path, Path(tmp), Path(tmp) / "result")


class IdentityTests(unittest.TestCase):
    def setUp(self):
        rgb, _, config = fixture()
        _, self.labels, self.pieces = prepare_pixels(rgb, config)
        self.coords = [np.argwhere(self.labels == i) for i in (1, 2)]

    def test_identity_ignores_detection_and_metadata_order(self):
        matches = match_pixels(self.coords[::-1], self.labels, self.pieces[::-1])
        self.assertEqual([m["piece_id"] for m in matches], ["A4", "zeta"])
        self.assertEqual([m["mask_iou"] for m in matches], [1.0, 1.0])

    def test_missing_duplicate_and_degraded_objects(self):
        with self.assertRaisesRegex(ValueError, "count differs"):
            match_pixels(self.coords[:1], self.labels, self.pieces)
        with self.assertRaisesRegex(ValueError, "Multiple extracted"):
            match_pixels([self.coords[0], self.coords[0]], self.labels, self.pieces)
        with self.assertRaisesRegex(ValueError, "Insufficient mask IoU"):
            match_pixels([self.coords[0][::2], self.coords[1]], self.labels, self.pieces)

    def test_ambiguous_and_out_of_bounds_objects(self):
        # Use equal-area masks to construct an exactly tied candidate.
        labels = np.zeros((10, 20), dtype=np.uint16)
        labels[1:5, 1:5] = 1
        labels[1:5, 11:15] = 2
        both = np.argwhere(labels != 0)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            match_pixels([both, both], labels, self.pieces)
        invalid = self.coords[0].copy()
        invalid[0] = [-1, 0]
        with self.assertRaisesRegex(ValueError, "outside input"):
            match_pixels([invalid, self.coords[1]], self.labels, self.pieces)


if __name__ == "__main__":
    unittest.main()
