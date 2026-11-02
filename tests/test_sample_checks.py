import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from adaptive_jigsaw.data.inspect_sample import reject_duplicate_keys, validate_ground_truth
from adaptive_jigsaw.data.sample_download import download, local_path, verify_file


class SampleChecks(unittest.TestCase):
    def test_integrity_and_reuse_without_network(self):
        data = b"sample"
        entry = {"path": "sample.txt", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sample.txt").write_bytes(data)
            with patch("adaptive_jigsaw.data.sample_download.urlopen", side_effect=AssertionError("Unexpected network call")):
                receipt = download({"repo_id": "a/b", "revision": "a" * 40, "files": [entry]}, root)
                self.assertTrue(receipt["files"][0]["reused"])
                (root / "sample.txt").write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "Checksum"):
                    download({"repo_id": "a/b", "revision": "a" * 40, "files": [entry]}, root)
                self.assertEqual((root / "sample.txt").read_bytes(), b"broken")

    def test_git_blob_and_size(self):
        data = b"abc"
        entry = {"path": "file", "size": 3, "git_blob_sha1": hashlib.sha1(b"blob 3\0abc").hexdigest()}
        verify_file(data, entry)
        with self.assertRaisesRegex(ValueError, "Size"):
            verify_file(b"ab", entry)

    def test_path_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ["../file", "/file", "C:/file", "..\\file"]:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    local_path(Path(tmp), name)

    def test_duplicate_json_ids(self):
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            json.loads('{"a": 1, "a": 2}', object_pairs_hook=reject_duplicate_keys)

    def test_layout_validation(self):
        gt = {"grid_size": 2, "n_pieces": 4, "instance_id": "test",
              "id_to_position": {"a": [0, 0], "b": [0, 1], "c": [1, 0], "d": [1, 1]},
              "edge_signatures": {k: dict(top="flat", right="tab", bottom="blank", left="flat") for k in "abcd"}}
        self.assertEqual(validate_ground_truth(gt)["unique_positions"], 4)
        gt["id_to_position"]["d"] = [1, 0]
        with self.assertRaisesRegex(ValueError, "Duplicate target"):
            validate_ground_truth(gt)
        gt["id_to_position"]["d"] = [2, 0]
        with self.assertRaisesRegex(ValueError, "Invalid row"):
            validate_ground_truth(gt)
        del gt["id_to_position"]["d"]
        with self.assertRaisesRegex(ValueError, "ID count"):
            validate_ground_truth(gt)


if __name__ == "__main__":
    unittest.main()
