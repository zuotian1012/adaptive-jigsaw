import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from adaptive_jigsaw.data.scale import glyph, regions_from_image, save_immutable, select_ids
from adaptive_jigsaw.large_batch import checked_records, atomic_json
from adaptive_jigsaw.solvers.smoke import run_isolated


class ScaleTests(unittest.TestCase):
    def test_subset_is_reproducible_excludes_old_and_is_independent_of_list_order(self):
        ids = [f"id_{i}" for i in range(40)]
        a = select_ids(ids, ids[:8], 20, "seed")
        self.assertEqual(a, select_ids(ids[::-1], ids[:8], 20, "seed"))
        self.assertFalse(set(a) & set(ids[:8]))
        self.assertEqual(len(set(a)), 20)

    def test_glyph_identity_follows_visible_label_not_display_order(self):
        rgb = np.full((744, 724, 3), 240, dtype=np.uint8)
        templates = {"version": "test", "reference_sha256": "test", "image_size_wh": [724, 744],
                     "glyph_sha256_to_id": {}}
        for i in range(16):
            r, c = divmod(i, 4)
            rgb[173+178*r:184+178*r,73+178*c:107+178*c] = [i, 0, 0]
            templates["glyph_sha256_to_id"][glyph(rgb, r, c)] = f"opaque-{i}"
        rgb[173:184,73:107], rgb[173:184,251:285] = rgb[173:184,251:285].copy(), rgb[173:184,73:107].copy()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"layout.png"
            Image.fromarray(rgb).save(p)
            config = regions_from_image(p, "train/grid_4x4/test", templates)
            self.assertEqual([r["piece_id"] for r in config["regions"][:2]], ["opaque-1", "opaque-0"])
            rgb[173,73] = [200,100,10]
            Image.fromarray(rgb).save(p)
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                regions_from_image(p, "train/grid_4x4/test", templates)

    def test_frozen_selection_refuses_changed_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"frozen.json"
            save_immutable(p, {"ids": ["a"]})
            save_immutable(p, {"ids": ["a"]})
            with self.assertRaises(ValueError):
                save_immutable(p, {"ids": ["b"]})

    def test_invalid_resource_limit_is_rejected_before_launch(self):
        with self.assertRaises(ValueError):
            run_isolated(Path("not-read.png"), extract_workers=0)

    def test_resume_verifies_source_inputs_and_completed_artifacts(self):
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"run"
            folder = out/"attempts/a"
            folder.mkdir(parents=True)
            regions = root/"regions"
            regions.mkdir()
            (regions/"a.json").write_text("{}")
            manifest = root/"manifest.json"
            manifest.write_text(json.dumps({"sample_ids": ["a"]}))
            source = root/"code.py"
            source.write_text("version = 1")
            atomic_json(out/"code_manifest.json", {"code.py": digest(source)})
            atomic_json(folder/"record.json", {"sample_id": "a", "status": "timeout"})
            (folder/"predictions.json").write_text("{}")
            (folder/"metrics.json").write_text("{}")
            checkpoint = {"manifest_sha256": digest(manifest), "workers": 2,
                          "region_hashes": {"a.json": digest(regions/"a.json")},
                          "completed": [{"record_path": "attempts/a/record.json",
                                         "artifact_sha256": {p.name: digest(p) for p in folder.iterdir()}}]}
            atomic_json(out/"checkpoint.json", checkpoint)
            with patch("adaptive_jigsaw.large_batch.ROOT", root):
                self.assertEqual(checked_records(out, manifest, regions, 2)[0]["status"], "timeout")
                with self.assertRaises(ValueError):
                    checked_records(out, manifest, regions, 3)
                (folder/"metrics.json").write_text('{"changed":true}')
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    checked_records(out, manifest, regions, 2)
                (folder/"metrics.json").write_text("{}")
                source.write_text("version = 2")
                with self.assertRaisesRegex(ValueError, "source/configuration changed"):
                    checked_records(out, manifest, regions, 2)


if __name__ == "__main__":
    unittest.main()
