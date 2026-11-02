import unittest
import tempfile
from pathlib import Path
from adaptive_jigsaw.evaluation.release_results import portable, write


class ReleaseResultsTests(unittest.TestCase):
    def test_export_json_has_checkout_stable_line_endings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            write(path, {'count': 500})
            self.assertIn(b'\n', path.read_bytes())
            self.assertNotIn(b'\r', path.read_bytes())

    def test_portable_nested_paths_preserve_metrics(self):
        root=Path.cwd()
        value={str(root/'runs'/'example'):{'count':500,'paths':[str(root/'data'/'sample.json'),'relative/path']}}
        out=portable(value,root)
        self.assertEqual(out,{'runs/example':{'count':500,'paths':['data/sample.json','relative/path']}})

    def test_traceback_prefix_and_forward_slashes(self):
        root=Path.cwd()
        value=f'File "{root.as_posix()}/src/test.py", line 2'
        self.assertEqual(portable(value,root),'File "src/test.py", line 2')


if __name__=='__main__':unittest.main()
