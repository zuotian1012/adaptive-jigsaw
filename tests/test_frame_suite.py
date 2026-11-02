import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from adaptive_jigsaw import frame_suite


class FrameSuiteTests(unittest.TestCase):
    def test_completed_suite_resume_reaudits_without_rerunning_solver(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); seen=[]
            def fake_run(manifest,regions,raw,workers,resume,on_started):
                grid=int(manifest.stem.split('grid')[1].split('_')[0])
                p=root/f'batch{grid}';p.mkdir()
                (p/'checkpoint.json').write_text('{"status":"complete"}')
                on_started(p);seen.append(grid);return p
            with patch.object(frame_suite,'ROOT',root), patch.object(frame_suite,'write_report'), \
                    patch.object(frame_suite,'run_large',side_effect=fake_run) as run, \
                    patch.object(frame_suite,'audit_batch') as audit:
                out=frame_suite.run_suite()
                self.assertEqual(seen[0],4)
                self.assertEqual(set(seen),{4,8,16})
                self.assertEqual(json.loads((out/'state.json').read_text())['status'],'complete')
                frame_suite.run_suite(out)
                self.assertEqual(run.call_count,3)
                self.assertEqual(audit.call_count,6)

    def test_audit_failure_stops_new_sizes_and_records_attention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def fake_run(*args,**kwargs):
                p=root/'batch';p.mkdir();kwargs['on_started'](p);return p
            with patch.object(frame_suite,'ROOT',root), patch.object(frame_suite,'write_report'), \
                    patch.object(frame_suite,'run_large',side_effect=fake_run) as run, \
                    patch.object(frame_suite,'audit_batch',side_effect=ValueError('artifact mismatch')):
                with self.assertRaisesRegex(ValueError,'artifact mismatch'):
                    frame_suite.run_suite()
                self.assertEqual(run.call_count,1)
                state=json.loads(next((root/'runs').glob('*/state.json')).read_text())
                self.assertEqual(state['status'],'needs_attention')


if __name__=='__main__':
    unittest.main()
