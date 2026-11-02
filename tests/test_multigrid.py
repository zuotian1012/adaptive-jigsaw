import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from adaptive_jigsaw.data.multigrid import regions_from_layout
from adaptive_jigsaw.solvers.geometry import infer_frame, frame_for_alignment
from adaptive_jigsaw.solvers.smoke import run_isolated
from adaptive_jigsaw.solvers.storage import compact_piece_factory


class MultigridTests(unittest.TestCase):
    def test_compact_storage_releases_canvas_without_changing_values_or_type(self):
        import weakref
        from types import SimpleNamespace
        canvas=np.arange(300,dtype=np.uint8).reshape(10,10,3).copy()
        reference=weakref.ref(canvas)
        pixels={(1,2):canvas[1,2],(7,8):canvas[7,8]}
        expected={k:v.copy() for k,v in pixels.items()}
        edges=object()
        def piece_type(edges,pixels):
            return SimpleNamespace(edges=edges,pixels=pixels)
        piece=compact_piece_factory(piece_type)(edges,pixels)
        del canvas
        self.assertIsNone(reference())
        self.assertIs(piece.edges,edges)
        self.assertEqual(list(piece.pixels),list(expected))
        for k,v in expected.items():
            np.testing.assert_array_equal(piece.pixels[k],v)
            self.assertTrue(piece.pixels[k].flags.owndata)

    def test_large_tabs_v2_keeps_body_bounds_and_v1_remains_strict(self):
        y,x=np.mgrid[-30:158,-30:158]
        mask=(x>=0)&(x<128)&(y>=0)&(y<128)
        for cx,cy in [(0,64),(127,64),(64,0),(64,127)]:
            mask |= (x-cx)**2+(y-cy)**2 <= 28**2
        coords=np.column_stack((y[mask],x[mask]))
        with self.assertRaisesRegex(ValueError,'dominant'):
            infer_frame(coords)
        a=frame_for_alignment(coords,'mask-grid-v2')
        self.assertEqual(a['bounds_xyxy_inclusive'],[0,0,127,127])
        b=frame_for_alignment(coords+[137,79],'mask-grid-v2')
        self.assertEqual(b['bounds_xyxy_inclusive'],[79,137,206,264])

    def test_v2_still_rejects_ambiguous_shapes_and_rotation(self):
        with self.assertRaises(ValueError):
            frame_for_alignment([(i,i) for i in range(30)],'mask-grid-v2')
        with self.assertRaisesRegex(ValueError,'requires --no-rotation'):
            run_isolated(Path('not-read.png'),alignment='mask-grid-v2')

    def test_256_id_labels_are_read_not_assigned_by_slot(self):
        g,pitch=16,210
        a=np.full((3392,3372,3),240,dtype=np.uint8)
        templates={'version':'test','reference_sha256':'test',
                   'layouts':{'16':{'pitch':210,'image_size_wh':[3372,3392]}},'glyph_sha256_to_id':{}}
        def slices(i):
            r,c=divmod(i,g)
            return slice(205+r*pitch,216+r*pitch),slice(87+c*pitch,125+c*pitch)
        for i in range(256):
            a[slices(i)]=[i,0,0]
            templates['glyph_sha256_to_id'][hashlib.sha256(a[slices(i)].tobytes()).hexdigest()]=str(i)
        a[slices(0)],a[slices(255)]=a[slices(255)].copy(),a[slices(0)].copy()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'layout.png'; Image.fromarray(a).save(path)
            config=regions_from_layout(path,'train/grid_16x16/test',16,templates)
            self.assertEqual([config['regions'][i]['piece_id'] for i in (0,255)],['255','0'])
            self.assertEqual(len(config['regions']),256)
            a[slices(1)]=a[slices(0)]
            Image.fromarray(a).save(path)
            with self.assertRaisesRegex(ValueError,'duplicate'):
                regions_from_layout(path,'train/grid_16x16/test',16,templates)
            a[slices(1)]=[10,20,30]
            Image.fromarray(a).save(path)
            with self.assertRaisesRegex(ValueError,'Unrecognized'):
                regions_from_layout(path,'train/grid_16x16/test',16,templates)


if __name__=='__main__':
    unittest.main()
