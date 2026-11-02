import copy
import unittest

from adaptive_jigsaw.solvers.zolver import convert_layout, image_axes, rotation_from_edges


def edges():
    # Intentional upstream convention: E points physically down, N right.
    return [{"direction":d,"start_xy":a,"end_xy":b} for d,a,b in [
        ("W",[0,0],[10,0]),("N",[10,0],[10,10]),
        ("E",[10,10],[0,10]),("S",[0,10],[0,0])]]


class CoordinateTests(unittest.TestCase):
    def test_geometry_calibrates_axes_and_normalizes_translation(self):
        raw={"placements":[{"piece_id":key,"upstream_xy":xy,"initial_edges":edges(),"final_edges":edges()}
                           for key,xy in [("a",[7,-3]),("b",[7,-2]),("c",[8,-3]),("d",[8,-2])]]}
        converted,diagnostics=convert_layout(raw)
        self.assertEqual([(p["row"],p["col"]) for p in converted],[(0,0),(0,1),(1,0),(1,1)])
        self.assertEqual([p["rotation_quarters"] for p in converted],[0]*4)
        self.assertEqual(diagnostics["graph_direction_to_image_xy"]["E"],(0,1))

    def test_clockwise_angle_independent_of_translation_and_enum(self):
        original=edges()
        for quarter in range(4):
            final=copy.deepcopy(original)
            for edge in final:
                for name in ("start_xy","end_xy"):
                    x,y=edge[name]
                    for _ in range(quarter):
                        x,y=-y,x
                    edge[name]=[x+73,y-29]
            measured,diagnostic=rotation_from_edges(original,final)
            self.assertEqual(measured,quarter)
            self.assertEqual(diagnostic["max_quarter_turn_residual_degrees"],0)

    def test_inconsistent_axes_fail_and_non_quarter_rotation_unknown(self):
        bad=edges()
        bad[0]["direction"]="E"
        with self.assertRaises(ValueError):
            image_axes(bad)
        final=edges()
        final[0]["end_xy"]=[10,10]
        rotation,_=rotation_from_edges(edges(),final)
        self.assertIsNone(rotation)


if __name__ == "__main__":
    unittest.main()
