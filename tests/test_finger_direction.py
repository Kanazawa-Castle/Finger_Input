import unittest
from math import cos, radians, sin

from core.hand_state import FingerState
from core.recognition import _open_palm, finger_shape


def views(world):
    for yaw, pitch in ((0, 0), (-45, 0), (45, 0), (-80, 0), (80, 0),
                       (0, -45), (0, 45), (0, -75), (0, 75)):
        c, s = cos(radians(yaw)), sin(radians(yaw))
        u, v = cos(radians(pitch)), sin(radians(pitch))
        rotated = [(x*c-z*s, y, z*c+x*s) for x, y, z in world]
        yield (yaw, pitch), [(x, y*u-z*v, z*u+y*v) for x, y, z in rotated]


def pointing_hand():
    world = [(0, 0, 0)] * 21
    world[1:5] = [(-57+9*i, 30+32*i, 3*i) for i in range(4)]
    world[5:9] = [(-36, y, 0) for y in (100, 130, 160, 190)]
    for start, x in ((9, -12), (13, 12), (17, 36)):
        world[start:start+4] = [(x, 100, 0), (x, 130, 0), (x, 130, 30), (x, 100, 30)]
    return world


class FingerDirectionTests(unittest.TestCase):
    def test_thumb_bracing_curled_middle_is_not_raised_from_either_side(self):
        for raised in (False, True):
            world = pointing_hand()
            if raised:
                world[1:5] = [(-42-19*i, 30+25*i, 0) for i in range(4)]
            for view, coords in views(world):
                with self.subTest(view=view, raised=raised):
                    state, angles = finger_shape(coords)
                    self.assertGreater(min(angles["thumb"]), 179)
                    self.assertEqual(state, FingerState(raised, True, False, False, False))

    def test_individual_fingers_fold_past_perpendicular_in_nine_views(self):
        for start, name in ((5, "index"), (9, "middle"), (13, "ring"), (17, "pinky")):
            world = pointing_hand()
            for base in (5, 9, 13, 17):
                x = world[base][0]
                world[base:base+4] = [(x, 100+30*i, 0) for i in range(4)]
            x = world[start][0]
            world[start:start+4] = [(x, 100-9*i, 24*i) for i in range(4)]
            for view, coords in views(world):
                with self.subTest(view=view, finger=name):
                    state, angles = finger_shape(coords)
                    self.assertGreater(min(angles[name]), 179)
                    for finger in ("index", "middle", "ring", "pinky"):
                        self.assertIs(getattr(state, finger), finger != name)

    def test_narrow_palm_keeps_long_axis_without_inventing_depth(self):
        world = pointing_hand()
        world[5:9] = [(-8, 100-12*i, 15*i) for i in range(4)]
        world[17:21] = [(8, 100, 20*i) for i in range(4)]
        for view, coords in views(world):
            with self.subTest(view=view):
                state, _ = finger_shape(coords)
                self.assertFalse(state.index)
                self.assertTrue(state.pinky)

    def test_projected_pinky_requires_clear_separation_and_straightness(self):
        world = pointing_hand()
        points = [(x/800, y/400, 0) for x, y, z in world]
        points[4] = (-110/800, 100/400, 0)
        points[17:21] = [((36+12*i)/800, (100+25*i)/400, 0) for i in range(4)]
        state = FingerState(True, False, False, False, False)

        def read():
            return _open_palm(state, points, (800, 400), world=world,
                              angles={"pinky": (125, 150)}).pinky

        self.assertTrue(read())
        points[16] = points[20]
        self.assertFalse(read())
        points[16] = (0, .25, 0)
        points[19] = (0, .30, 0)
        self.assertFalse(read())

    def test_straight_distal_joints_folded_toward_palm(self):
        points = [(0, 0, 0)] * 21
        points[9], points[17] = (0, 10, 0), (4, 9, 0)
        points[5:9] = [(-4, y, 0) for y in (10, 8, 6, 4)]
        for world in (points, [(z, y, -x) for x, y, z in points]):
            fingers, angles = finger_shape(world)
            self.assertEqual(angles["index"], (180, 180))
            self.assertIs(fingers.index, False)

    def test_pinky_fold_at_base_requires_evidence_from_neighbors(self):
        points = [(0, 0, 0)] * 21
        points[9:13] = [(0, y, 0) for y in (3, 4, 5, 6)]
        points[13:17] = [(1, 3, 0), (1, 4, 0), (1, 4, 1), (1, 3, 1)]
        points[17:21] = [(2, y, 0) for y in (4, 3, 2, 1)]
        self.assertIs(finger_shape(points)[0].pinky, False)
        points[13:17] = points[9:13]
        self.assertIs(finger_shape(points)[0].pinky, True)

    def test_curled_pinky_with_two_borderline_angles(self):
        points = [(0, 0, 0)] * 21
        points[9:13] = [(0, y, 0) for y in (3, 4, 5, 6)]
        points[13:17] = [(1, 3, 0), (1, 4, 0), (1, 4, 1), (1, 3, 1)]
        points[17:21] = [(2, -2, 0), (3, -2, 0), (4, -1, 0), (4, 0, 0)]
        self.assertIs(finger_shape(points)[0].pinky, False)
        points[9:13] = points[13:17]
        self.assertIsNone(finger_shape(points)[0].pinky)

    def pose(self, wrist):
        points = [(0, 0, 0)] * 21
        points[0] = wrist
        points[5:9] = [(0, 0, 0), (1, 0, 0), (2, 1, 0), (3, 2, 0)]
        return points

    def test_uncertain_joint_angle_from_both_sides(self):
        for wrist, expected in [((-3, -2, 0), True), ((3, 2, 0), False),
                                ((2, -3, 0), None), ((0, 0, 0), None)]:
            points = self.pose(wrist)
            for sign in (-1, 1):
                side = [(z, y, sign*x) for x, y, z in points]
                for world in (points, side):
                    fingers, angles = finger_shape(world)
                    self.assertAlmostEqual(min(angles["index"]), 135)
                    self.assertIs(fingers.index, expected)

    def test_definite_angles_take_priority(self):
        points = self.pose((3, 0, 0))
        points[7:9] = [(2, 0, 0), (3, 0, 0)]
        self.assertIs(finger_shape(points)[0].index, True)
        points[0] = (-1, -2, 0)
        points[7:9] = [(1, 1, 0), (1, 2, 0)]
        self.assertIs(finger_shape(points)[0].index, False)

    def test_sideways_tip_near_wrist_only_resolves_outer_fingers(self):
        points = self.pose((4, -6, 0))
        for start in (9, 13, 17):
            points[start:start+4] = points[5:9]
        for world in (points, [(z, y, -x) for x, y, z in points]):
            fingers, _ = finger_shape(world)
            self.assertIsNone(fingers.index)
            self.assertIsNone(fingers.middle)
            self.assertIs(fingers.ring, False)
            self.assertIs(fingers.pinky, False)
        points[0] = (2, -3, 0)
        self.assertIsNone(finger_shape(points)[0].pinky)
