import unittest

from core.recognition import finger_shape


class FingerDirectionTests(unittest.TestCase):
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
