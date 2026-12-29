import unittest
from types import SimpleNamespace

from core.recognition import HandTracker, finger_shape


def pose(tip, base=(-.2, -.45, 0)):
    points = [(0, 0, 0)] * 21
    points[5], points[17] = (0, 0, 0), (1, 0, 0)
    for i in range(1, 5):
        points[i] = tuple(b + (t-b)*(i-2)/2 for b, t in zip(base, tip))
    return points


class ThumbTests(unittest.TestCase):
    def test_peace_margin_needs_recent_same_hand_and_current_geometry(self):
        def detected(x, side="Left"):
            points = pose((x, 0, .7))
            for start, offset in ((5, 0), (9, .25)):
                points[start:start+4] = [(offset, y, 0) for y in (0, .4, .7, 1)]
            for start, offset in ((13, .45), (17, 1)):
                points[start:start+4] = [(offset, 0, 0), (offset, .4, 0),
                                         (offset, .4, .6), (offset, 0, .6)]
            world = [[SimpleNamespace(x=a, y=b, z=c) for a, b, c in points]]
            return SimpleNamespace(handedness=[[SimpleNamespace(category_name=side, score=.95)]],
                                   hand_landmarks=world, hand_world_landmarks=world)

        tracker = HandTracker()
        self.assertTrue(tracker.convert(detected(.05), 1).left.fingers.thumb)
        self.assertFalse(tracker.convert(detected(.3), 34).left.fingers.thumb)
        self.assertFalse(tracker.convert(detected(.05), 67).left.fingers.thumb)
        self.assertTrue(tracker.convert(detected(-.7), 100).left.fingers.thumb)
        tracker.convert(detected(.3), 133)
        self.assertTrue(tracker.convert(detected(.05), 209).left.fingers.thumb)
        tracker.convert(detected(.3), 242)
        self.assertTrue(tracker.convert(detected(.05, "Right"), 275).right.fingers.thumb)
        self.assertTrue(tracker.convert(detected(.05), 308).left.fingers.thumb)

    def test_peace_thumb_on_folded_fingers_from_either_side(self):
        for tip, expected in [((.55, 0, .75), False), ((-.8, 0, .75), True),
                              ((.55, 0, 1.4), True)]:
            points = pose(tip)
            for start, x in ((5, 0), (9, .3)):
                points[start:start+4] = [(x, y, 0) for y in (0, .4, .7, 1)]
            for start, x in ((13, .65), (17, 1)):
                points[start:start+4] = [(x, 0, 0), (x, .4, 0), (x, .4, .6), (x, 0, .6)]
            for world in (points, [(-z, y, x) for x, y, z in points],
                          [(-x, y, z) for x, y, z in points]):
                fingers, angles = finger_shape(world)
                self.assertGreater(min(angles["thumb"]), 175)
                self.assertIs(fingers.thumb, expected)
                self.assertEqual((fingers.index, fingers.middle, fingers.ring, fingers.pinky),
                                 (True, True, False, False))
            points[13:17] = [(.65, y, 0) for y in (0, .4, .7, 1)]
            self.assertIs(finger_shape(points)[0].thumb, True)

    def test_thumb_resting_on_fist_needs_four_bent_fingers(self):
        points = [(0, 0, 0)] * 21
        points[1:5] = [(0, y, .1) for y in (.1, .5, .9, 1.3)]
        for i, start in enumerate((5, 9, 13, 17)):
            x = .3 * i
            points[start:start+4] = [(x, 1, 0), (x, 1.3, 0), (x, 1.3, .3), (x, 1, .3)]
        for world in (points, [(z, y, -x) for x, y, z in points]):
            self.assertIs(finger_shape(world)[0].thumb, False)
        points[17:21] = [(0, 0, 0)] * 4
        self.assertIs(finger_shape(points)[0].thumb, True)
        points[17:21] = [(.9, y, 0) for y in (1, 1.3, 1.6, 1.9)]
        self.assertIs(finger_shape(points)[0].thumb, True)

    def test_raised_or_foreshortened_thumb_keeps_extension(self):
        points = [(0, 0, 0)] * 21
        for i, start in enumerate((5, 9, 13, 17)):
            x = .3 * i
            points[start:start+4] = [(x, 1, 0), (x, 1.3, 0), (x, 1.3, .3), (x, 1, .3)]
        for ys in ((.1, .5, .9, 1.3), (.7, .9, 1.1, 1.3)):
            depth = 1.2 if ys[0] == .1 else .1
            points[1:5] = [(0, y, depth) for y in ys]
            self.assertIs(finger_shape(points)[0].thumb, True)

    def test_borderline_thumb_curl_and_separation(self):
        points = [(0, 0, 0)] * 21
        points[9], points[17] = (.35, 0, 0), (1, 0, 0)
        for tip_x, chain, expected in [
            (-.4, [(0, -2, 0), (1, -2, 0), (2, -1, 0), (2, 0, 0)], False),
            (.7, [(0, 0, 0), (-2, 0, 0), (-3, -1, 0), (-4, -1, 0)], False),
            (-1.5, [(0, 0, 0), (-2, 0, 0), (-4, 0, 0), (-4.5, -.5, 0)], True),
            (-1.5, [(0, 0, 0), (-1, 0, 0), (-2, -1, 0), (-2, -2, 0)], None),
        ]:
            points[1:5] = [(tip_x + (x-chain[-1][0])*.1, y*.1, z) for x, y, z in chain]
            for world in (points, [(z, y, x) for x, y, z in points]):
                fingers, angles = finger_shape(world)
                self.assertAlmostEqual(min(angles["thumb"]), 135)
                self.assertIs(fingers.thumb, expected)

    def test_straight_joints_across_palm_from_either_side(self):
        points = pose((.45, -.12, .22))
        for sign in (-1, 1):
            for side in (False, True):
                with self.subTest(sign=sign, side=side):
                    world = [(.07*(z if side else sign*x), .07*y,
                              .07*(-sign*x if side else z)) for x, y, z in points]
                    fingers, angles = finger_shape(world)
                    self.assertGreater(min(angles["thumb"]), 175)
                    self.assertIs(fingers.thumb, False)

    def test_extended_and_depth_separated(self):
        for tip in ((-.8, .1, 0), (.4, 1, 0), (.4, 0, .9)):
            with self.subTest(tip=tip):
                self.assertIs(finger_shape(pose(tip))[0].thumb, True)

    def test_projection_alone_is_insufficient(self):
        points = pose((.4, .1, 0), base=(.35, -.6, 0))
        self.assertIs(finger_shape(points)[0].thumb, True)

    def test_missing_joint_remains_unknown(self):
        points = pose((.45, -.12, .22))
        points[3] = points[4]
        self.assertIsNone(finger_shape(points)[0].thumb)
