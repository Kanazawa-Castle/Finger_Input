import unittest
from math import cos, radians, sin
from types import SimpleNamespace
from unittest.mock import patch

from core.hand_state import FingerState
from core.recognition import FINGERS, HandTracker, _dorsal_fingers


def hand():
    xy = [(0, 0), (-35, 30), (-50, 60), (-65, 80), (-80, 100)]
    for x in (-36, -12, 12, 36):
        xy.extend((x, y) for y in (100, 130, 160, 190))
    return xy


def project(xy, angle, side):
    c, s = cos(radians(angle)), sin(radians(angle))
    return [(.5 + (side*x*c - y*s)/800, .5 - (side*x*s + y*c)/480, 0)
            for x, y in xy]


class OverheadTests(unittest.TestCase):
    def test_tracker_only_corrects_back_of_hand_with_or_without_mirroring(self):
        xy = hand()
        xy[7:9] = [(-36, 117), (-36, 98)]
        world = [(x, y, 0) for x, y in xy]
        points = project(xy, 90, 1)
        def landmarks(values):
            return [SimpleNamespace(x=x, y=y, z=z) for x, y, z in values]
        result = SimpleNamespace(
            handedness=[[SimpleNamespace(category_name="Right", score=.95)]],
            hand_world_landmarks=[landmarks(world)], hand_landmarks=[landmarks(points)])
        shape = FingerState(True, True, True, True, True), dict.fromkeys(FINGERS, (150, 155))
        with patch("core.recognition.finger_shape", return_value=shape):
            for mirrored in (False, True):
                for right in (False, True):
                    for dorsal in (False, True):
                        label = "Right" if right != mirrored else "Left"
                        result.handedness[0][0].category_name = label
                        sign = 1 if (label == "Right") == dorsal else -1
                        result.hand_landmarks = [landmarks(project(xy, 90, sign))]
                        frame = HandTracker().convert(result, 33, mirrored=mirrored, image_size=(800, 480))
                        detected = frame.right if right else frame.left
                        self.assertIs(detected.fingers.index, not dorsal)

    def test_individual_fold_with_overestimated_joint_angles(self):
        angles = dict.fromkeys(FINGERS, (150, 155))
        for index, name in enumerate(FINGERS):
            xy = hand()
            base = 1 + 4 * index
            x = xy[base][0]
            xy[base+2:base+4] = [(-35, 85), (-15, 95)] if not index else [(x, 120), (x, 98)]
            world = [(x, y, 0) for x, y in xy]
            state = FingerState(None if not index else True, True, True, True, True)
            for angle in range(0, 360, 45):
                for side in (-1, 1):
                    points = project(xy, angle, side)
                    actual = _dorsal_fingers(state, points, (800, 480), world, angles,
                                             right_in_image=side > 0)
                    self.assertEqual(actual, FingerState(*(f != name for f in FINGERS)))

    def test_uncertain_straight_fingers_require_visible_palm_and_world_reach(self):
        xy = hand()
        angles = dict.fromkeys(FINGERS, (140, 160))
        world = [(x, y, 0) for x, y in xy]
        points = project(xy, 45, -1)
        def refine(size):
            return _dorsal_fingers(FingerState(), points, size, world, angles, right_in_image=False)
        self.assertEqual(refine((800, 480)), FingerState(True, True, True, True, True))
        self.assertEqual(refine((160, 96)), FingerState())
        world[8] = world[5]
        self.assertIsNone(refine((800, 480)).index)
        points = project([(x * .2, y) for x, y in xy], 0, -1)
        self.assertEqual(refine((800, 480)), FingerState())
