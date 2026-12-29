from types import SimpleNamespace
import unittest

import numpy as np

from core.hand_state import HandFrame, HandState
from core.recognition import HandTracker
from examples.camera_preview import _Follow, _restore_landmarks


class FollowTests(unittest.TestCase):
    def test_moving_crop_does_not_move_stationary_palm(self):
        tracker = HandTracker()
        for stamp, left in enumerate((300, 360, 420), 1):
            points = [SimpleNamespace(x=(600-left)/400, y=.5, z=.1) for _ in range(21)]
            _restore_landmarks([points], (left, 100, 400, 1200, 600))
            result = SimpleNamespace(hand_landmarks=[points], hand_world_landmarks=[],
                                     handedness=[[SimpleNamespace(category_name="Left", score=.95)]])
            hand = tracker.convert(result, stamp*33, mirrored=True).right
            self.assertEqual(hand.palm_position, (.5, .5))
            self.assertAlmostEqual(hand.landmarks[0][2], 1/30)
            if stamp > 1:
                self.assertEqual(hand.movement_delta, (0, 0))

    def test_follow_then_hold_then_return_to_selected_center(self):
        image = np.zeros((800, 1200, 3), np.uint8)
        follow = _Follow((2, .5, .75))
        home = follow.locate(image, HandFrame(0, 0), 33)
        self.assertEqual(home[:3], (400, 400, 400))
        hand = HandState("right", landmarks=((.6, .75, 0),)*21)
        shifted = follow.locate(image, HandFrame(1, 33, right=hand), 66)
        self.assertEqual(shifted[:2], (432, 400))
        self.assertEqual(follow.locate(image, HandFrame(2, 66), 99), shifted)
        self.assertEqual(follow.locate(image, HandFrame(3, 99), 450), home)

    def test_crop_stays_inside_frame_at_edges(self):
        image = np.zeros((600, 1000, 3), np.uint8)
        follow = _Follow((2, 1, 0))
        home = follow.locate(image, HandFrame(0, 0), 1)
        hand = HandState("right", landmarks=((1, 0, 0),)*21)
        self.assertEqual(follow.locate(image, HandFrame(1, 1, right=hand), 2), home)
