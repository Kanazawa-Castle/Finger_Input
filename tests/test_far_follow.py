from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from core.hand_state import HandFrame, HandState
from core.recognition import HandTracker
from examples.camera_preview import _Follow, _Recognizer, _restore_landmarks


class FollowTests(unittest.TestCase):
    def test_idle_search_covers_edges_and_returns_to_tracking(self):
        for width, height in ((1280, 720), (720, 1280), (720, 720)):
            image = np.zeros((height, width, 3), np.uint8)
            follow = _Follow((2, .5, .5))
            home = follow.locate(image, HandFrame(0, 0), 33)
            covered = np.zeros((height, width), bool)
            for i in range(1, 95):
                x, y, side, *_ = region = follow.locate(image, HandFrame(i, i*33), (i+1)*33)
                if i*33 < 500:
                    self.assertEqual(region, home)
                if side:
                    self.assertTrue(0 <= x <= width-side and 0 <= y <= height-side)
                    covered[y:y+side, x:x+side] = True
            self.assertTrue(covered.all())
            hand = HandState("right", landmarks=((.5, .5, 0),)*21)
            self.assertEqual(follow.locate(image, HandFrame(95, 3135, right=hand), 3168), home)
            self.assertIsNone(follow.thumbnail)

    def test_motion_search_mirrors_horizontal_axis_and_preserves_short_axis(self):
        for width, height in ((1280, 720), (720, 1280)):
            image = np.zeros((height, width, 3), np.uint8)
            follow = _Follow((2, .5, .5))
            follow.locate(image, HandFrame(0, 0), 33)
            self.assertEqual(follow.locate(image, HandFrame(1, 500), 533)[2], 0)
            image[:180, :180] = 255
            x, y, side, *_ = follow.locate(image, HandFrame(2, 533), 566)
            if width > height:
                self.assertEqual((x+side, y+side//2), (width, height//2))
            else:
                self.assertEqual((x+side//2, y), (width//2, 0))
            self.assertEqual(follow.locate(image, HandFrame(3, 566), 599)[2], 360)

    def test_search_outside_home_reacquires_without_extra_inference_or_motion(self):
        source = np.full((720, 1280, 3), 120, np.uint8)
        stream, model = Mock(), Mock()
        stamps = (33, 66, 533, 566, 599, 632, 665, 698, 1100, 1600)
        stream.take.side_effect = [(t, source) for t in stamps]
        recognizer = _Recognizer(stream, model, HandTracker(), far=(2, .5, .5), follow=True)

        def detect(image, stamp):
            if stamp not in (533, 566):
                return SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[])
            if stamp == 533:
                self.assertEqual((image.width, image.height), (960, 540))
                x = .875
            else:
                self.assertEqual((image.width, image.height), (360, 360))
                x = (1120-recognizer.follow.region[0])/360
            points = [SimpleNamespace(x=x, y=.5, z=0) for _ in range(21)]
            return SimpleNamespace(hand_landmarks=[points], hand_world_landmarks=[],
                                   handedness=[[SimpleNamespace(category_name="Left", score=.95)]])

        model.detect_for_video.side_effect = detect
        results = {stamp: recognizer.recognize(None) for stamp in stamps}
        self.assertEqual(model.detect_for_video.call_count, len(stamps))
        self.assertEqual(stream.take.call_count, len(stamps))
        self.assertTrue(results[533][1].right.tracking_reset)
        self.assertEqual(results[566][1].right.movement_delta, (0, 0))
        self.assertIsNone(results[599][1].right)
        self.assertEqual(results[665][-1][2], 0)
        self.assertGreater(results[698][-1][2], 0)
        self.assertEqual(results[1100][-1], results[33][-1])
        self.assertEqual(results[1600][-1][2], 0)
        self.assertTrue(np.all(source == 120))

    @staticmethod
    def moving(x, y, dx, dy, side="right", reset=False):
        points = tuple(((x+60*(i%2*2-1))/1920, (y+60*(i%2*2-1))/1080, 0)
                       for i in range(21))
        return HandState(side, landmarks=points, movement_delta=(dx/1920, dy/1080),
                         tracking_reset=reset)

    def test_fast_motion_keeps_current_and_next_extents_inside_crop(self):
        image = np.empty((1080, 1920, 3), np.uint8)
        for dx, dy in ((100, 0), (-100, 0), (0, 100), (0, -100)):
            follow = _Follow((3, .5, .5))
            follow.locate(image, HandFrame(0, 0), 33)
            for i in range(7 if dx else 4):
                cx, cy = 960+i*dx, 540+i*dy
                hand = self.moving(cx, cy, dx, dy, reset=i == 0)
                frame = HandFrame(i+1, 33*(i+1), right=hand)
                x, y, size, *_ = follow.locate(image, frame, frame.timestamp_ms+33)
                self.assertEqual(size, 360)
                for px, py in ((cx, cy), (cx+dx, cy+dy)):
                    self.assertTrue(x <= px-60 and px+60 <= x+size)
                    self.assertTrue(y <= py-60 and py+60 <= y+size)

    def test_reset_or_stale_velocity_cannot_push_crop(self):
        image = np.empty((1080, 1920, 3), np.uint8)
        for reset, elapsed in ((True, 33), (False, 120)):
            regions = []
            for dx in (0, 100):
                follow = _Follow((3, .5, .5))
                follow.locate(image, HandFrame(0, 0), 33)
                follow.locate(image, HandFrame(1, 33, right=self.moving(960, 540, 0, 0)), 66)
                frame = HandFrame(2, 66, right=self.moving(1060, 540, dx, 0, reset=reset))
                regions.append(follow.locate(image, frame, 66+elapsed))
            self.assertEqual(regions[0], regions[1])

    def test_small_span_jitter_keeps_scale_then_widens_and_shrinks(self):
        image = np.empty((1080, 1920, 3), np.uint8)
        follow = _Follow((3, .5, .5))
        follow.locate(image, HandFrame(0, 0), 33)
        sizes = []
        for i, offset in enumerate((0, 3, 6, 9, 0, 180, 0), 1):
            frame = HandFrame(i, 33*i, self.moving(760, 540, 0, 0, "left"),
                              self.moving(1160+offset, 540, 0, 0))
            sizes.append(follow.locate(image, frame, 33*(i+1))[2])
        self.assertEqual(len(set(sizes[:5])), 1)
        self.assertGreater(sizes[5], sizes[4])
        self.assertEqual(sizes[6], round(.92*sizes[5]))

    def test_wide_view_uses_separate_enter_and_exit_thresholds(self):
        image = np.empty((1080, 1920, 3), np.uint8)
        follow = _Follow((3, .5, .5))
        follow.locate(image, HandFrame(0, 0), 33)
        for i, (span, full) in enumerate(((880, True), (850, True), (780, False)), 1):
            frame = HandFrame(i, 33*i, self.moving(500, 540, 0, 0, "left"),
                              self.moving(500+span-120, 540, 0, 0))
            self.assertEqual(follow.locate(image, frame, 33*(i+1))[2] == 0, full)

    def test_lost_partner_search_is_bounded_and_stops_on_return(self):
        image = np.empty((1080, 1920, 3), np.uint8)
        follow = _Follow((3, .5, .5))
        follow.locate(image, HandFrame(0, 0), 33)
        left = self.moving(800, 540, 0, 0, "left")
        right = self.moving(1100, 540, 0, 0)
        searches = []
        for i in range(1, 19):
            frame = HandFrame(i, i*33, left if i == 1 else None, right)
            if follow.locate(image, frame, (i+1)*33)[2] == 0:
                searches.append(i)
        self.assertEqual(searches, [2, 7, 12])
        for i in (19, 20, 21):
            frame = HandFrame(i, i*33, None if i == 20 else left, right)
            self.assertEqual(follow.locate(image, frame, (i+1)*33)[2] == 0, i == 20)

    def test_widen_for_pair_then_search_full_frame_on_loss(self):
        image = np.zeros((800, 1200, 3), np.uint8)
        follow = _Follow((2, .5, .5))
        follow.locate(image, HandFrame(0, 0), 33)
        left = HandState("left", landmarks=((.3, .5, 0),)*21)
        right = HandState("right", landmarks=((.7, .5, 0),)*21)
        x, _, side, *_ = follow.locate(image, HandFrame(1, 33, left, right), 66)
        self.assertLess(x, 360)
        self.assertGreater(x + side, 840)
        full = (0, 0, 0, 1200, 800)
        self.assertEqual(follow.locate(image, HandFrame(2, 66, right=right), 99), full)
        self.assertEqual(follow.locate(image, HandFrame(3, 165), 198), full)
        point = SimpleNamespace(x=.3, y=.6, z=.1)
        _restore_landmarks([[point]], full)
        self.assertEqual((point.x, point.y, point.z), (.3, .6, .1))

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
