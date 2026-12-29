import unittest
from types import SimpleNamespace

from core.hand_state import FingerState
from core.recognition import HandTracker, _open_palm, finger_shape


def result(*hands):
    labels, points = [], []
    for side, x, score in hands:
        labels.append([SimpleNamespace(category_name=side, score=score)])
        points.append([SimpleNamespace(x=x, y=0.5, z=0)] * 21)
    return SimpleNamespace(handedness=labels, hand_landmarks=points, hand_world_landmarks=[])


def open_palm_xy():
    xy = [(0, 0), (-35, 30), (-50, 60), (-60, 90), (-70, 120)]
    for x in (-36, -12, 12, 36):
        xy.extend((x, y) for y in (100, 130, 160, 190))
    return xy


class RecognitionTests(unittest.TestCase):
    def test_thumb_pins_one_outer_finger_only_when_depth_agrees(self):
        opened = FingerState(True, True, True, True, True)
        for tip in (16, 20):
            for sign in (-1, 1):
                with self.subTest(tip=tip, sign=sign):
                    xy = open_palm_xy()
                    xy[4] = xy[tip] = (-28, 90)
                    points = [(sign*y/800, x/400, 0) for x, y in xy]
                    world = [(x, y, 0) for x, y in xy]
                    expected = FingerState(False, True, True, tip != 16, tip != 20)
                    actual = _open_palm(opened, points, (800, 400), world=world)
                    self.assertEqual(actual, expected)
                    world[4] = (-28, 90, 80)
                    separate = _open_palm(opened, points, (800, 400), world=world)
                    self.assertEqual(separate, opened)

    def test_outer_finger_correction_requires_extended_neighbor(self):
        peace = FingerState(False, True, True, False, False)
        xy = open_palm_xy()
        xy[4] = xy[16] = xy[20] = (12, 90)
        points = [(x/800, y/400, 0) for x, y in xy]
        self.assertEqual(_open_palm(peace, points, (800, 400), world=xy), peace)

    def test_tucked_thumb_uses_palm_orientation_and_scale(self):
        opened = FingerState(True, True, True, True, True)
        four = FingerState(False, True, True, True, True)
        xy = open_palm_xy()
        xy[4] = (10, 90)
        for sign in (-1, 1):
            points = [(sign*y/800, x/400, 0) for x, y in xy]
            for size in ((800, 400), (200, 100)):
                self.assertEqual(_open_palm(opened, points, size), four)
            self.assertEqual(_open_palm(opened, points, (100, 50)), opened)
            points[4] = (sign*120/800, -70/400, 0)
            self.assertEqual(_open_palm(four, points, (800, 400), four), opened)

    def test_tucked_thumb_preserves_deliberately_curled_index(self):
        curled = FingerState(False, False, True, True, True)
        points = [(x/800, y/400, 0) for x, y in open_palm_xy()]
        points[4] = (10/800, 90/400, 0)
        self.assertEqual(_open_palm(curled, points, (200, 100)), curled)
        points[8] = (-36/800, 100/400, 0)
        self.assertEqual(_open_palm(curled, points, (800, 400)), curled)

    def test_open_palm_corrects_depth_error_without_holding_next_pose(self):
        detected = result(("Left", .5, .95))
        xy = open_palm_xy()
        world = [SimpleNamespace(x=x, y=y, z=0) for x, y in xy]
        world[7].z = 60
        detected.hand_world_landmarks = [world]
        detected.hand_landmarks = [[SimpleNamespace(x=.5+x/800, y=.8-y/400, z=0)
                                    for x, y in xy]]
        tracker = HandTracker()
        raw = tracker.convert(detected, 33).left
        self.assertFalse(raw.fingers.index)
        opened = tracker.convert(detected, 66, image_size=(800, 400)).left
        self.assertTrue(opened.fingers.index)
        self.assertEqual(raw.finger_angles, opened.finger_angles)
        self.assertEqual(opened.movement_delta, (0, 0))
        detected.hand_landmarks[0][8].y = .55
        closed = tracker.convert(detected, 99, image_size=(800, 400)).left
        self.assertFalse(closed.fingers.index)

    def test_open_palm_requires_thumb_and_reliable_image_geometry(self):
        bent = FingerState(False, True, True, True, True)
        points = [(x/800, y/400, 0) for x, y in open_palm_xy()]
        opened = _open_palm(bent, points, (800, 400))
        self.assertTrue(opened.thumb)
        self.assertEqual(_open_palm(bent, points, (200, 100)), bent)
        points[3] = (-59/800, 76/400, 0)
        points[4] = (-68/800, 93/400, 0)
        self.assertEqual(_open_palm(bent, points, (800, 400)), bent)
        self.assertEqual(_open_palm(bent, points, (800, 400), opened), opened)
        points[4] = (0, .2, 0)
        self.assertEqual(_open_palm(bent, points, (800, 400), opened), bent)

    def test_consistent_motion_catches_up_without_overshoot(self):
        tracker = HandTracker()
        for i in range(12):
            x = .3 + .003 * i
            hand = tracker.convert(result(("Right", x, .9)), i * 33).right
            self.assertLessEqual(hand.palm_position[0], x + 1e-12)
            if i >= 3:
                self.assertLess(x - hand.palm_position[0], .0003)
        stopped = tracker.convert(result(("Right", x, .9)), 396).right
        self.assertLessEqual(stopped.palm_position[0], x + 1e-12)
        self.assertLess(abs(stopped.movement_delta[0]), .0003)

    def test_reverse_noise_does_not_accelerate(self):
        from core.recognition import _smooth_palm
        args = ((.5, .5), (.497, .5), 33)
        self.assertEqual(_smooth_palm(*args), _smooth_palm(*args, (.003, 0)))
        self.assertEqual(_smooth_palm(*args), _smooth_palm(*args, (0, .003)))

    def test_palm_jitter_and_independent_motion(self):
        tracker = HandTracker()
        tracker.convert(result(("Left", .25, .9), ("Right", .75, .9)), 0)
        for i in range(1, 31):
            raw = .25 + (-1)**i * .002
            frame = tracker.convert(result(("Left", raw, .9), ("Right", .75, .9)), 33*i)
            self.assertLess(abs(frame.left.palm_position[0] - .25), .001)
            self.assertEqual(frame.left.landmarks[0][0], raw)
            self.assertEqual(frame.right.movement_delta, (0, 0))

    def test_slow_motion_tracks_and_fast_motion_has_no_lag(self):
        tracker = HandTracker()
        tracker.convert(result(("Right", .3, .9)), 0)
        total = 0
        for i in range(1, 61):
            x = .3 + i * .001
            hand = tracker.convert(result(("Right", x, .9)), 33*i).right
            self.assertGreater(hand.movement_delta[0], 0)
            self.assertLess(abs(hand.palm_position[0] - x), .002)
            total += hand.movement_delta[0]
        self.assertAlmostEqual(total, hand.palm_position[0] - .3)
        fast = tracker.convert(result(("Right", .45, .9)), 2013).right
        self.assertAlmostEqual(fast.palm_position[0], .45)

    def test_elapsed_time_and_reset(self):
        def step(ms):
            tracker = HandTracker()
            tracker.convert(result(("Right", .5, .9)), 0)
            return tracker.convert(result(("Right", .504, .9)), ms).right

        self.assertLess(step(16).palm_position[0], step(66).palm_position[0])
        self.assertIsNone(step(501).movement_delta)
        tracker = HandTracker()
        tracker.convert(result(("Right", .5, .9)), 0)
        tracker.convert(result(), 33)
        hand = tracker.convert(result(("Right", .504, .9)), 66).right
        self.assertAlmostEqual(hand.palm_position[0], .504)
        self.assertIsNone(hand.movement_delta)

    def test_mirror_corrects_labels_without_reversing_motion(self):
        tracker = HandTracker()
        first = tracker.convert(result(("Left", .75, .9)), 10, mirrored=True)
        self.assertIsNone(first.left)
        self.assertEqual(first.right.handedness, "right")
        self.assertEqual(first.right.palm_position, (.75, .5))
        second = tracker.convert(result(("Left", .875, .9)), 30, mirrored=True)
        self.assertEqual(second.right.movement_delta, (.125, 0))

    def test_mirror_preserves_crossed_hands(self):
        frame = HandTracker().convert(result(("Right", .75, .9), ("Left", .25, .9)),
                                      10, mirrored=True)
        self.assertEqual(frame.left.handedness, "left")
        self.assertEqual(frame.left.palm_position, (.75, .5))
        self.assertEqual(frame.right.palm_position, (.25, .5))

    def test_sides_motion_and_missing_world(self):
        tracker = HandTracker()
        first = tracker.convert(result(("Left", 0.25, .9), ("Right", .75, .9)), 10)
        self.assertTrue(first.left.tracking_reset)
        self.assertIsNone(first.left.movement_delta)
        self.assertIsNone(first.left.fingers.index)
        self.assertEqual(len(first.right.landmarks), 21)
        second = tracker.convert(result(("Right", .5, .9), ("Left", .5, .9)), 20)
        self.assertEqual(second.right.movement_delta, (-.25, 0))
        self.assertEqual(second.left.movement_delta, (.25, 0))

    def test_loss_and_gap(self):
        tracker = HandTracker()
        detected = result(("Right", .25, .9))
        tracker.convert(detected, 1)
        self.assertIsNone(tracker.convert(result(), 2).right)
        self.assertIsNone(tracker.convert(detected, 3).right.movement_delta)
        self.assertTrue(tracker.convert(detected, 600).right.tracking_reset)
        with self.assertRaises(ValueError):
            tracker.convert(detected, 600)

    def test_uncertain_and_duplicate_labels(self):
        frame = HandTracker().convert(result(("Left", .1, .5), ("Right", .2, .7),
                                              ("Right", .75, .95)), 1)
        self.assertIsNone(frame.left)
        self.assertEqual(frame.right.palm_position, (.75, .5))

    def test_joint_angles(self):
        points = [(0, 0, 0)] * 21
        points[1:5] = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
        points[5:9] = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0)]
        fingers, angles = finger_shape(points)
        self.assertTrue(fingers.thumb)
        self.assertFalse(fingers.index)
        self.assertIsNone(fingers.middle)
        self.assertAlmostEqual(angles["index"][0], 90)
