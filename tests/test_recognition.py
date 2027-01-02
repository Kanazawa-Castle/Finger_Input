import unittest
from math import cos, radians, sin
from types import SimpleNamespace

from core.hand_state import FingerState
from core.recognition import HandTracker, _compact_fingers, _open_palm, finger_shape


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
    def test_compact_fist_requires_thumb_and_both_views_to_agree(self):
        world = [(x, y, 0) for x, y in open_palm_xy()]
        for tip in (8, 12, 16, 20):
            world[tip] = (world[tip][0], 85, 20)
        world[4] = (-20, 85, 20)
        points = [(x/800, y/400, 0) for x, y, z in world]
        uncertain = FingerState(True, None, False, True, False)

        def classify(size=(800, 400)):
            return _compact_fingers(uncertain, points, size, world)

        self.assertEqual(classify(), FingerState(False, False, False, False, False))
        self.assertEqual(classify((200, 100)), uncertain)
        world[4] = (-20, 85, 100)
        self.assertEqual(classify(), uncertain)
        world[4] = (-20, 85, 20)
        points[4] = (-90/800, 85/400, 0)
        self.assertEqual(classify(), uncertain)
        points[4] = (-20/800, 85/400, 0)
        world[20] = (36, 190, 0)
        self.assertEqual(classify(), uncertain)

    def test_peace_thumb_needs_extended_pair_and_folded_outer_fingers(self):
        world = [(x, y, 0) for x, y in open_palm_xy()]
        world[16], world[20], world[4] = (12, 88, 15), (36, 89, 15), (15, 90, 15)
        points = [(x/800, y/400, 0) for x, y, z in world]
        raised = FingerState(True, True, True, False, False)

        def classify():
            return _compact_fingers(raised, points, (800, 400), world)

        self.assertEqual(classify(), FingerState(False, True, True, False, False))
        world[8] = (-36, 110, 0)
        self.assertEqual(classify(), raised)
        world[8] = (-36, 190, 0)
        world[4] = (-70, 120, 0)
        self.assertEqual(classify(), raised)

    def test_oblique_peace_requires_separated_straight_fingers_in_both_views(self):
        world = [(x, y, 0) for x, y in open_palm_xy()]
        world[16], world[20], world[4] = (12, 88, 15), (36, 89, 15), (15, 90, 15)
        ambiguous = FingerState(None, True, None, False, False)
        for sign in (-1, 1):
            points = [(sign*y/800, x/400, 0) for x, y, z in world]
            points[8] = (sign*190/800, -70/400, 0)
            points[6] = (sign*130/800, -47/400, 0)
            points[7] = (sign*160/800, -59/400, 0)
            def classify():
                return _compact_fingers(ambiguous, points, (800, 400), world)

            self.assertEqual(classify(), FingerState(False, True, True, False, False))
            original = points[11]
            points[11] = (sign*115/800, 70/400, 0)
            self.assertEqual(classify(), ambiguous)
            points[11] = original
            points[8] = points[12]
            self.assertEqual(classify(), ambiguous)

    @staticmethod
    def base_bend(start, bend, *, view=0, tilt=0, spread=False, scale=1):
        world = [(x, y, 0) for x, y in open_palm_xy()]
        x, y, _ = world[start]
        for i in range(1, 4):
            offset = 30*i*sin(radians(bend))
            world[start+i] = (x + (offset if spread else 0), y + 30*i*cos(radians(bend)),
                              0 if spread else offset)
        s, c = sin(radians(tilt)), cos(radians(tilt))
        world = [(x, y*c+z*s, z*c-y*s) for x, y, z in world]
        return RecognitionTests.project_hand(world, view, scale)

    @staticmethod
    def project_hand(world, view, scale=1):
        s, c = sin(radians(view)), cos(radians(view))
        world = [(x*c-z*s, y, x*s+z*c) for x, y, z in world]
        sample = result(("Right", .5, .95))
        sample.hand_world_landmarks = [[SimpleNamespace(x=x*scale, y=y*scale, z=z*scale)
                                        for x, y, z in world]]
        sample.hand_landmarks = [[SimpleNamespace(x=.5+x/800, y=.8-y/400, z=z/800)
                                  for x, y, z in world]]
        return sample

    def test_base_flexion_distinguishes_spread_in_five_views(self):
        names = ("index", "middle", "ring", "pinky")
        for start, target in zip((5, 9, 13, 17), names):
            for view in (-90, -45, 0, 45, 90):
                for angle, spread in ((90, False), (75, False), (45, False), (35, True)):
                    for sign in (-1, 1):
                        with self.subTest(target=target, view=view, angle=sign*angle, spread=spread):
                            sample = self.base_bend(start, sign*angle, view=view, spread=spread,
                                                    scale=.001)
                            hand = HandTracker().convert(sample, 33, image_size=(800, 400)).right
                            for name in names:
                                self.assertIs(getattr(hand.fingers, name), name != target or angle < 70)
                            self.assertGreater(min(hand.finger_angles[target]), 179.99)

    def test_tilted_palm_does_not_overwrite_base_fold_or_delay_opening(self):
        for tilt in (43, 50, 55):
            tracker = HandTracker()
            for stamp, angle in ((0, 0), (33, 90), (66, 0)):
                sample = self.base_bend(9, angle, tilt=tilt)
                hand = tracker.convert(sample, stamp, image_size=(800, 400)).right
                self.assertIs(hand.fingers.middle, angle == 0)
                if stamp:
                    self.assertEqual(hand.movement_delta, (0, 0))

    def test_collapsed_palm_plane_cannot_establish_base_flexion(self):
        sample = self.base_bend(13, 90)
        world = sample.hand_world_landmarks[0]
        world[5].x = world[17].x = 0
        world[5].y, world[17].y = 60, 120
        self.assertTrue(HandTracker().convert(sample, 33).right.fingers.ring)

    @staticmethod
    def bent_hand(start, bend, *, view=0, segment=30, reverse=False):
        world = [(x, y, 0) for x, y in open_palm_xy()]
        for j, angle in enumerate((0, bend, 0 if reverse else 2*bend)):
            x, y, z = world[start+j]
            world[start+j+1] = (x, y+segment*cos(radians(angle)), z+segment*sin(radians(angle)))
        return RecognitionTests.project_hand(world, view)

    def test_two_bends_only_fold_the_target_finger_from_five_views(self):
        names = ("index", "middle", "ring", "pinky")
        for start, target in zip((5, 9, 13, 17), names):
            for view in (-90, -45, 0, 45, 90):
                for bend in (0, 45):
                    with self.subTest(target=target, view=view, bend=bend):
                        sample = self.bent_hand(start, bend, view=view)
                        hand = HandTracker().convert(sample, 33, image_size=(800, 400)).right
                        for name in names:
                            self.assertIs(getattr(hand.fingers, name), name != target or bend == 0)
                        for angle in hand.finger_angles[target]:
                            self.assertAlmostEqual(angle, 180-bend)

    def test_projected_straight_long_finger_keeps_3d_curl_but_not_zigzag(self):
        for reverse in (False, True):
            sample = self.bent_hand(9, 45, segment=38, reverse=reverse)
            hand = HandTracker().convert(sample, 33, image_size=(800, 400)).right
            self.assertIs(hand.fingers.middle, reverse)

    def test_curl_margin_is_short_lived_and_does_not_delay_opening(self):
        tracker = HandTracker()

        def ring(t, bend):
            sample = self.bent_hand(13, bend)
            return tracker.convert(sample, t, image_size=(800, 400)).right.fingers.ring

        self.assertTrue(ring(0, 37))
        self.assertFalse(ring(33, 40))
        self.assertFalse(ring(66, 37))
        self.assertTrue(ring(99, 0))
        self.assertFalse(ring(132, 40))
        self.assertTrue(ring(208, 37))
        self.assertFalse(ring(241, 40))
        tracker.convert(result(), 260)
        self.assertTrue(ring(274, 37))

    def test_projected_thumb_overlap_requires_consistent_depth(self):
        for depth in (0, 110, -110):
            sample = self.bent_hand(5, 0)
            for j in range(1, 5):
                x, y = -50+15*j, 10+20*j
                sample.hand_world_landmarks[0][j] = SimpleNamespace(x=x, y=y, z=depth*j/4)
                sample.hand_landmarks[0][j] = SimpleNamespace(x=.5+x/800, y=.8-y/400, z=0)
            hand = HandTracker().convert(sample, 33, image_size=(800, 400)).right
            self.assertIs(hand.fingers.thumb, depth != 0)

    def test_nonfinite_joint_is_unknown_without_changing_other_fingers(self):
        for value in (float("nan"), float("inf")):
            sample = self.bent_hand(13, 0)
            sample.hand_world_landmarks[0][15].z = value
            hand = HandTracker().convert(sample, 33, image_size=(800, 400)).right
            self.assertIsNone(hand.fingers.ring)
            self.assertNotIn("ring", hand.finger_angles)
            self.assertTrue(hand.fingers.pinky)

    def test_label_swap_preserves_motion_in_both_mirror_modes(self):
        for mirrored in (False, True):
            for x, y in ((.2, .8), (.8, .2)):
                with self.subTest(mirrored=mirrored, left=x):
                    tracker = HandTracker()
                    l, r = ("Right", "Left") if mirrored else ("Left", "Right")
                    tracker.convert(result((l, x, .9), (r, y, .9)), 0, mirrored=mirrored)
                    for i, t in enumerate((17, 50, 100), 1):
                        frame = tracker.convert(result((l, y-.03*i, .99), (r, x+.03*i, .95)),
                                                t, mirrored=mirrored)
                        self.assertAlmostEqual(frame.left.movement_delta[0], .03)
                        self.assertAlmostEqual(frame.right.movement_delta[0], -.03)
                        self.assertAlmostEqual(frame.right.landmarks[0][0], y-.03*i)

    def test_single_mislabeled_hand_does_not_take_over_missing_track(self):
        for label, x, kept, absent in (("Right", .2, "left", "right"),
                                       ("Left", .8, "right", "left")):
            tracker = HandTracker()
            tracker.convert(result(("Left", .2, .9), ("Right", .8, .9)), 0)
            for t in (33, 66, 99):
                frame = tracker.convert(result((label, x, .99)), t)
                self.assertIsNone(getattr(frame, absent))
                self.assertFalse(getattr(frame, kept).tracking_reset)

    def test_returning_duplicate_recovers_position_but_not_contact_history(self):
        for t in (66, 100, 101):
            tracker = HandTracker()
            tracker.convert(result(("Left", .2, .9), ("Right", .8, .9)), 0)
            tracker.convert(result(("Right", .8, .9)), 33)
            frame = tracker.convert(result(("Right", .22, .8), ("Right", .78, .9)), t)
            if t > 100:
                self.assertIsNone(frame.left)
                self.assertTrue(frame.right.tracking_reset)
            else:
                self.assertTrue(frame.left.tracking_reset)
                self.assertIsNone(frame.left.movement_delta)
                self.assertIsNone(frame.left.finger_contacts.thumb_index)
                self.assertFalse(frame.right.tracking_reset)

    def test_total_loss_clears_position_hint(self):
        tracker = HandTracker()
        tracker.convert(result(("Left", .2, .9), ("Right", .8, .9)), 0)
        tracker.convert(result(("Right", .8, .9)), 25)
        tracker.convert(result(), 50)
        frame = tracker.convert(result(("Right", .2, .8), ("Right", .8, .9)), 75)
        self.assertIsNone(frame.left)
        self.assertTrue(frame.right.tracking_reset)

    def test_motion_disambiguates_crossing_hands(self):
        tracker = HandTracker()
        tracker.convert(result(("Left", .39, .9), ("Right", .61, .9)), 0)
        tracker.convert(result(("Left", .47, .9), ("Right", .53, .9)), 33)
        frame = tracker.convert(result(("Right", .45, .9), ("Right", .55, .95)), 66)
        self.assertAlmostEqual(frame.left.palm_position[0], .55)
        self.assertAlmostEqual(frame.right.palm_position[0], .45)
        self.assertFalse(frame.right.tracking_reset)

    def test_two_tracks_survive_reversed_duplicate_labels(self):
        tracker = HandTracker()
        tracker.convert(result(("Left", .2, .9), ("Right", .8, .9)), 0)
        for t in (33, 66, 99):
            frame = tracker.convert(result(("Left", .78, .99), ("Left", .22, .7)), t)
            self.assertLess(frame.left.palm_position[0], .3)
            self.assertGreater(frame.right.palm_position[0], .7)
            self.assertFalse(frame.right.tracking_reset)
            self.assertFalse(frame.left.tracking_reset)

    def test_duplicate_without_clear_match_resets_remaining_hand(self):
        for t, x in ((33, .79), (150, .2)):
            tracker = HandTracker()
            tracker.convert(result(("Left", .2, .9), ("Right", .8, .9)), 0)
            frame = tracker.convert(result(("Right", x, .95), ("Right", .8, .9)), t)
            self.assertIsNone(frame.left)
            self.assertTrue(frame.right.tracking_reset)
            self.assertIsNone(frame.right.movement_delta)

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
