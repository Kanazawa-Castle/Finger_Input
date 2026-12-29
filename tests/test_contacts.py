import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core.hand_state import FingerContacts, FingerState, HandState
from core.mock_data import MockFrames
from core.recognition import CONTACT_TIPS, HandTracker, finger_contacts


def points(index_gap=0.1, scale=1):
    coords = [(scale, 0, 0)] * 21
    coords[3] = coords[4] = coords[5] = (0, 0, 0)
    coords[8] = (index_gap * scale, 0, 0)
    return coords


def detection(*hands):
    world = [[SimpleNamespace(x=x, y=y, z=z) for x, y, z in points(gap)]
             for side, gap in hands]
    labels = [[SimpleNamespace(category_name=side, score=.95)] for side, gap in hands]
    return SimpleNamespace(handedness=labels, hand_landmarks=world, hand_world_landmarks=world)


class Contacts(unittest.TestCase):
    def test_each_pair_and_scale(self):
        for pair, tip in CONTACT_TIPS.items():
            for scale in (.05, .1):
                coords = points(.6, scale)
                coords[tip] = (.2 * scale, 0, 0)
                actual = finger_contacts(coords)
                for name in CONTACT_TIPS:
                    self.assertIs(getattr(actual, name), name == pair)

    def test_missing_and_invalid(self):
        self.assertEqual(finger_contacts([]), FingerContacts())
        self.assertEqual(finger_contacts(points(scale=0)), FingerContacts())
        self.assertIsNone(finger_contacts(points(float("nan"))).thumb_index)

    def test_independent_hands_and_reset(self):
        tracker = HandTracker()
        tracker.convert(detection(("Left", .2), ("Right", .5)), 10)
        mid = detection(("Right", .40), ("Left", .40))
        frame = tracker.convert(mid, 40)
        self.assertIs(frame.left.finger_contacts.thumb_index, True)
        self.assertIs(frame.right.finger_contacts.thumb_index, False)
        tracker.convert(detection(), 80)
        self.assertIsNone(tracker.convert(mid, 100).left.finger_contacts.thumb_index)
        tracker.convert(detection(("Left", .1)), 130)
        self.assertIsNone(tracker.convert(mid, 700).left.finger_contacts.thumb_index)

    def test_thresholds_and_simultaneous_contacts(self):
        coords = points(.35)
        coords[12] = (0, .2, 0)
        on = finger_contacts(coords)
        self.assertTrue(on.thumb_index and on.thumb_middle)
        self.assertFalse(finger_contacts(points(.44), on).thumb_index)

    def test_depth_noise_and_overlap(self):
        coords = points()
        coords[8] = (.24, 0, .30)
        self.assertTrue(finger_contacts(coords).thumb_index)
        coords[8] = (0, 0, .8)
        self.assertFalse(finger_contacts(coords).thumb_index)

    def test_opposing_pinch_with_depth_noise(self):
        for pair, tip in CONTACT_TIPS.items():
            with self.subTest(pair=pair):
                coords = points(1)
                coords[0] = (0, -1, 0)
                coords[20 if tip != 20 else 16] = (1, 1, 0)
                coords[3] = (-.2, 0, 0)
                coords[tip - 1] = (.3, 0, .8)
                coords[tip] = (.1, 0, .8)
                actual = finger_contacts(coords)
                self.assertIs(getattr(actual, pair), tip in (8, 12))

    def test_pinch_guards_and_release(self):
        coords = points(1)
        coords[0] = (0, -1, 0)
        coords[3] = (-.2, 0, 0)
        coords[7], coords[8] = (.3, 0, .8), (.1, 0, .8)
        self.assertFalse(finger_contacts(coords).thumb_index)  # closed hand
        coords[12] = (1, 1, 0)
        on = finger_contacts(coords)
        self.assertTrue(on.thumb_index)
        coords[7] = (-.5, 0, .8)  # parallel fingertips
        self.assertFalse(finger_contacts(coords, on).thumb_index)
        coords[7], coords[8] = (.3, 0, 1.1), (.1, 0, 1.1)
        self.assertFalse(finger_contacts(coords, on).thumb_index)
        coords[7], coords[8] = (.5, 0, .8), (.3, 0, .8)
        self.assertFalse(finger_contacts(coords, on).thumb_index)

    def test_pixel_pinch_is_optional_and_releases_without_delay(self):
        for name, tip, free in (("thumb_index", 8, 12), ("thumb_middle", 12, 8)):
            with self.subTest(name=name):
                result = detection(("Right", 1))
                result.hand_world_landmarks[0][tip].x = .6
                pixels = [SimpleNamespace(x=.5, y=.5, z=0) for _ in range(21)]
                result.hand_landmarks = [pixels]
                pixels[0].y = .75
                pixels[3].x = .45
                pixels[tip - 1].x = .56
                pixels[tip].x = .52
                pixels[free].x = .7
                tracker = HandTracker()

                def contact(t, size):
                    hand = tracker.convert(result, t, image_size=size).right
                    return getattr(hand.finger_contacts, name)

                self.assertFalse(contact(1, None))
                self.assertFalse(contact(2, (200, 100)))  # palm under 40 px
                self.assertTrue(contact(3, (800, 400)))
                self.assertFalse(contact(4, (1200, 400)))  # same normalized gap, wider image
                pixels[free].x = .51
                self.assertFalse(contact(5, (800, 400)))
                pixels[free].x = .7
                result.hand_world_landmarks[0][free].x = .1
                self.assertFalse(contact(6, (800, 400)))  # no extra simultaneous contact

    def test_grip_suppresses_only_new_single_contact(self):
        grip = FingerState(index=False, middle=False, ring=False, pinky=False)
        pinch = FingerState(index=False, middle=True, ring=False, pinky=False)
        tracker = HandTracker()

        def sample(t, pose, index=.2, middle=1):
            result = detection(("Right", index))
            result.hand_world_landmarks[0][12].x = middle
            with patch("core.recognition.finger_shape", return_value=(pose, None)):
                return tracker.convert(result, t, image_size=(640, 480)).right.finger_contacts

        self.assertIsNone(sample(33, grip).thumb_index)
        self.assertIsNone(sample(66, grip).thumb_index)
        self.assertTrue(sample(99, pinch).thumb_index)
        self.assertTrue(sample(132, grip).thumb_index)
        self.assertFalse(sample(165, grip, 1).thumb_index)
        self.assertIsNone(sample(198, grip, 1, .2).thumb_middle)
        both = sample(231, grip, .2, .2)
        self.assertTrue(both.thumb_index and both.thumb_middle)

    def test_conflicting_image_gap_does_not_start_contact(self):
        result = detection(("Right", .2))
        pixels = [SimpleNamespace(x=.5, y=.5, z=0) for _ in range(21)]
        result.hand_landmarks = [pixels]
        pixels[0].y = .75
        pixels[8].x = .6
        tracker = HandTracker()
        hand = tracker.convert(result, 33, image_size=(800, 400)).right
        self.assertIsNone(hand.finger_contacts.thumb_index)
        self.assertLess(hand.contact_distances["thumb_index"], .35)
        pixels[8].x = .52
        hand = tracker.convert(result, 66, image_size=(800, 400)).right
        self.assertTrue(hand.finger_contacts.thumb_index)

    def test_pad_contact_and_distance_output(self):
        coords = points(.40)
        coords[7] = (.20, 0, 0)
        self.assertTrue(finger_contacts(coords).thumb_index)
        frame = HandTracker().convert(detection(("Right", .33)), 10)
        self.assertAlmostEqual(frame.right.contact_distances["thumb_index"], .33)
        self.assertTrue(frame.right.finger_contacts.thumb_index)

    def test_mock(self):
        hand = HandState("right", finger_contacts=FingerContacts(thumb_ring=True))
        frame = MockFrames().next(right=hand)
        self.assertTrue(frame.right.finger_contacts.thumb_ring)
        self.assertIsNone(frame.right.finger_contacts.thumb_middle)
