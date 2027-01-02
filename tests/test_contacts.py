import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from core.hand_state import FingerContacts, FingerState, HandState
from core.mock_data import MockFrames
from core.input_controller import InputController, Recorder
from mouse.handler import handle_mouse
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
    def test_duplicate_reset_does_not_inherit_sustained_pinch(self):
        tracker = HandTracker()
        for i in range(5):
            tracker.convert(detection(("Right", .2)), i * 33, image_size=(800, 400))
        frame = tracker.convert(detection(("Right", .5), ("Right", .2)), 165,
                                image_size=(800, 400))
        self.assertTrue(frame.right.tracking_reset)
        self.assertFalse(frame.right.finger_contacts.thumb_index)

    def test_depth_blends_at_old_pinch_boundary(self):
        from core.recognition import contact_distances
        coords = points(1)
        coords[0], coords[12] = (0, -1, 0), (1, 1, 0)
        coords[3], coords[7] = (-.2, 0, 0), (.5, 0, .8)
        samples = []
        for gap in (.18, .2199, .2201, .26):
            coords[8] = (gap, 0, .8)
            samples.append(contact_distances(coords)["thumb_index"])
        self.assertEqual(samples, sorted(samples))
        self.assertLess(samples[2] - samples[1], .002)
        self.assertLess(samples[0], .35)
        self.assertGreater(samples[-1], .44)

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

    def test_isolated_tip_jump_cannot_start_a_single_contact(self):
        for tip, pair in ((4, "thumb_index"), (8, "thumb_index"), (12, "thumb_middle")):
            with self.subTest(tip=tip):
                sample = detection(("Right", 1))
                world = sample.hand_world_landmarks[0]
                world[0].x, world[0].y = 0, -1
                world[9].x = 0
                world[8 if tip == 4 else tip].x = .1
                world[tip].x = -.15
                world[tip - 3].x = 0
                world[tip - 2].x = .1
                world[tip - 1].x = .2
                tracker = HandTracker()

                def read(t):
                    return tracker.convert(sample, t, image_size=(640, 480)).right.finger_contacts

                # Only the tip moves to the contact point, far from the preceding joints.
                world[tip - 2].y, world[tip - 1].y = .35, .75
                self.assertIsNone(getattr(read(33), pair))
                world[tip - 2].y, world[tip - 1].y = 0, 0
                self.assertTrue(getattr(read(66), pair))
                world[tip - 2].y, world[tip - 1].y = .35, .75
                self.assertTrue(getattr(read(99), pair))  # ongoing drag
                world[8].x, world[12].x = 1, 1
                self.assertFalse(getattr(read(132), pair))
                world[8].x, world[12].x = .1, .1
                both = read(165)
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

    @staticmethod
    def pinch_frame(tip, distance, gap, other_distance=1, other_gap=.8):
        result = detection(("Right", 1))
        other = 12 if tip == 8 else 8
        world = result.hand_world_landmarks[0]
        world[tip].x, world[other].x = distance, other_distance
        pixels = [SimpleNamespace(x=.5, y=.5, z=0) for _ in range(21)]
        pixels[0].y = .75
        pixels[tip].x, pixels[other].x = .5 + gap / 8, .5 + other_gap / 8
        result.hand_landmarks = [pixels]
        return result

    def test_competing_fingertips_do_not_start_wrong_button(self):
        for tip, pair, other in ((8, "thumb_index", "thumb_middle"),
                                 (12, "thumb_middle", "thumb_index")):
            tracker = HandTracker()
            for i, sample in enumerate([self.pinch_frame(tip, 1, .8)] +
                                       [self.pinch_frame(tip, .25, .32, .39, .10)] * 19):
                hand = tracker.convert(sample, i * 33, image_size=(800, 400)).right
                if i:
                    self.assertIsNone(getattr(hand.finger_contacts, pair))
                    self.assertFalse(getattr(hand.finger_contacts, other))
            clear = self.pinch_frame(tip, .8, .8, .23, .1)
            hand = tracker.convert(clear, 660, image_size=(800, 400)).right
            self.assertTrue(getattr(hand.finger_contacts, other))
            self.assertFalse(getattr(hand.finger_contacts, pair))

    def test_clustered_tips_block_onset_but_not_drag_or_scroll(self):
        tracker = HandTracker()
        pose = FingerState(index=None, middle=False, ring=False, pinky=True)

        def sample(t, other_distance, other_gap):
            result = self.pinch_frame(8, .17, .08, other_distance, other_gap)
            with patch("core.recognition.finger_shape", return_value=(pose, None)):
                return tracker.convert(result, t, image_size=(800, 400)).right.finger_contacts

        self.assertIsNone(sample(0, .58, .18).thumb_index)
        self.assertTrue(sample(33, .8, .7).thumb_index)
        self.assertTrue(sample(66, .58, .18).thumb_index)
        both = sample(99, .2, .18)
        self.assertTrue(both.thumb_index and both.thumb_middle)

    def test_visible_opening_releases_single_contact_only_after_confirmation(self):
        for tip, pair in ((8, "thumb_index"), (12, "thumb_middle")):
            tracker = HandTracker()

            def sample(t, distance, gap):
                frame = tracker.convert(self.pinch_frame(tip, distance, gap), t,
                                        image_size=(800, 400))
                return getattr(frame.right.finger_contacts, pair)

            self.assertTrue(sample(0, .2, .12))
            self.assertTrue(sample(33, .38, .26))
            self.assertTrue(sample(66, .2, .12))
            self.assertTrue(sample(99, .38, .12))
            self.assertTrue(sample(132, .38, .12))
            self.assertTrue(sample(250, .38, .26))
            self.assertFalse(sample(283, .38, .26))
            self.assertFalse(sample(316, .37, .25))
            self.assertTrue(sample(349, .2, .12))
            self.assertFalse(sample(382, .45, .32))

    def test_sustained_index_pinch_bridges_one_depth_spike(self):
        for next_gap, expected in ((.2, True), (.40, False), (.5, False)):
            with self.subTest(next_gap=next_gap):
                tracker = HandTracker()

                def read(t, distance):
                    return tracker.convert(self.pinch_frame(8, distance, .16), t,
                                           image_size=(800, 400)).right

                for t in range(0, 165, 33):
                    self.assertTrue(read(t, .2).finger_contacts.thumb_index)
                spike = read(165, .5)
                self.assertTrue(spike.finger_contacts.thumb_index)
                self.assertAlmostEqual(spike.contact_distances["thumb_index"], .5)
                self.assertIs(read(198, next_gap).finger_contacts.thumb_index, expected)

    def test_depth_guard_does_not_delay_clear_or_unconfirmed_releases(self):
        for count, elapsed, distance, gap, middle in (
                (2, 33, .5, .16, 1), (5, 80, .5, .16, 1),
                (5, 33, .5, .30, 1), (5, 33, .7, .16, 1), (5, 33, .5, .8, .2)):
            tracker = HandTracker()
            for i in range(count):
                tracker.convert(self.pinch_frame(8, .2, .16), i * 33, image_size=(800, 400))
            result = self.pinch_frame(8, distance, gap, middle, .1 if middle == .2 else .8)
            hand = tracker.convert(result, i * 33 + elapsed, image_size=(800, 400)).right
            self.assertFalse(hand.finger_contacts.thumb_index)
            self.assertIs(hand.finger_contacts.thumb_middle, middle == .2)

    def test_switch_checks_new_finger_without_reassigning_contact(self):
        for tip, pair, other in ((8, "thumb_index", "thumb_middle"),
                                 (12, "thumb_middle", "thumb_index")):
            for gap, expected in ((.8, None), (.1, True)):
                tracker = HandTracker()
                tracker.convert(self.pinch_frame(tip, .2, .12), 0, image_size=(800, 400))
                result = self.pinch_frame(tip, .5, .8, .2, gap)
                state = tracker.convert(result, 33, image_size=(800, 400)).right.finger_contacts
                self.assertFalse(getattr(state, pair))
                self.assertIs(getattr(state, other), expected)

    def test_clear_projected_opening_releases_in_band_on_same_frame(self):
        for tip, pair in ((8, "thumb_index"), (12, "thumb_middle")):
            for distance, gap, expected in ((.4, .55, False), (.4, .26, True), (.2, .55, True)):
                tracker = HandTracker()
                tracker.convert(self.pinch_frame(tip, .2, .12), 0, image_size=(800, 400))
                result = self.pinch_frame(tip, distance, gap)
                state = tracker.convert(result, 33, image_size=(800, 400)).right.finger_contacts
                self.assertIs(getattr(state, pair), expected)

    def test_spike_after_borderline_pinch_requires_two_close_samples(self):
        for last, before, now, expected in ((.38, .15, .16, True), (.41, .15, .16, False),
                                            (.38, .21, .16, False), (.2, .12, .21, False)):
            tracker = HandTracker()
            for i in range(5):
                tracker.convert(self.pinch_frame(8, .2, .12), i*33, image_size=(800, 400))
            tracker.convert(self.pinch_frame(8, last, before), 165, image_size=(800, 400))
            spike = self.pinch_frame(8, .5, now)
            state = tracker.convert(spike, 198, image_size=(800, 400)).right
            self.assertIs(state.finger_contacts.thumb_index, expected)
            self.assertAlmostEqual(state.contact_distances["thumb_index"], .5)
            again = tracker.convert(spike, 231, image_size=(800, 400)).right
            self.assertFalse(again.finger_contacts.thumb_index)

    def test_recorder_drag_survives_depth_spike_and_drops_once(self):
        tracker = HandTracker()
        log = Recorder()
        io = self.enterContext(InputController(log))
        io.set_mode("mouse")
        peace = FingerState(False, True, True, False, False)
        sequence = ([(1, .8)]*3 + [(.2, .12)]*7
                    + [(.38, .15), (.5, .16), (.2, .13), (.4, .55)])
        actions = []
        for i, (distance, gap) in enumerate(sequence):
            result = self.pinch_frame(8, distance, gap)
            for point in result.hand_landmarks[0]:
                point.x += max(0, i-7)*.025
            frame = tracker.convert(result, i*33, image_size=(800, 400))
            if i < 3:
                frame = replace(frame, right=replace(frame.right, fingers=peace))
            if io.update(frame, camera_connected=True):
                actions.append(handle_mouse(frame, io))
        self.assertEqual(actions[-5:], ["DRAG"]*4 + ["DROP"])
        self.assertEqual([e for e in log.events if e[0] != "mouse_move"],
                         [("mouse_press", "left"), ("mouse_release", "left")])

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
