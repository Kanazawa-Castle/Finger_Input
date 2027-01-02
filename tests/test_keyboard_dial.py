import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from math import cos, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory

from core.hand_state import FingerState, HandState
from core.input_controller import InputController, Recorder
from core.keyboard import CELLS, KeyboardDecoder
from core.keyboard_dial import DIAL, palm_angle
from core.keyboard_fingers import refine_fingers
from core.mock_data import MockFrames

OPEN = "11111"
SINGLE = ("01111", "10111", "11011", "11101", "11110")
THREE = ("?01?1", "?10?1", "?11?0", "?00?1", "?10?0")
EXPECTED = ("dzbpf", "kstnh", "aiueo", "myrwg", ("space", "backspace", "enter", "left", "right"))
CAMERA = all(find_spec(name) for name in ("cv2", "mediapipe", "PIL"))


def left(angle, bits=OPEN, aspect=16/9, size=0.18):
    states = {"1": True, "0": False, "?": None}
    fingers = FingerState(*(states[bit] for bit in bits))
    points = [(0.52, 0.63, 0)] * 21
    points[9] = (0.52 + size*sin(radians(angle))/aspect, 0.63 - size*cos(radians(angle)), 0)
    return HandState("left", fingers, landmarks=tuple(points))


def measured(angle=0, aspect=16/9, size=0.18, *, thumb_in=False, index_in=False):
    """Straight thumb joints and ambiguous index, with separately measured fingertips."""
    hand = left(angle, "1?111", aspect, size)
    points = list(hand.landmarks)
    c, s = cos(radians(angle)), sin(radians(angle))
    for i, (x, y) in {
        4: (-0.1 if thumb_in else -0.93, 0.62),
        5: (-0.4, 0.94), 17: (0.4, 0.94),
        6: (-0.4, 1.32), 7: (-0.4, 1.56), 8: (-0.4, 1.05 if index_in else 1.8),
    }.items():
        points[i] = (0.52 + size*(x*c + y*s)/aspect, 0.63 + size*(x*s - y*c), 0)
    return replace(hand, landmarks=tuple(points),
                   finger_angles={"index": (137., 164.), "thumb": (165., 168.)})


class TestLeftDial(unittest.TestCase):
    def setUp(self):
        self.frames = MockFrames()
        self.log = Recorder()
        self.io = self.enterContext(InputController(self.log))
        self.io.set_mode("keyboard")
        self.decoder = KeyboardDecoder(hands=DIAL)

    def feed(self, angle=0, bits=OPEN, ms=33, **kwargs):
        hand = left(angle, bits, **kwargs) if angle is not None else None
        return self.feed_hand(hand, ms, kwargs.get("aspect", 16/9))

    def feed_hand(self, hand, ms=33, aspect=16/9):
        frame = self.frames.next(left=hand, step_ms=ms)
        if self.io.update(frame):
            return self.decoder.process(frame, self.io, aspect=aspect)
        self.decoder.tracking_lost(frame.timestamp_ms, left=frame.left, aspect=aspect)
        return None

    def arm(self, center=0, bits=OPEN):
        self.feed(center, "00000")
        self.feed(center, bits)
        self.feed(center, bits, self.decoder.arm_ms-1)
        self.assertFalse(self.decoder.armed)
        self.feed(center, bits, 1)
        self.assertTrue(self.decoder.armed)

    def tap(self, angle, bits, key):
        self.feed(angle)
        self.feed(angle, ms=80)
        self.assertIsNone(self.feed(angle, bits))
        self.assertEqual(self.decoder.candidate_key, key)
        self.assertIsNone(self.feed(angle, bits, self.decoder.dial_hold_ms-1))
        self.assertEqual(self.feed(angle, bits, 1), key)
        self.assertIsNone(self.feed(angle, bits, 300))

    def test_all_25_keys_both_finger_modes(self):
        for count, shapes in ((5, SINGLE), (3, THREE)):
            self.decoder.set_dial_fingers(count)
            self.arm(center=9, bits=OPEN if count == 5 else "?11?1")
            for i, row in enumerate(EXPECTED):
                for bits, key in zip(shapes, row):
                    with self.subTest(count=count, key=key):
                        self.tap(9 + (2-i)*20, bits, key)
        expected = [(action, key) for row in EXPECTED for key in row
                    for action in ("key_press", "key_release")]
        self.assertEqual(self.log.events, expected*2)

    def test_aspect_distance_calibration_and_wraparound(self):
        for aspect in (1, 4/3, 16/9):
            for size in (0.08, 0.3):
                self.assertAlmostEqual(palm_angle(left(-27, aspect=aspect, size=size), aspect), -27)
        self.arm(175)
        self.tap(-165, SINGLE[0], "k")
        self.assertAlmostEqual(self.decoder.dial.angle, 20)

    def test_refine_uses_relative_positions_and_preserves_source(self):
        for aspect, angle, size in ((1, 40, 0.08), (4/3, 0, 0.25), (16/9, -40, 0.15)):
            for thumb_in, index_in in ((True, False), (False, True), (False, False)):
                hand = measured(angle, aspect, size, thumb_in=thumb_in, index_in=index_in)
                result = refine_fingers(hand, aspect)
                self.assertIs(result.fingers.thumb, not thumb_in)
                self.assertIs(result.fingers.index, not index_in)
                self.assertIs(hand.fingers.thumb, True)
                self.assertIsNone(hand.fingers.index)
        hand = measured()
        hand = replace(hand, fingers=replace(hand.fingers, thumb=None))
        self.assertIs(refine_fingers(hand, 16/9).fingers.thumb, True)
        for incomplete in (replace(hand, finger_angles=None), replace(hand, landmarks=None),
                           replace(hand, landmarks=((0, 0, 0),)*21),
                           replace(hand, finger_angles={"index": (float("nan"), 161.)})):
            self.assertIs(refine_fingers(incomplete, 16/9), incomplete)

    def test_thumb_and_index_with_camera_geometry(self):
        self.arm()
        self.feed_hand(measured(thumb_in=True))
        self.assertEqual(self.feed_hand(measured(thumb_in=True), 90), "a")
        self.assertFalse(self.decoder.recognized_frame.left.fingers.thumb)
        self.feed_hand(measured())
        self.feed_hand(measured(index_in=True), 40)
        self.assertEqual(self.feed_hand(measured(index_in=True), 90), "i")
        self.assertFalse(self.decoder.recognized_frame.left.fingers.index)
        self.assertEqual(self.log.events, [("key_press", "a"), ("key_release", "a"),
                                           ("key_press", "i"), ("key_release", "i")])

    def test_brief_unknown_preserves_hold_but_never_confirms(self):
        self.arm()
        self.feed(0, SINGLE[1])
        self.feed(0, SINGLE[1], 70)
        self.assertIsNone(self.feed(0, "1?111", 40))
        self.assertEqual(self.decoder.candidate_key, "i")
        self.assertEqual(self.log.events, [])
        self.assertEqual(self.feed(0, SINGLE[1], 25), "i")

    def test_contradiction_and_expired_gap_restart_timer(self):
        self.arm()
        self.feed(0, SINGLE[1])
        self.feed(0, "0?111", 30)
        self.assertIsNone(self.decoder.candidate_key)
        self.feed(0, SINGLE[1])
        self.feed(0, SINGLE[1], 70)
        self.feed(0, "1?111", 45)
        self.assertIsNone(self.feed(0, SINGLE[1], 56))
        self.assertIsNone(self.feed(0, SINGLE[1], self.decoder.dial_hold_ms-1))
        self.assertEqual(self.feed(0, SINGLE[1], 1), "i")

    def test_turn_during_bend_commits_only_new_group(self):
        self.arm()
        self.feed(20, SINGLE[1])
        self.assertEqual(self.decoder.candidate_key, "s")
        self.feed(40, SINGLE[1], 45)
        self.assertEqual(self.decoder.candidate_key, "z")
        self.assertIsNone(self.feed(40, SINGLE[1], self.decoder.dial_hold_ms-1))
        self.assertEqual(self.feed(40, SINGLE[1], 1), "z")
        self.assertEqual(self.log.events, [("key_press", "z"), ("key_release", "z")])

    def test_turn_during_bend_at_different_camera_rates(self):
        for fps in (15, 20, 30, 60):
            with self.subTest(fps=fps):
                self.decoder.reset()
                self.log.events.clear()
                self.arm()
                step = round(1000 / fps)
                for angle in (0, 9, 20):
                    self.assertIsNone(self.feed(angle, SINGLE[1], step))
                self.assertEqual(self.decoder.candidate_key, "s")
                for _ in range(10):
                    self.feed(20, SINGLE[1], step)
                self.assertEqual(self.log.events, [("key_press", "s"), ("key_release", "s")])

    def test_fast_change_after_one_open_frame(self):
        self.arm()
        self.tap(0, SINGLE[1], "i")
        for opened, delay, pose, key in ((OPEN, 16, SINGLE[2], "u"), ("?1111", 33, SINGLE[1], "i")):
            self.feed(0, opened, delay)
            self.assertIsNone(self.feed(0, pose, delay))
            self.assertIsNone(self.feed(0, pose, self.decoder.dial_hold_ms-1))
            self.assertEqual(self.feed(0, pose, 1), key)

    def test_obscured_pressed_finger_cannot_release_key(self):
        self.arm()
        self.tap(0, SINGLE[1], "i")
        for bits in ("1?111", "1?111", SINGLE[1], SINGLE[1]):
            self.assertIsNone(self.feed(0, bits, 100))
        self.assertEqual(self.log.events, [("key_press", "i"), ("key_release", "i")])

    def test_reopen_after_shaking_tolerates_one_unrelated_unknown(self):
        self.arm()
        self.tap(0, SINGLE[1], "i")
        self.feed(None, ms=300)
        for bits in ("1?111", "1?111", SINGLE[1], SINGLE[1], "??111", "??111"):
            self.feed(40, bits, 120)
            self.assertFalse(self.decoder.armed)
        for angle in (40, 20, 0, -20, -40):
            self.feed(angle, "?1111")
        self.assertTrue(self.decoder.armed)
        self.assertEqual(self.decoder.dial.group, 4)
        self.assertEqual(self.log.events, [("key_press", "i"), ("key_release", "i")])
        self.assertIsNone(self.feed(-20, SINGLE[1]))
        self.assertEqual(self.feed(-20, SINGLE[1], 90), "y")

    def test_fist_with_obscured_thumb_does_not_block_the_next_key(self):
        self.arm()
        self.feed(0, "?0000")
        self.feed(20, "?1111")
        self.feed(40, "?1111")
        self.assertIsNone(self.feed(40, SINGLE[1]))
        self.assertEqual(self.feed(40, SINGLE[1], 90), "z")

    def test_hidden_bent_finger_does_not_revive_a_cancelled_turn(self):
        self.arm()
        self.feed(0, SINGLE[1])
        self.feed(20, SINGLE[1], 160)
        self.assertEqual(self.decoder.dial.status, "drift")
        for bits in ("1?111", "1?111", SINGLE[1], SINGLE[1]):
            self.feed(20, bits, 100)
        self.assertFalse(self.log.events)
        self.tap(20, SINGLE[1], "s")

    def test_repeated_turns_follow_palm_while_input_is_blocked(self):
        self.arm()
        self.tap(0, SINGLE[0], "a")
        # A held key, missing fingers, an invalid chord, and a fist must
        # never freeze the displayed row or turn rotation into repeated keys.
        for pose in (SINGLE[0], "0?111", "??111", "00111", "10000"):
            for angle, group in [(40, 0), (0, 2), (-40, 4), (0, 2)] * 5:
                self.assertIsNone(self.feed(angle, pose))
                self.assertEqual(self.decoder.dial.group, group)
                self.assertIsNone(self.decoder.candidate_key)
        self.assertEqual(self.log.events, [("key_press", "a"), ("key_release", "a")])
        self.tap(40, SINGLE[1], "z")

    def test_unrecognized_pose_does_not_create_a_drift_lock(self):
        self.arm()
        for pose in ("??111", "0?111", "00111"):
            for angle, group in ((0, 2), (20, 1), (-20, 3), (40, 0)):
                self.assertIsNone(self.feed(angle, pose, 200))
                self.assertEqual(self.decoder.dial.group, group)
            self.assertFalse(self.decoder.dial.locked)
        self.assertFalse(self.log.events)

    def test_unusable_palm_angle_reopens_without_losing_zero(self):
        self.arm(center=11)
        self.feed(11, SINGLE[1])
        self.feed(11, size=0)
        self.assertFalse(self.decoder.armed)
        for angle in (31, 51, 31, 11, -9, -29):
            self.feed(angle)
        self.assertTrue(self.decoder.armed)
        self.assertAlmostEqual(self.decoder.dial.zero, 11)
        self.assertEqual(self.decoder.dial.group, 4)
        self.assertFalse(self.log.events)

    def test_speed_limits_and_switching_layouts(self):
        self.assertEqual(self.decoder.arm_ms, 90)
        self.assertEqual(self.decoder.dial_hold_ms, 80)
        self.decoder.set_hands(1)
        self.assertEqual(self.decoder.arm_ms, 0)
        self.decoder.set_hands(DIAL)
        self.arm()
        self.feed(0, SINGLE[1])
        self.decoder.adjust_dial_hold(-20)
        self.assertEqual(self.decoder.dial_hold_ms, 70)
        self.assertIsNone(self.decoder.candidate_key)
        self.feed(0, SINGLE[1])
        self.assertIsNone(self.feed(0, SINGLE[1], 69))
        self.assertEqual(self.feed(0, SINGLE[1], 1), "i")
        self.decoder.adjust_dial_hold(-1000)
        self.assertEqual(self.decoder.dial_hold_ms, 70)
        self.decoder.adjust_dial_hold(1000)
        self.assertEqual(self.decoder.dial_hold_ms, 300)
        for invalid in (69, 301):
            with self.assertRaises(ValueError):
                KeyboardDecoder(dial_hold_ms=invalid)

    def test_first_sweep_tracks_all_groups_and_accepts_the_first_key(self):
        for angle in (40, 20, 0, -20, -40, -20, 0, 20, 40):
            self.assertIsNone(self.feed(angle))
            self.assertEqual(self.decoder.dial.group, 2 - angle//20)
        self.assertTrue(self.decoder.armed)
        self.assertEqual(self.decoder.dial.zero, 0)
        self.assertIsNone(self.feed(40, SINGLE[1]))
        self.assertEqual(self.feed(40, SINGLE[1], 80), "z")
        self.assertEqual(self.log.events, [("key_press", "z"), ("key_release", "z")])

    def test_first_detections_can_preview_but_cannot_arm_or_type(self):
        for angle in (40, -40, 20, -20):
            self.feed(angle)
            self.assertEqual(self.decoder.dial.group, 2 - angle//20)
            self.feed(None)
            self.assertEqual(self.decoder.dial.group, 2 - angle//20)
        for angle, bits in ((40, "??111"), (-40, SINGLE[0]), (20, SINGLE[0]), (0, "00000")):
            self.feed(angle, bits, 200)
            self.assertEqual(self.decoder.dial.group, 2 - angle//20)
            self.assertFalse(self.decoder.armed)
            self.assertIsNone(self.decoder.candidate_code)
        self.arm(center=25)
        self.assertEqual(self.decoder.dial.group, 2)
        self.assertAlmostEqual(self.decoder.dial.zero, 25)
        self.assertFalse(self.log.events)

    def test_calibration_tolerates_one_obscured_finger_but_not_bends(self):
        self.feed()
        self.feed()
        self.feed(15, ms=self.decoder.arm_ms-1)
        self.assertFalse(self.decoder.armed)
        self.feed(15, "0?111", 200)
        self.feed(15, "??111", 200)
        self.feed(15, "?1111", 200)
        self.assertFalse(self.decoder.armed)
        self.feed(15, "1?111", 200)
        self.assertTrue(self.decoder.armed)
        self.assertAlmostEqual(self.decoder.dial.zero, 15)
        self.assertEqual(self.log.events, [])

    def test_right_hand_alone_never_arms_or_types(self):
        for bits in (OPEN, OPEN, OPEN, SINGLE[0], SINGLE[0]):
            frame = self.frames.next(right=replace(left(0, bits), handedness="right"), step_ms=300)
            if self.io.update(frame):
                self.decoder.process(frame, self.io)
        self.assertFalse(self.decoder.armed)
        self.assertEqual(self.log.events, [])

    def test_center_and_rotate_before_focus_without_sending_any_keys(self):
        for angle, bits in ((0, OPEN), (0, OPEN), (0, OPEN), (20, "?1111"),
                            (20, SINGLE[1]), (20, SINGLE[1])):
            frame = self.frames.next(left=left(angle, bits), step_ms=200)
            if self.io.update(frame):
                self.assertIsNone(self.decoder.process(frame, None, aspect=16/9))
                if angle == 20:
                    self.assertEqual(self.decoder.dial.group, 1)
        self.assertIsNone(self.decoder.candidate_key)
        self.assertEqual(self.log.events, [])
        self.decoder.reset(keep_center=True)
        self.assertTrue(self.decoder.armed)
        self.assertIsNone(self.feed(20, SINGLE[1]))
        self.assertEqual(self.feed(20, SINGLE[1], 90), "s")
        self.assertEqual(self.log.events, [("key_press", "s"), ("key_release", "s")])

    def test_hysteresis_lock_and_drift_reject(self):
        self.arm()
        for angle, index in [(11, 2), (13, 1), (9, 1), (7, 2), (-11, 2), (-13, 3),
                             (-31, 3), (-33, 4), (-29, 4), (-27, 3), (-9, 3)]:
            self.feed(angle)
            self.assertEqual(self.decoder.dial.group, index)
        self.feed(-9, SINGLE[1])
        self.assertEqual(self.feed(-5, SINGLE[1], 200), "y")
        self.assertEqual(self.decoder.confirmed_code, ("04", "2"))
        self.feed(20)
        self.assertIsNone(self.decoder.confirmed_code)
        self.feed(20, ms=90)
        self.feed(20, SINGLE[2])
        self.feed(35, SINGLE[2], 200)
        self.feed(20, SINGLE[2], 300)
        self.assertIsNone(self.decoder.candidate_key)
        self.assertEqual(self.log.events, [("key_press", "y"), ("key_release", "y")])

    def test_outer_keys_survive_wrist_movement_during_bend(self):
        for side, key in ((-1, "space"), (1, "d")):
            for angles in ((44, 52, 58, 60, 58), (36, 31, 27, 28, 28)):
                with self.subTest(side=side, angles=angles):
                    self.decoder.reset()
                    self.log.events.clear()
                    self.arm()
                    self.feed(side*40)
                    for angle in angles:
                        self.feed(side*angle, SINGLE[0])
                    self.assertEqual(self.log.events, [("key_press", key), ("key_release", key)])
                    self.feed(side*27)
                    self.assertEqual(self.decoder.dial.group, 3 if side < 0 else 1)

    def test_turns_past_the_ends_stay_selectable_even_across_angle_wrap(self):
        for side, group, expected in ((1, 0, "d"), (-1, 4, "space")):
            for start in (60, 90, 150):
                with self.subTest(side=side, start=start):
                    self.decoder.reset()
                    self.log.events.clear()
                    self.arm()
                    self.feed(side*start)
                    for angle in (start, 110, 170, 179, -179, 100, 60):
                        self.feed(side*angle, SINGLE[0])
                        self.assertEqual(self.decoder.dial.group, group)
                    self.assertEqual(self.log.events, [("key_press", expected), ("key_release", expected)])
                    self.feed(0)
                    self.assertEqual(self.decoder.dial.group, 2)

    def test_outer_key_survives_one_hidden_finger_during_bend(self):
        self.arm()
        self.feed(40)
        self.feed(40, SINGLE[1])
        self.assertIsNone(self.feed(26, "1?111", 45))
        self.assertEqual(self.feed(26, SINGLE[1], 45), "z")

    def test_repeat_needs_release_and_unknown_resets_hold(self):
        self.arm()
        self.tap(0, SINGLE[1], "i")
        self.feed(0, "1?111")
        self.feed()
        self.feed(ms=5)
        self.feed(0, SINGLE[1], 19)
        self.feed(0, SINGLE[1], 300)
        self.assertEqual(len(self.log.events), 2)
        self.feed()
        self.feed(ms=80)
        self.feed(0, SINGLE[1])
        self.feed(0, "1?111", 180)
        self.feed(0, SINGLE[1])
        self.assertIsNone(self.feed(0, SINGLE[1], self.decoder.dial_hold_ms-1))
        self.assertEqual(self.feed(0, SINGLE[1], 1), "i")

    def test_two_finger_transition_restarts_timer(self):
        self.decoder.set_dial_fingers(3)
        self.arm()
        self.feed(0, THREE[0])
        self.feed(0, THREE[3], 150)
        self.assertIsNone(self.feed(0, THREE[3], self.decoder.dial_hold_ms-1))
        self.assertEqual(self.feed(0, THREE[3], 1), "e")

    def test_missing_data_and_switch_cancel_input(self):
        self.arm()
        self.feed(60)
        self.feed(50, SINGLE[2])
        self.feed(0, size=0)
        self.assertFalse(self.decoder.armed)
        self.arm()
        self.feed(0, SINGLE[1])
        self.feed(None)
        self.feed(0, SINGLE[1], 250)
        self.assertFalse(self.decoder.armed)
        self.arm()
        self.feed(0, SINGLE[1])
        self.decoder.set_dial_fingers(3)
        self.assertFalse(self.decoder.armed)
        self.assertIsNone(self.decoder.candidate_key)
        self.arm()
        self.feed(0, THREE[0])
        self.decoder.set_hands(1)
        self.decoder.set_hands(DIAL)
        self.assertIsNone(self.decoder.dial.zero)
        self.assertEqual(self.log.events, [])
        with self.assertRaises(ValueError):
            self.decoder.set_dial_fingers(4)

    def test_custom_and_empty_cells(self):
        self.decoder.set_layout(DIAL, {("03", "1"): "q"})
        self.arm()
        self.tap(0, SINGLE[2], None)
        self.tap(0, SINGLE[0], "q")
        self.assertEqual(self.log.events, [("key_press", "q"), ("key_release", "q")])

    @unittest.skipUnless(CAMERA, "Camera dependencies are optional")
    def test_migrate_old_layouts_and_save_only_two_modes(self):
        from core.keyboard import BINARY_CODES, DEFAULTS
        from examples.keyboard_settings import KeyboardSettings, read_layouts

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "keys.json"
            old_grid = ["x"] * 36
            for old in (
                {"version": 1, "1": ["x"]*25, "2": old_grid},
                {"version": 2, "1": list(BINARY_CODES.values()), "2": ["y"]*29,
                 "4": ["x"]*25, "5": old_grid, "dial": ["z"]*25},
                {"version": 3, "1": [DEFAULTS[1].get(code) for code in CELLS[1]], "2": old_grid,
                 "4": ["x"]*25, "5": ["y"]*36, "6": ["z"]*29, "dial": ["z"]*25},
                {"version": 4, "1": [DEFAULTS[1].get(code) for code in CELLS[1]], "2": old_grid,
                 "dial": ["z"]*25},
            ):
                path.write_text(json.dumps(old))
                layouts = read_layouts(path)
                self.assertEqual(layouts[1], DEFAULTS[1])
                self.assertNotIn(2, layouts)
                self.assertEqual(layouts[DIAL], DEFAULTS[DIAL] if old["version"] == 1
                                 else dict.fromkeys(CELLS[DIAL], "z"))
            old["1"][0] = "9"
            old["2"][0] = "8"
            path.write_text(json.dumps(old))
            editor = KeyboardSettings(self.decoder, path)
            editor.open()
            editor.render(1004, 698)
            displayed = [code for _, action, code in editor.targets if action == "select"]
            self.assertEqual(displayed, [(f"{row:02}", str(col))
                                         for row in range(5, 0, -1) for col in range(5, 0, -1)])
            self.assertEqual(editor.selected, ("05", "5"))
            for code in displayed[1:]:
                editor.key(9)
                self.assertEqual(editor.selected, code)
            editor.assign("7")
            editor.save()
            self.assertEqual(set(json.loads(path.read_text())), {"version", "1", "dial"})
            fresh = KeyboardDecoder(hands=DIAL)
            KeyboardSettings(fresh, path)
            self.assertEqual(fresh.key_for(("01", "1")), "7")
            self.assertEqual(fresh.bindings(1)["binary", "00001"], "9")
            self.assertEqual(json.loads(path.read_text())["version"], 5)

    @unittest.skipUnless(CAMERA, "Camera dependencies are optional")
    def test_camera_switch_to_dial_click_three_fingers_and_open_settings(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import cv2
        import numpy as np
        from examples import keyboard_camera as camera
        from examples.camera_trial import CameraTrial

        # Use a wide image where -20 degrees would be decoded incorrectly
        # without aspect correction. The right mouse hand repeatedly leaves and re-enters.
        sequence = [
            (0, OPEN, 33), (0, OPEN, 33), (0, THREE[0], 33),
            (0, "?11?1", 33), (0, "?11?1", 500), (-20, "?11?1", 33),
            (-20, THREE[0], 33), (-20, THREE[0], 200), (0, OPEN, 33),
            (0, OPEN, 500), (0, SINGLE[0], 33), (0, SINGLE[0], 250),
        ]
        mouse = replace(left(-40, "00000"), handedness="right")
        data = [self.frames.next(left=left(angle, bits), right=mouse if i % 2 else None, step_ms=ms)
                for i, (angle, bits, ms) in enumerate(sequence)]
        clock = iter(frame.timestamp_ms for frame in data)
        trial = CameraTrial("keyboard", clock_ms=clock.__next__)
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        args = SimpleNamespace(camera=0, hands=1, device="cpu", frames=len(data), mute=True)
        with (TemporaryDirectory() as tmp, trial.io, patch.object(camera, "camera_preview") as preview,
              patch.object(camera, "LatestFrame") as stream, patch.object(camera, "cv2") as cv):
            stream.return_value.__enter__.return_value.take.side_effect = [
                (frame.timestamp_ms, image) for frame in data]
            preview.detect.side_effect = data
            preview.render.return_value = np.zeros((540, 1324, 3), dtype=np.uint8)
            cv.flip.return_value = image
            cv.EVENT_LBUTTONDOWN = cv2.EVENT_LBUTTONDOWN
            cv.getWindowProperty.return_value = 1

            def poll(_):
                n = cv.waitKey.call_count
                callback = cv.setMouseCallback.call_args.args[1]
                if n == 1:
                    return ord("2")
                if n in (2, 8):
                    # The 1080-wide panel is centered in the 1324-wide preview.
                    callback(cv2.EVENT_LBUTTONDOWN, 122 + (515 if n == 2 else 630), 33, 0, None)
                return -1

            cv.waitKey.side_effect = poll
            camera.preview(args, trial.io, trial=trial, settings_path=Path(tmp) / "keys.json")
        self.assertEqual(trial.log.events, [("key_press", "m"), ("key_release", "m")])
        self.assertEqual(cv.imshow.call_count, len(data))

    @unittest.skipUnless(CAMERA, "Camera dependencies are optional")
    def test_angle_readout_filters_small_jitter_but_follows_large_turn_immediately(self):
        from examples.keyboard_dial import DialDisplay

        view = DialDisplay()
        self.arm()
        dial = self.decoder.dial
        self.assertEqual(view._display_angle(dial, 0), 0)
        self.feed(2)
        shown = view._display_angle(dial, 33)
        self.assertGreater(shown, 0)
        self.assertLess(shown, 2)
        self.assertAlmostEqual(dial.angle, 2)
        self.feed(-40)
        self.assertAlmostEqual(view._display_angle(dial, 66), -40)
        self.decoder.reset()
        self.assertEqual(view._display_angle(self.decoder.dial, 99), 0)

    @unittest.skipUnless(CAMERA, "Camera dependencies are optional")
    def test_dial_surround_matches_keyboard_colors_and_keeps_camera_color(self):
        import numpy as np
        from PIL import ImageColor
        from examples.keyboard_dial import DialDisplay, WIDTH, HEIGHT
        from examples.keyboard_display import AMBER, BACKGROUND, CARD, GREEN, KeyboardDisplay

        self.arm()
        self.feed(0, SINGLE[1])
        self.feed(0, SINGLE[1], 60)
        display = KeyboardDisplay(live=False)
        display.confirm("a")
        image = np.full((360, 640, 3), (71, 49, 12), dtype=np.uint8)
        preview = DialDisplay()
        view = preview.render(image, self.frames.previous, self.decoder, display, WIDTH, HEIGHT)

        def bgr(color):
            return ImageColor.getrgb(color)[::-1]

        self.assertTupleEqual(tuple(view[10, 10]), bgr(BACKGROUND))
        self.assertTupleEqual(tuple(view[380, 830]), bgr(CARD))
        self.assertTupleEqual(tuple(view[355, 800]), bgr(AMBER))
        self.assertTupleEqual(tuple(view[130, 790]), (71, 49, 12))
        for x, color in ((830, AMBER), (982, GREEN)):
            card = view[375:455, x-65:x+65]
            self.assertTrue(np.any(np.all(card == bgr(color), axis=2)))
        wide = preview.render(image, self.frames.previous, self.decoder, display, WIDTH+100, HEIGHT)
        self.assertTupleEqual(tuple(wide[100, 0]), bgr(BACKGROUND))
        np.testing.assert_array_equal(wide[:, 50:-50], view)

    @unittest.skipUnless(CAMERA, "Camera dependencies are optional")
    def test_stationary_guide_reuses_pixels_only_while_contents_match(self):
        from examples.keyboard_dial import DialDisplay

        display = DialDisplay()
        self.arm()
        def render():
            return display.guide(self.frames.previous, self.decoder, side="right")

        idle = render()
        self.feed(2)
        self.assertIs(render(), idle)
        self.feed(2, SINGLE[0])
        pending = render()
        self.assertNotEqual(idle.tobytes(), pending.tobytes())
        self.assertEqual(self.feed(2, SINGLE[0], 80), "a")
        self.assertNotEqual(render().tobytes(), pending.tobytes())

    @unittest.skipUnless(CAMERA, "Camera dependencies are optional")
    def test_tray_selector_keeps_every_tile_inside_transparent_canvas(self):
        from examples.keyboard_dial import DialDisplay, GUIDE_TOP, SIDE_INSET, positions

        display = DialDisplay()
        self.arm()
        for group, angle in enumerate((40, 20, 0, -20, -40)):
            self.feed(angle)
            for elapsed in (0, 100, 210):
                if elapsed:
                    self.feed(angle, ms=100 if elapsed == 100 else 110)
                for side in ("left", "right"):
                    guide = display.guide(self.frames.previous, self.decoder, side=side)
                    alpha = guide.getchannel("A")
                    x1, y1, x2, y2 = alpha.getbbox()
                    self.assertGreater(min(x1, y1, guide.width-x2, guide.height-y2), 0)
                    boxes, keys = positions(group, elapsed, compact=True, side=side)
                    offset = SIDE_INSET if side == "left" else 0
                    for x, y in boxes + keys:
                        self.assertEqual(alpha.getpixel((x-offset, y-GUIDE_TOP)), 255)
                    for x, y in boxes:
                        for kx, ky in keys:
                            if abs(kx-x) <= 66:
                                self.assertLess(ky+46, y-39)
                    self.assertGreater(min(boxes[0][1], boxes[-1][1])-boxes[2][1], 140)
                    # No pointer, base, or angle readout below the middle group.
                    self.assertIsNone(alpha.crop((300-offset, 220, 436-offset, guide.height)).getbbox())

    @unittest.skipUnless(CAMERA, "Camera dependencies are optional")
    def test_candidates_stay_above_each_square_and_highlight_only_confirmation(self):
        import numpy as np
        from examples.keyboard_dial import DialDisplay, WIDTH, HEIGHT, positions
        from examples.keyboard_display import KeyboardDisplay

        display = KeyboardDisplay(live=False)
        dial = DialDisplay()
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        self.arm()
        for i in range(5):
            angle = (2-i)*20
            self.feed(angle)
            self.feed(angle, ms=250)
            boxes, keys = positions(i, 250)
            self.assertEqual(boxes[i][0], keys[2][0])
            for items in (boxes, keys):
                self.assertTrue(all(a[0] > b[0] for a, b in zip(items, items[1:])))
            self.assertGreater(keys[-1][0], 26)
            self.assertLess(keys[0][0]+26, 736)
            self.assertGreater(keys[2][1]-26, 65)
            for x, y in boxes:
                for kx, ky in keys:
                    if abs(kx-x) < 66:
                        self.assertLess(ky+46, y-39)
            # The rightmost candidate is the left thumb (a in the center group).
            x, y = max(keys)
            before = dial.render(image, self.frames.previous, self.decoder, display, WIDTH, HEIGHT)
            self.tap(angle, SINGLE[0], EXPECTED[i][0])
            after = dial.render(image, self.frames.previous, self.decoder, display, WIDTH, HEIGHT)
            self.assertLess(before[y-17, x-17, 0], 100)
            self.assertEqual(after[y-17, x-17, 0], 255)
            for view in (before, after):
                # The preview background extends through the empty dial area.
                np.testing.assert_array_equal(view[500, 368], view[100, 10])
                self.assertGreater(view[500, 368, 0], 10)
                tile = view[y-17:y+17, x-17:x+17]
                np.testing.assert_array_equal(tile[:, :, 0], tile[:, :, 1])
                np.testing.assert_array_equal(tile[:, :, 1], tile[:, :, 2])
            self.feed(angle)
            self.assertEqual(self.decoder.confirmed_code, (f"{i+1:02}", "1"))


if __name__ == "__main__":
    unittest.main()
