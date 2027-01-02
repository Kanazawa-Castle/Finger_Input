import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.hand_state import FingerContacts, FingerState, HandState
from core.input_controller import InputController, Recorder
from core.mock_data import MockFrames
from core.keyboard_dial import DIAL
from examples import camera_preview as camera
from examples.integrated import IntegratedInput, _live_shortcuts


class IntegratedTests(unittest.TestCase):
    def setUp(self):
        self.frames = MockFrames()
        self.log = Recorder()
        self.io = self.enterContext(InputController(self.log))
        self.enterContext(patch("examples.keyboard_settings.read_layouts", side_effect=FileNotFoundError))
        self.click = Mock()
        self.app = IntegratedInput(self.io, recorder=self.log, click=self.click)
        self.enterContext(self.app.pointer.session(self.io))
        self.left = HandState("left", FingerState(False, True, True, True, True))
        self.peace = HandState("right", FingerState(False, True, True, False, False),
                               finger_contacts=FingerContacts(False, False))
        self.hold = HandState("right", finger_contacts=FingerContacts(True, False))

    def feed(self, right=None, count=1):
        for _ in range(count):
            self.app.process(self.frames.next(left=self.left, right=right), 16/9)

    def test_standby_clears_candidate_then_both_inputs_work_without_switching(self):
        self.feed(self.peace, 12)
        self.app.key(ord("1"))
        self.feed(self.peace, 4)
        self.app.key(ord("0"))
        self.app.key(ord("1"))
        self.feed(self.peace, 4)
        self.assertEqual(self.log.events, [])
        self.feed(self.peace, 6)
        self.assertEqual(self.log.events, [("key_press", "a"), ("key_release", "a")])
        self.feed(self.peace, 12)
        self.feed(self.hold)
        self.feed(self.peace)
        self.assertEqual(self.log.events[2:], [("mouse_press", "left"), ("mouse_release", "left")])

    def test_switch_releases_held_mouse_and_cancels_interpolation(self):
        self.app.select(1)
        self.dial_hand()
        self.feed(self.peace, 3)
        self.feed(self.hold, 4)
        self.assertEqual(self.log.events, [("mouse_press", "left")])
        with self.app.pointer.cursor.lock:
            self.app.pointer.cursor.move(20, 20, 33)
            self.app.select(2)
            self.assertEqual(self.app.pointer.cursor.end, 0)
        self.assertEqual(self.log.events[-1], ("mouse_release", "left"))
        self.assertEqual(self.io.state.mode, "combined")
        self.assertEqual(self.app.decoder.hands, DIAL)
        self.app.select(1)
        self.feed(self.hold, 8)
        self.assertEqual(len(self.log.events), 2)

    def test_live_target_change_resets_candidate_and_emergency_stop_wins(self):
        self.app.live = True  # The backend remains Recorder.
        self.app.poll = Mock(side_effect=[1] + [None]*31)
        with patch("examples.integrated._external_window") as window:
            window.return_value = None
            self.feed(count=12)
            window.return_value = 100
            self.feed(count=4)
            window.return_value = 200
            self.feed(count=4)
            self.assertEqual(self.log.events, [])
            self.feed(count=5)
            self.assertEqual(self.log.events, [("key_press", "a"), ("key_release", "a")])
            self.io.emergency_stop()
            self.app.select(1)
            self.feed(self.peace)
            self.assertEqual(self.io.state.mode, "standby")
            self.assertFalse(self.io.state.running)

    def test_single_capture_and_update_per_frame_across_all_views(self):
        keys = [ord(k) for k in "1321m"] + [27, ord("0"), ord("q")]
        stream = Mock(dropped=0)
        stream.take.side_effect = [(i*33, np.full((540, 960, 3), 110, np.uint8))
                                   for i in range(1, len(keys)+1)]
        modes = []

        def show(title, canvas):
            modes.append(self.app.choice)
            self.assertEqual(canvas.shape[1], 1324)

        with (patch.object(camera, "detect", side_effect=lambda *args: self.frames.next()) as detect,
              patch.object(camera.cv2, "imshow", show), patch.object(camera.cv2, "setMouseCallback"),
              patch.object(camera.cv2, "getWindowProperty", return_value=1),
              patch.object(camera.cv2, "destroyAllWindows"),
              patch.object(camera, "_preview_key", side_effect=keys),
              patch.object(self.io, "update", wraps=self.io.update) as update):
            camera._preview(stream, None, camera.HandTracker(), len(keys), None, None, None, app=self.app)
        self.assertEqual(modes, [0, 1, 1, 2, 1, 1, 1, 0])
        self.assertEqual(update.call_count, len(keys))
        self.assertEqual(detect.call_count, len(keys))
        self.assertEqual(stream.take.call_count, len(keys))
        self.assertEqual(self.log.events, [])
        stream.stop.assert_called_once()

    def test_cli_defaults_to_combined_with_recorder(self):
        with (patch("sys.argv", ["integrated", "--romaji"]),
              patch("core.windows.windows_input") as windows, patch.object(camera, "run") as run):
            camera.main("integrated")
        windows.assert_not_called()
        app = run.call_args.kwargs["app"]
        self.assertIsNotNone(app.recorder)
        self.assertEqual(app.choice, 1)
        self.assertTrue(app.decoder.romaji)
        self.assertTrue(run.call_args.kwargs["preview"])

    def test_cli_starts_muted_three_finger_dial(self):
        argv = ["integrated", "--start", "2", "--dial-fingers", "3", "--dial-hold-ms", "80", "--mute"]
        with patch("sys.argv", argv), patch.object(camera, "run") as run:
            camera.main("integrated")
        app = run.call_args.kwargs["app"]
        self.assertEqual(app.choice, 2)
        self.assertEqual(app.decoder.dial_fingers, 3)
        self.assertEqual(app.decoder.dial_hold_ms, 80)
        self.assertFalse(app.display.sound)

    def test_unavailable_hotkey_unwinds_earlier_registrations(self):
        with patch("ctypes.windll", create=True) as dll:
            user = dll.user32
            user.RegisterHotKey.side_effect = [1, 1, 0]
            with self.assertRaisesRegex(RuntimeError, "F8"):
                with _live_shortcuts():
                    self.fail("must not continue without all hotkeys")
            self.assertEqual(user.RegisterHotKey.call_args.args[-1], 0x77)  # F8
            self.assertEqual(user.UnregisterHotKey.call_count, 2)

    def test_mode_buttons_do_not_switch_while_editing(self):
        self.app.bar_bounds = (1324, 540)
        self.app.mouse(camera.cv2.EVENT_LBUTTONDOWN, 1200, 562, 0, None)
        self.assertTrue(self.app.pointer.editing)
        self.app.mouse(camera.cv2.EVENT_LBUTTONDOWN, 460, 562, 0, None)
        self.app.key(ord("1"))
        self.assertEqual(self.io.state.mode, "standby")
        self.app.key(27)
        self.app.mouse(camera.cv2.EVENT_LBUTTONDOWN, 460, 562, 0, None)
        self.assertEqual(self.io.state.mode, "combined")
        self.app.mouse(camera.cv2.EVENT_LBUTTONDOWN, 870, 562, 0, None)
        self.assertEqual(self.app.choice, 2)

    def test_headless_switches_without_rendering_and_cleans_up(self):
        self.app.poll = Mock(side_effect=[1, None, 2, 0])
        stream = Mock(dropped=0)
        stream.take.side_effect = [(i*33, np.zeros((64, 64, 3), np.uint8)) for i in range(1, 5)]
        modes = []

        def detect(*args):
            modes.append(self.io.state.mode)
            return self.frames.next(left=self.left)

        with (patch.object(camera, "detect", detect), patch.object(self.app, "render") as render,
              patch.object(camera.cv2, "imshow") as show):
            camera._preview(stream, None, camera.HandTracker(), 4, None, None, None,
                            preview=False, app=self.app)
        self.assertEqual(modes, ["standby", "combined", "combined", "combined"])
        self.assertEqual(self.io.state.mode, "standby")
        render.assert_not_called()
        show.assert_not_called()
        stream.stop.assert_called_once()

    def test_same_frame_can_confirm_a_letter_and_click(self):
        self.app.select(1)
        self.feed(self.peace, 4)
        self.feed(self.hold)
        self.assertFalse(self.log.events)
        self.feed(self.peace)
        self.assertEqual(self.log.events, [
            ("mouse_press", "left"), ("mouse_release", "left"),
            ("key_press", "a"), ("key_release", "a")])

    def dial_hand(self, fingers="11111", x=0.5, y=0.4):
        points = [(x, y, 0)] * 21
        points[9] = (x, y - 0.12, 0)
        self.left = HandState("left", FingerState(*(v == "1" for v in fingers)),
                              landmarks=tuple(points), palm_position=(x, y))

    def test_dial_works_while_mouse_enters_moves_and_leaves(self):
        self.app.select(2)
        self.dial_hand()
        for i in range(10):
            self.feed(self.peace if i % 2 else None)
        self.assertTrue(self.app.decoder.armed)
        self.dial_hand("01111")
        self.feed(None)
        self.feed(self.peace)
        moving = HandState("right", self.peace.fingers, movement_delta=(.08, 0))
        self.feed(moving, 4)
        self.assertEqual(self.app.status, "MOVE")
        self.app.pointer.cursor.tick(finish=True)
        self.assertIn(("key_press", "a"), self.log.events)
        self.assertTrue(any(event[0] == "mouse_move" for event in self.log.events))
        self.feed(None, 5)
        self.assertTrue(self.app.decoder.armed)
        self.click.assert_called_once_with()

    def test_first_short_pose_after_startup(self):
        self.app.select(1)
        self.feed(count=6)
        self.assertEqual(self.log.events, [("key_press", "a"), ("key_release", "a")])
        self.app.select(2)
        self.dial_hand()
        self.feed(count=5)
        self.assertTrue(self.app.decoder.armed)
        self.dial_hand("10111")
        self.feed(count=4)
        self.assertEqual(self.log.events[-2:], [("key_press", "i"), ("key_release", "i")])

    def test_short_tracking_loss_at_edge_keeps_center_but_restarts_hold(self):
        from dataclasses import replace

        self.app.select(2)
        self.dial_hand()
        self.feed(count=6)
        self.dial_hand("10111")
        points = list(self.left.landmarks)
        points[9] = (.6, .4, 0)
        bent = replace(self.left, landmarks=tuple(points))
        self.left = bent
        self.feed(count=3)
        self.assertEqual(self.app.decoder.candidate_key, "z")
        self.left = None
        self.feed()
        self.assertIsNone(self.app.decoder.candidate_key)
        self.left = bent
        self.feed(count=4)
        self.assertFalse(self.log.events)
        self.feed()
        self.assertEqual(self.log.events, [("key_press", "z"), ("key_release", "z")])
        self.left = None
        self.feed(self.peace)
        self.left = bent
        self.feed(self.peace, 7)
        self.assertEqual(len(self.log.events), 2)
        self.left = None
        self.feed(count=9)
        self.assertFalse(self.app.decoder.armed)

    def test_repeated_reacquisition_tracks_angle_without_typing(self):
        from dataclasses import replace

        self.app.select(2)
        self.dial_hand()
        self.feed(count=6)
        decoder = self.app.decoder
        for right in (None, self.peace):
            for direction in (1, -1) * 10:
                self.left = None
                self.feed(right)
                self.dial_hand("10111")
                points = list(self.left.landmarks)
                points[9] = (.5 + direction * .1, .28, 0)
                self.left = replace(self.left, landmarks=tuple(points))
                self.feed(right)
                self.assertEqual(decoder.dial.group, 0 if direction == 1 else 4)
                self.assertIsNone(decoder.candidate_key)
                self.assertIsNone(decoder.recognized_frame)
        self.feed(count=6)
        self.assertFalse(decoder.armed)
        self.assertFalse(self.log.events)
        self.dial_hand()
        self.feed(count=5)
        self.dial_hand("10111")
        self.feed(count=5)
        self.assertEqual(self.log.events, [("key_press", "i"), ("key_release", "i")])

    def test_continuous_turns_resume_after_long_tracking_gaps(self):
        from dataclasses import replace
        from math import cos, radians, sin

        def turn(degrees, bits="11111", count=1):
            self.dial_hand(bits)
            points = list(self.left.landmarks)
            theta = radians(degrees + 12)
            points[9] = (.5 + .12*sin(theta)*9/16, .4 - .12*cos(theta), 0)
            self.left = replace(self.left, landmarks=tuple(points))
            self.feed(count=count)

        self.app.select(2)
        turn(0, count=6)
        decoder = self.app.decoder
        sweep = [*range(0, 60, 10), *range(60, -60, -10), *range(-60, 0, 10)]
        for _ in range(3):
            for angle in sweep:
                turn(angle)
            self.left = None
            self.feed(count=10)
            self.assertFalse(decoder.armed)
            turn(40, "10111", 6)
            self.assertFalse(decoder.armed)
            self.assertEqual(decoder.dial.group, 0)
            for angle in sweep:
                turn(angle)
                if angle in (-40, -20, 0, 20, 40):
                    self.assertEqual(decoder.dial.group, 2 - angle//20)
            self.assertTrue(decoder.armed)
            self.assertAlmostEqual(decoder.dial.zero, 12)
        self.assertFalse(self.log.events)
        turn(-20, "10111", 6)
        self.assertEqual(self.log.events, [("key_press", "y"), ("key_release", "y")])
        self.app.select(2)
        self.assertIsNone(decoder.dial.zero)

    def test_dial_centers_before_focus_and_confirms_only_after_focus(self):
        self.app.live = True
        self.app.select(2)
        self.dial_hand()
        with patch("examples.integrated._external_window") as window:
            window.return_value = None
            self.feed(count=10)
            self.dial_hand("01111")
            self.feed(count=5)
            self.assertTrue(self.app.decoder.armed)
            self.assertFalse(self.log.events)
            self.click.assert_not_called()
            window.return_value = 12
            self.feed(count=4)
            self.assertEqual(self.log.events, [("key_press", "a"), ("key_release", "a")])
            self.click.assert_called_once_with()

    def test_mouse_and_keyboard_have_independent_tracking_guards(self):
        self.app.select(1)
        self.feed(self.peace, 2)
        self.io.key_press("a")
        self.io.mouse_press("left")
        self.left = None
        self.feed(self.peace)
        self.assertFalse(self.io.key_tap("b"))
        self.assertEqual(self.log.events[-1], ("key_release", "a"))
        self.assertNotIn(("mouse_release", "left"), self.log.events)
        self.dial_hand()
        self.feed(self.peace, 2)
        self.feed(None)
        self.assertEqual(self.log.events[-1], ("mouse_release", "left"))
        self.assertFalse(self.io.mouse_move(1, 2))
        self.assertTrue(self.io.key_tap("a"))

    def test_speed_and_sound_are_independent_of_mouse_settings(self):
        self.app.select(1)
        self.app.key(ord("+"))
        self.assertEqual(self.app.decoder.debounce_ms, 90)
        self.app.key(ord("v"))
        self.feed(count=9)
        self.assertEqual(self.log.events[0], ("key_press", "a"))
        self.click.assert_not_called()
        self.app.key(ord("v"))
        self.app.select(2)
        self.app.key(ord("-"))
        self.assertEqual(self.app.decoder.dial_hold_ms, 100)
        self.assertFalse(self.app.pointer.editing)
        self.app.key(ord("m"))
        self.assertTrue(self.app.pointer.editing)

    def test_duplicate_and_disconnected_frames_release_both_devices(self):
        self.app.select(1)
        self.feed(self.peace, 2)
        for connected in (True, False):
            self.assertTrue(self.io.key_press("a"))
            self.assertTrue(self.io.mouse_press("left"))
            self.assertFalse(self.io.update(self.frames.previous, camera_connected=connected))
            self.assertCountEqual(self.log.events[-2:], [("key_release", "a"), ("mouse_release", "left")])
            self.assertFalse(self.io.key_tap("b"))
            self.assertFalse(self.io.mouse_click("right"))
            self.feed(self.peace)

    def test_left_stroke_only_and_no_repeated_enter_in_both_modes(self):
        for choice in (1, 2):
            self.app.select(choice)
            self.dial_hand()
            self.feed(self.peace, 10)
            for y in (.3, .3, .36, .42, .42, .42, .42):
                self.dial_hand("10000", y=y)
                self.feed(self.peace)
        self.assertEqual(self.log.events, [("key_press", "enter"), ("key_release", "enter")] * 2)
        self.assertEqual(self.click.call_count, 2)

    def test_old_dial_shortcut_is_not_selectable(self):
        self.app.select(2)
        self.assertFalse(self.app.key(ord("3")))
        self.assertEqual(self.app.choice, 2)
        with self.assertRaises(ValueError):
            self.app.select(3)
        with (patch("sys.argv", ["integrated", "--start", "3"]),
              patch("sys.stderr"), self.assertRaises(SystemExit)):
            camera.main("integrated")

    def test_settings_pause_both_inputs(self):
        self.app.select(1)
        for key in ("s", "m"):
            self.app.key(ord(key))
            self.feed(self.peace, 11)
            self.feed(self.hold, 5)
            self.feed(self.peace)
            self.assertFalse(self.log.events)
            self.app.key(27)
