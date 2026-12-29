import unittest
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from string import ascii_lowercase
from tempfile import TemporaryDirectory

from core.hand_state import FingerState, HandState
from core.input_controller import InputController, Recorder
from core.keyboard import CELLS, KeyboardDecoder, is_fist
from core.keyboard_dial import BENDS, DIAL, TRACKED
from core.recognition import FINGERS
from core.mock_data import MockFrames
from examples.camera_trial import CameraTrial, load_handler


OPEN, FIST = "?1111", "?0000"
DUAL = ("00001", "00011", "00010", "00110", "00100", "01100")
PALM = "11111"


def hand(side, bits, y=None, *, reset=False, size=None, x=0.5):
    if bits is None:
        return None
    values = {"0": False, "1": True, "?": None}
    fingers = FingerState(*(values[bit] for bit in bits))
    position = (x, y) if y is not None else None
    points = None
    if size is not None:
        points = [(x, y, 0)] * 21
        points[9] = (x, y - size, 0)
    return HandState(side, fingers, palm_position=position, tracking_reset=reset,
                     landmarks=tuple(points) if points else None)


class TestKeyboardDecoder(unittest.TestCase):
    def setUp(self):
        self.frames = MockFrames()
        self.log = Recorder()
        self.io = self.enterContext(InputController(self.log))
        self.io.set_mode("keyboard")
        self.decoder = KeyboardDecoder()

    def feed(self, left=OPEN, right=None, step_ms=33, *, y=None, reset=False,
             right_y=None, size=None, right_x=0.5):
        frame = self.frames.next(left=hand("left", left, y, reset=reset),
                                 right=hand("right", right, right_y, size=size, x=right_x),
                                 step_ms=step_ms)
        if self.io.update(frame):
            return self.decoder.process(frame, self.io)
        self.decoder.reset()
        return None

    def tap(self, left, right=None, *, y=None):
        self.assertIsNone(self.feed(left, right, y=y))
        self.assertIsNone(self.feed(left, right, self.decoder.debounce_ms - 1, y=y))
        return self.feed(left, right, 1, y=y)

    def assert_taps(self, keys):
        self.assertEqual(self.log.events, [
            (action, key) for key in keys for action in ("key_press", "key_release")
        ])

    def test_binary_defaults_and_unassigned_slots(self):
        self.feed(PALM)
        expected = []
        for n, key in enumerate([*ascii_lowercase, "space", "backspace", "enter"], 1):
            bits = f"{31-n:05b}"[::-1]
            with self.subTest(n=n):
                assigned = None if key in "cfjlqvx" else key
                self.assertEqual(self.tap(bits), assigned)
                self.assertIsNone(self.feed(bits, step_ms=300))
                if assigned:
                    expected.append(assigned)
        self.assert_taps(expected)

    def test_default_two_hand_grid_starts_directly_and_repeats_after_open(self):
        self.decoder = KeyboardDecoder(hands=2)
        self.assertEqual(self.decoder.arm_ms, 0)
        self.feed(DUAL[0], DUAL[0])
        for i, key in enumerate(ascii_lowercase):
            row, col = divmod(i, 6)
            self.assertEqual(self.tap(DUAL[row], DUAL[5-col if row % 2 else col]), key)
        self.assertIsNone(self.tap(DUAL[4], DUAL[1]))
        self.feed(PALM, PALM)
        self.assertEqual(self.tap(DUAL[4], DUAL[1]), "z")
        self.assert_taps(ascii_lowercase + "z")

    def test_switch_tracking_and_unknowns_clear_pending_keys(self):
        self.feed(PALM, PALM)
        self.feed("01111", PALM)
        self.assertEqual(self.decoder.candidate_key, "a")
        self.decoder.set_hands(2)
        self.assertIsNone(self.decoder.candidate_key)
        self.feed(DUAL[0], DUAL[0])
        self.assertIsNone(self.feed(DUAL[0], "?0?01", 250))
        self.assertIsNone(self.decoder.candidate_key)
        self.feed(DUAL[0], DUAL[0])
        self.feed(DUAL[0], None, 250)
        self.assertIsNone(self.decoder.candidate_key)
        self.tap(DUAL[0])
        self.decoder.set_hands(1)
        self.assertEqual(self.tap("01111"), "a")
        self.assert_taps("a")
        for old in (4, 5, 6):
            with self.assertRaises(ValueError):
                self.decoder.set_hands(old)

    def test_no_thumb_free_stroke_conflicts_with_any_assignable_pose(self):
        for thumb in "01?":
            grip = thumb + "0000"
            self.assertTrue(is_fist(hand("right", grip)))
            self.assertNotIn(grip, {code[1] for code in CELLS[2]})
        # Every possible dial column requires at least one non-thumb finger open.
        for count, bends in BENDS.items():
            for bend in bends:
                free = [name for name in FINGERS if name not in TRACKED[count]]
                for rest in product("01?", repeat=len(free)):
                    unknown = dict(zip(free, rest))
                    bits = "".join(unknown.get(name, "0" if name in bend else "1") for name in FINGERS)
                    self.assertFalse(is_fist(hand("right", bits)), bits)

    def test_right_drop_cancels_candidate_and_locks_until_open_across_modes(self):
        for mode in (1, 2):
            with self.subTest(mode=mode):
                self.decoder = KeyboardDecoder(hands=mode)
                left = DUAL[0] if mode == 2 else "01111"
                for step in (33, 33, 300):
                    self.feed(PALM, PALM, step, right_y=0.3, size=0.12)
                right = DUAL[0] if mode == 2 else PALM
                self.feed(left, right, right_y=0.3, size=0.12)
                self.assertIsNotNone(self.decoder.candidate_key)
                self.down(left=left, right="10000")
                self.assertIsNone(self.decoder.candidate_key)
                self.assertTrue(self.decoder.enter.locked)
                self.down(left=left, right="10000")
                self.feed(left, "?1111", right_y=0.3, size=0.12)
                self.down(left=left, right="?0000")
        self.assert_taps(["enter"] * 4)

    def test_releasing_right_fist_does_not_type_a_partial_shape(self):
        self.decoder = KeyboardDecoder(hands=2)
        self.down(left=DUAL[0], right="10000")
        self.tap(DUAL[0], DUAL[0])
        self.assert_taps(["enter"])
        self.feed(PALM, "01111")
        self.assertEqual(self.tap(DUAL[0], DUAL[0]), "a")
        self.assert_taps(["enter", "a"])

    def test_left_dial_drop_keeps_center_and_ignores_right_fist(self):
        for count in (3, 5):
            self.decoder = KeyboardDecoder(hands=DIAL, dial_fingers=count)

            def sample(bits, y=0.3, ms=40):
                frame = self.frames.next(left=hand("left", bits, y, size=0.12),
                                         right=hand("right", FIST, y, size=0.12), step_ms=ms)
                if self.io.update(frame):
                    return self.decoder.process(frame, self.io)

            for ms in (33, 33, 200):
                sample(PALM, ms=ms)
            sample("10111")
            self.assertIsNotNone(self.decoder.candidate_key)
            for grip in ("10000", "?0000"):
                for y in (0.3, 0.3, 0.36, 0.42, 0.42, 0.42):
                    sample(grip, y)
                self.assertTrue(self.decoder.enter.locked)
                self.assertIsNone(self.decoder.candidate_key)
                sample(OPEN)
                self.assertFalse(self.decoder.enter.locked)
            self.assertEqual(self.decoder.dial.zero, 0)
            sample(PALM)
            sample(PALM)
            sample("10111")
            self.assertEqual(sample("10111", ms=90), "i" if count == 5 else "a")
        self.assert_taps(["enter", "enter", "a", "enter", "enter", "i"])

    def test_standard_hold_bridges_only_a_short_compatible_gap(self):
        for mode, pose, gap, other in ((1, "01111", "0?111", None), (2, "10001", "10?01", "?0001")):
            self.decoder = KeyboardDecoder(hands=mode)
            self.feed(PALM, other)
            self.feed(pose, other)
            self.feed(pose, other, 100)
            self.assertIsNone(self.feed(gap, other, 60))
            self.assertEqual(self.feed(pose, other, 30), "a")
            self.feed(PALM, other)
            self.feed(pose, other)
            self.feed(gap, other, 90)
            self.assertIsNone(self.feed(pose, other, 70))
            self.feed("11?11", other)
            self.assertIsNone(self.decoder.candidate_key)
        self.assert_taps("aa")

    def test_grid_thumbs_are_free_and_one_open_hand_allows_repeat(self):
        self.decoder = KeyboardDecoder(hands=2)
        self.feed(PALM, PALM)
        for left, right in (("10001", "?0001"), ("?0001", "00001"), ("00001", "10001")):
            self.assertEqual(self.tap(left, right), "a")
            self.feed(left, "?1111")
        self.assert_taps("aaa")

    def test_speed_shortcuts_cancel_candidate_and_keep_dial_separate(self):
        self.feed(PALM)
        self.feed("01111")
        self.decoder.adjust_hold(-20)
        self.assertIsNone(self.decoder.candidate_key)
        self.assertEqual(self.decoder.debounce_ms, 140)
        self.decoder.adjust_hold(-500)
        self.assertEqual(self.decoder.debounce_ms, 80)
        self.decoder.adjust_hold(500)
        self.assertEqual(self.decoder.debounce_ms, 400)
        self.decoder.set_hands(DIAL)
        self.decoder.adjust_hold(-20)
        self.assertEqual(self.decoder.dial_hold_ms, 70)
        self.assertEqual(self.decoder.debounce_ms, 400)

    def test_romaji_sends_ime_on_then_kana_conversion_and_confirmation(self):
        self.decoder = KeyboardDecoder(hands=2, romaji=True)
        self.feed(PALM, PALM)
        for key in ("k", "a", "n", "a", "space", "enter", "backspace"):
            pose = next(code for code in CELLS[2] if self.decoder.key_for(code) == key)
            self.assertEqual(self.tap(*pose), key)
        self.assert_taps(["ime_on", "k", "a", "n", "a", "space", "enter", "backspace"])

    def test_reading_hint(self):
        from examples.keyboard_romaji import reading
        for letters, expected in (("kana", "かな"), ("konnitiha", "こんにちは"), ("nihonn", "にほん"),
                                  ("gakkou", "がっこう"), ("kyou", "きょう"), ("sya", "しゃ"),
                                  ("k", "k"), ("sushi", "すし"), ("kannzi", "かんじ")):
            self.assertEqual(reading(letters), expected)

    def test_key_click_is_short_and_survives_an_unavailable_audio_device(self):
        import sys
        import wave
        from io import BytesIO
        from unittest.mock import Mock, patch
        from examples.keyboard_sound import click_wav, play_click

        with wave.open(BytesIO(click_wav()), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertLess(wav.getnframes() / wav.getframerate(), 0.05)
            self.assertTrue(any(wav.readframes(wav.getnframes())))
        sound = Mock(SND_MEMORY=4, SND_NODEFAULT=2)
        with patch.dict(sys.modules, winsound=sound):
            play_click()
            sound.PlaySound.assert_called_once_with(click_wav(), 6)
            sound.PlaySound.side_effect = RuntimeError("No audio device")
            play_click()

    def stroke(self, positions, *, size=0.12, step=40, left=OPEN, right=FIST):
        for x, y in positions:
            self.feed(left, right, step, right_x=0.5 + x*size, right_y=0.3 + y*size, size=size)

    def down(self, **kwargs):
        self.stroke([(0, 0), (0, 0), (0, 0.5), (0, 1), (0, 1)], **kwargs)

    def test_enter_requires_a_stop_and_right_open_before_repeating(self):
        self.feed(OPEN, OPEN)
        self.stroke([(0, 0), (0, 0), (0, 0.5), (0, 1)])
        self.assert_taps("")
        self.stroke([(0, 1)] * 6)
        self.down()
        self.feed(OPEN, "?0??0")
        self.down()
        self.assert_taps(["enter"])
        self.feed(OPEN, OPEN)
        self.down()
        self.assert_taps(["enter", "enter"])

    def test_enter_scales_to_hand_size_and_ignores_thumb(self):
        self.feed(OPEN, OPEN)
        for size in (0.04, 0.12, 0.3):
            self.feed(OPEN, OPEN)
            self.down(size=size, right="10000")
        self.assert_taps(["enter"] * 3)

    def test_enter_rejects_slow_small_horizontal_upward_or_single_jump(self):
        self.feed(OPEN, OPEN)
        self.down(step=100)
        for x, y in [(0, 0), (0, 0.4), (1, 0.5), (0, -1)]:
            self.stroke([(0, 0)] * 8 + [(x/2, y/2), (x, y), (x, y)])
        self.stroke([(0, 0)] * 8 + [(0, 1), (0, 1)])
        self.down(size=0)
        self.down(right=OPEN)
        self.down(right="?0??0")
        self.assert_taps("")

    def test_enter_requires_grip_and_speed_not_just_total_travel(self):
        self.decoder = KeyboardDecoder()
        # 0.9 palm lengths in 160 ms met the former distance/window rule.
        self.stroke([(0, 0), (0, 0), (0, .45), (0, .9), (0, .9)], step=80, right="00000")
        self.down(right=PALM)
        self.down(right="00100")  # Clearly extended middle finger.
        self.stroke([(0, 1)] * 8, right="00000")
        self.assert_taps("")
        # A shorter, faster stroke with one obscured finger still qualifies.
        self.stroke([(0, 0), (0, 0), (0, .3), (0, .6), (0, .6)], step=40, right="1?000")
        self.assert_taps(["enter"])

    def test_enter_fast_grip_onset_and_interrupted_grip(self):
        self.decoder = KeyboardDecoder()
        self.stroke([(0, 0), (0, 0)], right=PALM)
        self.stroke([(0, .4)], right="00000")
        self.stroke([(0, .8)], right=PALM)
        self.stroke([(0, .8)], right="00000")
        self.assert_taps("")
        self.stroke([(0, 0), (0, 0)], right=PALM)
        self.stroke([(0, .4), (0, .8), (0, .88), (0, .88)], right="00000")
        self.assert_taps(["enter"])

    def test_enter_cancels_pending_key_and_interruptions_clear_motion(self):
        self.feed(OPEN, OPEN)
        self.feed("01111", OPEN)
        self.stroke([(0, 0), (0, 0), (0, 0.5)])
        self.feed(OPEN, "?0??0")
        self.stroke([(0, 1), (0, 1)])
        self.assert_taps("")
        self.down()
        self.assert_taps(["enter"])
        self.feed(OPEN, OPEN)
        self.stroke([(0, 0), (0, 0), (0, 0.5), (0, 1)])
        self.feed(OPEN, None)
        self.stroke([(0, 1)] * 5)
        self.assertFalse(self.decoder.enter.steps)
        self.assert_taps(["enter"])

    def test_recorder_handler_resumes_after_skipped_tracking_frames(self):
        handler = load_handler("examples.keyboard_input:handle")
        trial = CameraTrial("keyboard", handler, clock_ms=lambda: self.frames.previous.timestamp_ms)

        def show(left, step_ms=33):
            trial.update(self.frames.next(left=hand("left", left), step_ms=step_ms))

        with trial.io:
            show("01111")
            show("01111")
            show("01111", 250)
            show("10111")
            show(None)
            show("10111")
            show("10111", 300)
            self.assertEqual(trial.log.events, [("key_press", "a"), ("key_release", "a")])
            show("10111", 250)
            self.assertEqual(trial.log.events[2:], [("key_press", "b"), ("key_release", "b")])

    def test_emergency_stop_prevents_confirmation(self):
        self.feed(PALM)
        self.feed("01111")
        self.io.emergency_stop()
        self.feed("01111", step_ms=250)
        self.assertFalse(self.io.state.running)
        self.assert_taps("")

    def test_invalid_timing_values(self):
        with self.assertRaises(ValueError):
            KeyboardDecoder(debounce_ms=-1)
        with self.assertRaises(ValueError):
            KeyboardDecoder(arm_ms=-1)

    def test_invalid_controls_and_custom_assignment(self):
        for key in ("ctrl", "f12", "ime_on"):
            with self.assertRaises(ValueError):
                self.decoder.set_layout(1, {("binary", "00001"): key})
        self.feed(PALM)
        self.feed("01111")
        custom = {("binary", "00011"): "c"}
        self.decoder.set_layout(1, custom)
        custom.clear()
        self.assertIsNone(self.decoder.candidate_code)
        self.assertEqual(self.tap("00111"), "c")
        self.assert_taps("c")

    @unittest.skipUnless(all(find_spec(name) for name in ("cv2", "mediapipe", "PIL")),
                         "Camera dependencies are optional")
    def test_edit_save_reload_cancel_and_reset(self):
        import cv2
        from examples.keyboard_settings import KeyboardSettings, WIDTH, HEIGHT

        def click(action, value=None):
            box = next(box for box, act, val in editor.targets if (act, val) == (action, value))
            x1, y1, x2, y2 = box
            x = editor.offset + round((x1+x2) * editor.width / (2*WIDTH))
            y = round((y1+y2) * editor.height / (2*HEIGHT))
            editor.mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "layout.json"
            self.feed(PALM)
            editor = KeyboardSettings(self.decoder, path)
            self.assertTrue(editor.key(ord("s")))
            self.assertIsNone(self.decoder.candidate_code)
            editor.render(1324, 698)
            click("select", ("binary", "00010"))
            click("key", "x")
            click("select", ("binary", "00001"))
            click("key", None)
            click("save")
            self.assertFalse(editor.editing)
            self.assertIsNone(self.decoder.key_for(("binary", "00001")))
            self.feed(PALM)
            self.tap("10111")
            self.assert_taps("x")
            self.decoder.set_hands(2)
            editor.open()
            editor.key(ord("Q"))
            editor.key(27)
            self.assertEqual(self.decoder.key_for((DUAL[0], DUAL[0])), "a")
            editor.open()
            editor.key(ord("Q"))
            editor.save()
            fresh = KeyboardDecoder(hands=2)
            editor = KeyboardSettings(fresh, path)
            self.assertEqual(fresh.key_for((DUAL[0], DUAL[0])), "q")
            self.assertEqual(fresh.bindings(1)["binary", "00010"], "x")
            editor.open()
            editor.render(1004, 698)
            click("default")
            click("save")
            self.assertEqual(fresh.key_for((DUAL[0], DUAL[0])), "a")
            self.assertEqual(fresh.bindings(1)["binary", "00010"], "x")

    @unittest.skipUnless(all(find_spec(name) for name in ("cv2", "mediapipe", "PIL")),
                         "Camera dependencies are optional")
    def test_invalid_settings_and_failed_save_leave_decoder_unchanged(self):
        from examples.keyboard_settings import KeyboardSettings

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "layout.json"
            path.write_text('{"version": 1, "1": []}', encoding="utf-8")
            editor = KeyboardSettings(self.decoder, path)
            self.assertTrue(editor.error)
            editor.open()
            editor.key(ord("x"))
            editor.path = Path(tmp) / "missing" / "layout.json"
            editor.save()
            self.assertTrue(editor.editing)
            self.assertTrue(editor.error)
            self.assertEqual(self.decoder.key_for(("binary", "00001")), "a")

    @unittest.skipUnless(all(find_spec(name) for name in ("cv2", "mediapipe", "PIL")),
                         "Camera dependencies are optional")
    def test_live_option_routes_only_external_window_gestures_to_recorder(self):
        from functools import partial
        from unittest.mock import patch
        import numpy as np
        from examples import keyboard_camera as camera
        from examples.keyboard_display import PANEL_WIDTH

        log = Recorder()
        frames = [self.frames.next(left=hand("left", "01111"), step_ms=250) for _ in range(8)]
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        canvas = np.zeros((540, 640 + PANEL_WIDTH, 3), dtype=np.uint8)
        with (TemporaryDirectory() as tmp,
              patch("sys.argv", ["keyboard_camera", "--live", "--romaji", "--mute", "--frames", "8"]),
              patch("builtins.input", return_value="") as confirm,
              patch("core.windows.windows_input", return_value=InputController(log)) as backend,
              patch.object(camera, "_external_window", side_effect=[None, None, 123, 123, 456, 456, None]),
              patch.object(camera, "camera_preview") as preview,
              patch.object(camera, "LatestFrame") as stream, patch.object(camera, "cv2") as cv,
              patch.object(camera, "preview", wraps=partial(camera.preview, settings_path=Path(tmp)/"test.json"))):
            stream.return_value.__enter__.return_value.take.side_effect = [
                (f.timestamp_ms, image) for f in frames]
            preview.detect.side_effect = frames
            preview.render.return_value = canvas
            cv.flip.return_value = image
            cv.getWindowProperty.return_value = 1
            cv.waitKey.return_value = -1
            camera.main()
            confirm.assert_called_once()
            backend.assert_called_once()
        self.assertEqual(log.events, [("key_press", "ime_on"), ("key_release", "ime_on"),
                                     ("key_press", "a"), ("key_release", "a")] * 2)

    @unittest.skipUnless(all(find_spec(name) for name in ("cv2", "mediapipe", "PIL")),
                         "Camera dependencies are optional")
    def test_preview_keys_switch_between_layouts_on_recorder(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from examples import keyboard_camera as camera
        from examples.keyboard_display import PANEL_WIDTH

        frames = MockFrames()
        sequence = [
            (PALM, PALM, 33), (PALM, PALM, 33), (PALM, PALM, 500),
            (DUAL[0], DUAL[5], 33), (DUAL[0], DUAL[5], 250),
            (PALM, PALM, 33), (PALM, PALM, 500), ("01111", PALM, 33), ("01111", PALM, 250),
        ]
        data = [frames.next(left=hand("left", left), right=hand("right", right), step_ms=ms)
                for left, right, ms in sequence]
        clock = iter(frame.timestamp_ms for frame in data)
        trial = CameraTrial("keyboard", clock_ms=clock.__next__)
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        canvas = np.zeros((540, 640 + PANEL_WIDTH, 3), dtype=np.uint8)
        args = SimpleNamespace(camera=0, hands=1, device="cpu", frames=len(data))
        with (trial.io, patch.object(camera, "play_click") as click,
              patch.object(camera, "camera_preview") as preview,
              patch.object(camera, "LatestFrame") as stream,
              patch.object(camera, "cv2") as cv):
            stream.return_value.__enter__.return_value.take.side_effect = [
                (frame.timestamp_ms, image) for frame in data]
            preview.detect.side_effect = data
            preview.render.return_value = canvas
            cv.flip.return_value = image
            cv.getWindowProperty.return_value = 1
            cv.waitKey.side_effect = [ord("2"), -1, -1, -1, ord("1"), ord("m"), -1, -1, -1]
            with TemporaryDirectory() as tmp:
                camera.preview(args, trial.io, trial=trial, settings_path=Path(tmp) / "test.json")
        click.assert_called_once_with()
        self.assertEqual(trial.log.events, [
            ("key_press", "f"), ("key_release", "f"), ("key_press", "a"), ("key_release", "a")
        ])

    @unittest.skipUnless(all(find_spec(name) for name in ("cv2", "mediapipe", "PIL")),
                         "Camera dependencies are optional")
    def test_preview_leaves_camera_clear_and_keeps_whole_key_names(self):
        import numpy as np
        from examples.keyboard_display import HEIGHT, PANEL_WIDTH, KeyboardDisplay

        self.feed(PALM)
        display = KeyboardDisplay(live=False)
        for n in (27, 28):
            display.confirm(self.tap(f"{31-n:05b}"[::-1]))
        display.confirm("enter")
        self.assertEqual(display.history, ["space", "backspace", "enter"])
        canvas = np.zeros((540, 640 + PANEL_WIDTH, 3), dtype=np.uint8)
        result = display.render(canvas, self.frames.previous, self.decoder)
        self.assertEqual(result.shape, (540 + HEIGHT, 640 + PANEL_WIDTH, 3))
        self.assertFalse(result[:540, :640].any())


if __name__ == "__main__":
    unittest.main()
