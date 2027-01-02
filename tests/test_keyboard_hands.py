import unittest
from importlib.util import find_spec

from core.hand_state import FingerState, HandFrame, HandState
from core.keyboard import CELLS, KeyboardDecoder


@unittest.skipUnless(all(find_spec(name) for name in ("cv2", "mediapipe", "PIL")),
                     "Camera dependencies are optional")
class TestHandGuide(unittest.TestCase):
    def test_reference_matches_all_binary_poses_including_edit_keys(self):
        from examples.keyboard_display import layout

        mode = 1
        decoder = KeyboardDecoder(hands=mode)
        keys = tuple(decoder.key_for(code) for code in CELLS[mode])
        panel = layout(None, keys)
        for n in range(1, 30):
            row, col = divmod(n-1, 7) if n <= 26 else (4, n-27)
            # Thumb, index, middle, ring, pinky centers in the small hand.
            tips = ((22, 19), (15, 8), (12, 5), (8, 6), (5, 9))
            for bit, (x, y) in enumerate(tips):
                red, green, blue = panel.getpixel((52*col+x, 31*row+y))
                with self.subTest(mode=mode, value=n, bit=bit):
                    self.assertEqual(red > max(green, blue)+80, bool(n & (1 << bit)))

    def test_guide_tracks_custom_keys_without_changing_the_hand(self):
        from examples.keyboard_display import layout

        decoder = KeyboardDecoder()
        keys = tuple(decoder.key_for(code) for code in CELLS[1])
        first = layout(1, keys)
        other = layout(1, ("z", *keys[1:]))
        self.assertEqual(first.crop((0, 0, 25, 31)).tobytes(), other.crop((0, 0, 25, 31)).tobytes())
        self.assertNotEqual(first.crop((26, 0, 51, 31)).tobytes(), other.crop((26, 0, 51, 31)).tobytes())

    def test_only_left_palm_is_shown_and_missing_fingers_clear(self):
        import numpy as np
        from examples.keyboard_display import HEIGHT, PANEL_WIDTH, KeyboardDisplay
        from examples.keyboard_hands import LEFT_WIDTH

        display = KeyboardDisplay(live=False)
        decoder = KeyboardDecoder()
        left = HandState("left", FingerState(False, True, True, True, True))
        right = HandState("right", FingerState(True, True, True, False, True))
        for width in (640, 960):
            canvas = np.zeros((540, width+PANEL_WIDTH, 3), dtype=np.uint8)

            def render(frame):
                view = display.render(canvas, frame, decoder)
                self.assertEqual(view.shape, (540+HEIGHT, width+PANEL_WIDTH, 3))
                self.assertFalse(view[:540].any())
                return view[-HEIGHT:, -LEFT_WIDTH:]

            both = render(HandFrame(1, 33, left, right))
            np.testing.assert_array_equal(both, render(HandFrame(2, 66, left, None)))
            red = (both[:, :, 2] > 180) & (both[:, :, 1] < 80)
            self.assertTrue(red[79, LEFT_WIDTH//2+25])
            self.assertFalse(red[79, LEFT_WIDTH//2-25])
            for hand in (None, HandState("left", FingerState())):
                missing = render(HandFrame(3, 99, hand, right))[28:112]
                self.assertFalse(((missing[:, :, 2] > 180) & (missing[:, :, 1] < 80)).any())
