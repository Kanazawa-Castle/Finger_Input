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
        panel = layout(mode, None, None, keys)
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
        first = layout(1, None, 1, keys)
        other = layout(1, None, 1, ("z", *keys[1:]))
        self.assertEqual(first.crop((0, 0, 25, 31)).tobytes(), other.crop((0, 0, 25, 31)).tobytes())
        self.assertNotEqual(first.crop((26, 0, 51, 31)).tobytes(), other.crop((26, 0, 51, 31)).tobytes())

    def test_live_independent_hands_mirror_and_clear_missing_fingers(self):
        import numpy as np
        from examples.keyboard_display import HEIGHT, PANEL_WIDTH, KeyboardDisplay
        from examples.keyboard_hands import LIVE_WIDTH

        display = KeyboardDisplay(live=False)
        decoder = KeyboardDecoder(hands=2)
        left = HandState("left", FingerState(False, True, True, True, True))
        right = HandState("right", FingerState(True, True, True, False, True))
        for width in (640, 960):
            canvas = np.zeros((540, width+PANEL_WIDTH, 3), dtype=np.uint8)

            def render(frame):
                view = display.render(canvas, frame, decoder)
                self.assertEqual(view.shape, (540+HEIGHT, width+PANEL_WIDTH, 3))
                self.assertFalse(view[:540].any())
                live = view[-HEIGHT:, -LIVE_WIDTH:]
                return (live[:, :, 2] > 180) & (live[:, :, 1] < 80)

            both = render(HandFrame(1, 33, left, right))
            self.assertTrue(both[78, 70])   # Left palm, thumb on the right.
            self.assertTrue(both[39, 151])  # Right palm, ring near the right edge.
            self.assertFalse(both[78, 19])
            self.assertFalse(both[78, 160])
            missing = render(HandFrame(2, 66, HandState("left", FingerState()), None))
            self.assertFalse(missing[29:109].any())
            opened = HandState("right", FingerState(True, True, True, True, True))
            example = render(HandFrame(3, 99, left, opened))
            self.assertTrue(example[78, 70])
            self.assertFalse(example[29:109, 90:].any())
