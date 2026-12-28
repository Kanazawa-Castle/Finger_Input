import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.hand_state import HandFrame
from examples import camera_preview as preview


class PreviewPipelineTests(unittest.TestCase):
    def test_overlap_keeps_rendered_pixels_and_results_in_order(self):
        main = threading.get_ident()
        stream = Mock(dropped=0)
        stream.take.side_effect = [(i, np.full((32, 1280, 3), i, np.uint8))
                                   for i in range(1, 5)]
        completed = [threading.Event() for _ in range(5)]
        displayed = []

        def detect(model, tracker, image, timestamp, rgb):
            self.assertNotEqual(threading.get_ident(), main)
            self.assertTrue(np.all(image == 4 * timestamp))
            completed[timestamp].set()
            return HandFrame(timestamp, timestamp)

        def render(image, frame, footer):
            self.assertEqual(threading.get_ident(), main)
            i = frame.timestamp_ms
            if i < 4:
                self.assertTrue(completed[i + 1].wait(2))
            self.assertTrue(np.all(image == 4 * i))
            displayed.append(i)
            return image

        with (patch.object(preview, "detect", detect), patch.object(preview, "render", render),
              patch.object(preview.cv2, "imshow"), patch.object(preview, "_preview_key", return_value=255),
              patch.object(preview.cv2, "getWindowProperty", return_value=1),
              patch.object(preview.cv2, "destroyAllWindows")):
            preview._preview(stream, None, preview.HandTracker(), 4, None, None, None)
        self.assertEqual(displayed, [1, 2, 3, 4])
        self.assertEqual(stream.take.call_count, 4)
        stream.stop.assert_called_once()

    def test_capture_error_reaches_caller_and_stops_reader(self):
        stream = Mock()
        stream.take.side_effect = RuntimeError("camera disconnected")
        with (patch.object(preview.cv2, "destroyAllWindows"),
              self.assertRaisesRegex(RuntimeError, "camera disconnected")):
            preview._preview(stream, None, preview.HandTracker(), 0, None, None, None)
        stream.stop.assert_called_once()
