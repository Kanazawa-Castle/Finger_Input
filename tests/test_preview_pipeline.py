import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.hand_state import FingerContacts, FingerState, HandFrame, HandState
from examples import camera_preview as preview


class PreviewPipelineTests(unittest.TestCase):
    def test_recorded_trials_show_preview_by_default(self):
        for mode in ("mouse", "keyboard"):
            for args, expected in (([], True), (["--preview"], True), (["--no-preview"], False)):
                with (self.subTest(mode=mode, args=args), patch("sys.argv", [mode, *args]),
                      patch.object(preview, "run") as run):
                    preview.main(mode)
                    self.assertIs(run.call_args.kwargs["preview"], expected)

    def test_live_mouse_only_shows_preview_on_request(self):
        for args, expected in (([], False), (["--preview"], True), (["--no-preview"], False)):
            trial = preview.CameraTrial("mouse")
            with (self.subTest(args=args), patch("sys.argv", ["mouse", "--live", *args]),
                  patch("core.windows.windows_input", return_value=trial.io),
                  patch.object(preview, "run") as run):
                preview.main("mouse")
                self.assertIs(run.call_args.kwargs["preview"], expected)
                self.assertIs(run.call_args.kwargs["live_mouse"], trial.io)

    def test_headless_follow_dispatches_all_frames_without_ui_or_worker(self):
        stream = Mock(dropped=0)
        stream.take.side_effect = [(i, np.zeros((480, 640, 3), np.uint8)) for i in (1, 2, 3)]
        trial = preview.CameraTrial("mouse")
        frames = [HandFrame(i, i) for i in (1, 2, 3)]
        with (trial.io, patch.object(trial, "dispatch", wraps=trial.dispatch) as dispatch,
              patch.object(preview, "detect", side_effect=frames) as detect,
              patch.object(preview, "_follow_preview") as overview,
              patch.object(preview, "ThreadPoolExecutor") as worker,
              patch.object(preview, "render") as render, patch.object(preview, "_preview_key") as key,
              patch.object(preview.cv2, "imshow") as show,
              patch.object(preview.cv2, "destroyAllWindows") as destroy):
            preview._preview(stream, None, preview.HandTracker(), 3, trial, None, None,
                             far=(2, .5, .5), follow=True, preview=False)
        self.assertEqual([call.args[0] for call in dispatch.call_args_list], frames)
        self.assertEqual(detect.call_count, 3)
        for unused in (overview, worker, render, key, show, destroy):
            unused.assert_not_called()
        stream.stop.assert_called_once()

    def test_headless_emergency_stop_prevents_dispatch_and_pauses_cursor(self):
        stream = Mock(dropped=0)
        stream.take.return_value = 33, np.zeros((64, 64, 3), np.uint8)
        settings = Mock()
        trial = preview.CameraTrial("mouse")
        with trial.io, patch.object(preview, "detect") as detect:
            trial.io.emergency_stop()
            detect.return_value = HandFrame(0, 33)
            preview._preview(stream, None, preview.HandTracker(), 0, None, trial.io, settings,
                             preview=False)
        settings.handle.assert_not_called()
        settings.pause.assert_called_once()
        stream.stop.assert_called_once()

    def test_headless_mouse_click_uses_the_same_handler_without_drawing(self):
        from examples.mouse_settings import MouseSettings

        settings = MouseSettings()
        trial = preview.CameraTrial("mouse", clock_ms=lambda: tracker.previous.timestamp_ms)
        tracker = preview.HandTracker()
        stream = Mock(dropped=0)
        stream.take.side_effect = [(i * 33, np.zeros((64, 64, 3), np.uint8)) for i in range(5)]
        peace = HandState("right", FingerState(False, True, True, False, False),
                          finger_contacts=FingerContacts(False, False))
        pinch = HandState("right", finger_contacts=FingerContacts(True, False))
        hands = iter((peace, peace, peace, pinch, peace))

        def detect(model, tracker, image, timestamp, rgb):
            tracker.previous = HandFrame(timestamp // 33, timestamp, right=next(hands))
            return tracker.previous

        with (trial.io, settings.session(trial.io), patch.object(preview, "detect", detect),
              patch.object(settings, "draw") as draw, patch.object(preview.cv2, "imshow") as show):
            preview._preview(stream, None, tracker, 5, None, trial.io, settings, preview=False)
        self.assertEqual(trial.log.events, [("mouse_press", "left"), ("mouse_release", "left")])
        draw.assert_not_called()
        show.assert_not_called()

    def test_overlap_keeps_rendered_pixels_and_results_in_order(self):
        main = threading.get_ident()
        stream = Mock(dropped=0)
        stream.take.side_effect = [(i, np.full((32, 1280, 3), i, np.uint8))
                                   for i in range(1, 5)]
        completed = [threading.Event() for _ in range(5)]
        displayed = []
        dispatched = []

        def detect(model, tracker, image, timestamp, rgb):
            self.assertNotEqual(threading.get_ident(), main)
            self.assertTrue(np.all(image == 4 * timestamp))
            completed[timestamp].set()
            return HandFrame(timestamp, timestamp)

        def update(frame):
            self.assertEqual(threading.get_ident(), main)
            i = frame.timestamp_ms
            if i < 4:
                self.assertTrue(completed[i + 1].wait(2))
            dispatched.append(i)
            return ()

        def render(image, frame, footer):
            self.assertEqual(threading.get_ident(), main)
            i = frame.timestamp_ms
            self.assertTrue(np.all(image == 4 * i))
            displayed.append(i)
            return image

        with (patch.object(preview, "detect", detect), patch.object(preview, "render", render),
              patch.object(preview.cv2, "imshow"), patch.object(preview, "_preview_key", return_value=255),
              patch.object(preview.cv2, "getWindowProperty", return_value=1),
              patch.object(preview.cv2, "destroyAllWindows")):
            trial = Mock(update=update, ready=True)
            preview._preview(stream, None, preview.HandTracker(), 4, trial, None, None)
        self.assertEqual(dispatched, [1, 2, 3, 4])
        self.assertEqual(displayed, [1, 2, 3, 4])
        self.assertEqual(stream.take.call_count, 4)
        stream.stop.assert_called_once()

    def test_follow_dispatches_before_overview_and_keeps_matching_frame(self):
        stream = Mock(dropped=0)
        images = [np.full((720, 1280, 3), value, np.uint8) for value in (20, 120, 160)]
        stream.take.side_effect = list(enumerate(images, 1))
        order = []
        overview = preview._follow_preview

        def prepare(full, region, buffer):
            order.append("overview")
            return overview(full, region, buffer)

        def render(image, frame, footer):
            order.append("render")
            self.assertEqual(image.shape, (540, 960, 3))
            self.assertEqual(image[0, 0, 0], (80, 120, 160)[frame.timestamp_ms - 1])
            return image

        def detect(model, tracker, image, timestamp, rgb, region):
            self.assertEqual(image.shape, (360, 360, 3))
            return HandFrame(timestamp, timestamp)

        trial = Mock(ready=True, update=Mock(side_effect=lambda frame: order.append("input") or ()))
        with (patch.object(preview, "detect", detect), patch.object(preview, "render", render),
              patch.object(preview, "_follow_preview", prepare), patch.object(preview.cv2, "imshow"),
              patch.object(preview, "_preview_key", return_value=255),
              patch.object(preview.cv2, "getWindowProperty", return_value=1),
              patch.object(preview.cv2, "destroyAllWindows")):
            preview._preview(stream, None, preview.HandTracker(), 3, trial, None, None,
                             far=(2, .5, .5), follow=True)
        self.assertEqual(order, ["input", "overview", "render"] * 3)
        self.assertTrue(np.all(images[0] == 20))

    def test_capture_error_reaches_caller_and_stops_reader(self):
        stream = Mock()
        stream.take.side_effect = RuntimeError("camera disconnected")
        with (patch.object(preview.cv2, "destroyAllWindows"),
              self.assertRaisesRegex(RuntimeError, "camera disconnected")):
            preview._preview(stream, None, preview.HandTracker(), 0, None, None, None)
        stream.stop.assert_called_once()
