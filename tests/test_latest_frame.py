from threading import Event
import unittest
from unittest.mock import Mock, patch

from examples.latest_frame import LatestFrame


class LatestFrameTests(unittest.TestCase):
    @patch("examples.latest_frame.monotonic_ns", side_effect=[0, 50_000_000, 100_000_000])
    def test_capture_rate_includes_overwritten_frames(self, clock):
        camera = Mock()
        camera.read.side_effect = [(True, 1), (True, 2), (True, 3), OSError("done")]
        stream = LatestFrame(camera)
        self.assertIsNone(stream.capture_fps)
        stream._capture()
        self.assertEqual(stream.capture_fps, 20)
        self.assertEqual(stream.dropped, 2)

    def test_only_newest_survives(self):
        blocked, finish = Event(), Event()
        frames = iter([1, 2, 3])

        def read():
            image = next(frames, None)
            if image is None:
                blocked.set()
                finish.wait(2)
            return image is not None, image

        camera = Mock(read=read)
        with LatestFrame(camera) as stream:
            self.assertTrue(blocked.wait(2))
            self.assertEqual(stream.take()[1], 3)
            self.assertEqual(stream.dropped, 2)
            finish.set()
            with self.assertRaises(RuntimeError):
                stream.take()
        camera.release.assert_called_once()

    def test_error_supersedes_pending_image(self):
        camera = Mock()
        camera.read.side_effect = [(True, 1), OSError("disconnected")]
        released = Event()
        camera.release.side_effect = released.set
        with LatestFrame(camera) as stream:
            self.assertTrue(released.wait(2))
            with self.assertRaisesRegex(RuntimeError, "disconnected"):
                stream.take()
