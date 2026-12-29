from contextlib import contextmanager
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from examples.exposure import ExposureGuard


class ExposureTests(TestCase):
    def setUp(self):
        self.events = []

        @contextmanager
        def temporary(index):
            self.events.append(("short", index))
            try:
                yield
            finally:
                self.events.append("restore")

        mock = patch("examples.exposure.short_exposure", side_effect=temporary)
        self.control = mock.start()
        self.addCleanup(mock.stop)
        self.guard = ExposureGuard(0)
        self.addCleanup(self.guard.close)
        self.now = 0
        self.guard.update(0, None)

    def window(self, frames, light):
        image = np.full((64, 64, 3), light, dtype=np.uint8)
        for i in range(1, frames + 1):
            self.guard.update(self.now + round(500*i/frames), image)
        self.now += 500

    def test_darkness_alone_and_short_stalls_do_not_change_exposure(self):
        for frames in [15, 15, 10, 15, 10]:
            self.window(frames, 3)
        self.assertEqual(self.events, [])

    def test_slow_capture_then_light_recovers(self):
        for frames in [10, 10, 15, 15]:
            self.window(frames, 3)
        self.window(15, 24)
        self.assertTrue(self.guard.manual)
        self.window(15, 24)
        self.assertFalse(self.guard.manual)
        self.assertEqual(self.events, [("short", 0), "restore"])

    def test_stop_in_dark_restores_once(self):
        self.window(8, 5)
        self.window(8, 5)
        self.guard.close()
        self.guard.close()
        self.assertEqual(self.events, [("short", 0), "restore"])

    def test_unsupported_control_is_not_retried(self):
        self.control.side_effect = OSError("unsupported")
        with self.assertWarns(UserWarning):
            for _ in range(5):
                self.window(10, 4)
        self.control.assert_called_once_with(0)
