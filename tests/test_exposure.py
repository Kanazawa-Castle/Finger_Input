from contextlib import contextmanager
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from examples.exposure import ExposureGuard


class ExposureTests(TestCase):
    def setUp(self):
        self.events = []
        self.setting = (-6, 2)

        @contextmanager
        def camera(index):
            self.events.append(("open", index))
            try:
                yield "camera"
            finally:
                self.events.append("close")

        def set_exposure(control, slot, prop, value, mode):
            self.assertEqual((control, slot, prop), ("camera", 4, 4))
            self.setting = (value, mode)
            self.events.append(self.setting)

        self.control = self.enterContext(patch("examples.exposure._camera_control", side_effect=camera))
        self.read = self.enterContext(patch("examples.exposure._read", side_effect=lambda _: self.setting))
        self.enterContext(patch("examples.exposure._call", side_effect=set_exposure))
        self.guard = ExposureGuard(0)
        self.addCleanup(self.guard.close)

    def frame(self, now, light):
        self.guard.update(now, np.full((64, 64, 3), light, dtype=np.uint8))

    def test_dark_30fps_legacy_camera_recovers_until_capture_ends(self):
        for t in range(0, 500, 33):
            self.frame(t, 3)
        for t in range(500, 3000, 50):
            self.frame(t, 160)
        self.assertEqual(self.events, [("open", 0), (-6, 1)])
        self.guard.close()
        self.guard.close()
        self.assertEqual(self.events, [("open", 0), (-6, 1), (-6, 2), "close"])

    def test_slow_capture_and_brief_darkness_do_not_change_exposure(self):
        for t in range(0, 3000, 50):
            self.frame(t, 3 if t % 500 < 200 else 100)
        self.assertFalse(self.events)

    def test_existing_auto_and_other_manual_settings_are_untouched(self):
        for self.setting in ((-6, 1), (-4, 2)):
            with self.subTest(setting=self.setting):
                self.events.clear()
                guard = ExposureGuard(1)
                for t in range(0, 3000, 50):
                    guard.update(t, np.full((64, 64, 3), 3, dtype=np.uint8))
                guard.close()
                self.assertEqual(self.events, [("open", 1), "close"])

    def test_failed_switch_rolls_back_immediately(self):
        self.read.side_effect = [(-6, 2), (-6, 2), (-6, 2)]
        self.frame(0, 3)
        with self.assertWarns(UserWarning):
            self.frame(300, 3)
        self.assertEqual(self.events, [("open", 0), (-6, 1), (-6, 2), "close"])

    def test_unsupported_control_is_not_retried(self):
        self.control.side_effect = OSError("unsupported")
        with self.assertWarns(UserWarning):
            for t in range(0, 3000, 50):
                self.frame(t, 4)
        self.control.assert_called_once_with(0)
