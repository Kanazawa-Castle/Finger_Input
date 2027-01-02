import os
import signal
import sys
import unittest
from _thread import interrupt_main
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from core.hand_state import FingerState, HandState
from core.input_controller import InputController, Recorder
from core.mock_data import MockFrames


@unittest.skipUnless(find_spec("PySide6"), "Optional tray dependencies are not installed")
class TrayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from examples import tray
        cls.ui = tray
        with patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"):
            cls.qt = tray.QApplication.instance() or tray.QApplication([])
        cls.qt.setQuitOnLastWindowClosed(False)

    def setUp(self):
        from examples.integrated import IntegratedInput
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.prefs = self.ui.QSettings(str(self.folder / "guide.ini"), self.ui.QSettings.IniFormat)
        self.frames = MockFrames()
        self.log = Recorder()
        self.io = self.enterContext(InputController(self.log))
        self.enterContext(patch("examples.keyboard_settings.read_layouts", side_effect=FileNotFoundError))
        self.app = IntegratedInput(self.io, recorder=self.log)
        self.enterContext(self.app.pointer.session(self.io))
        self.app.select(1)
        self.session = self.ui.TraySession(self.app)
        self.tray = self.ui.Tray(self.session, self.prefs)
        self.addCleanup(self.tray.guide.hide)
        self.hand = HandState("left", FingerState(False, True, True, True, True))

    def feed(self, count=1):
        for _ in range(count):
            self.session.process(self.frames.next(left=self.hand), 1)
        self.tray.refresh()
        self.qt.processEvents()

    def test_click_through_and_hand_guide_uses_bindings_and_red_dots(self):
        from PIL import ImageColor
        from examples.keyboard_hands import RED
        self.feed(2)
        guide = self.tray.guide
        self.assertTrue(guide.isVisible())
        for flag in (self.ui.Qt.WindowTransparentForInput, self.ui.Qt.WindowDoesNotAcceptFocus,
                     self.ui.Qt.WindowStaysOnTopHint):
            self.assertTrue(guide.windowFlags() & flag)
        self.assertTrue(guide.testAttribute(self.ui.Qt.WA_ShowWithoutActivating))
        before = self.session.image
        self.assertIn(bytes(ImageColor.getrgb(RED)), before.crop((370, 30, 460, 120)).tobytes())
        self.app.decoder.set_layout(1, {("binary", "00001"): "z"})
        self.feed()
        self.assertNotEqual(before.crop((6, 6, 57, 36)).tobytes(),
                            self.session.image.crop((6, 6, 57, 36)).tobytes())

    def test_guide_prefs_survive_restart_and_hiding_does_not_stop_input(self):
        self.feed()
        area = self.qt.primaryScreen().availableGeometry()
        guide = self.tray.guide
        self.assertEqual(guide.geometry().right(), area.right() - self.ui.MARGIN)
        self.assertEqual(guide.geometry().bottom(), area.bottom() - self.ui.MARGIN)
        width = guide.width()
        for key, value in (("side", "left"), ("size", 0), ("opacity", 70),
                           ("sound", False), ("visible", False)):
            self.tray.change(key, value)
        self.feed(12)
        self.assertFalse(guide.isVisible())
        self.assertEqual(self.log.events, [("key_press", "a"), ("key_release", "a")])
        self.app.display.sound = True
        prefs = self.ui.QSettings(self.prefs.fileName(), self.ui.QSettings.IniFormat)
        self.tray = self.ui.Tray(self.session, prefs)
        self.addCleanup(self.tray.guide.hide)
        self.assertFalse(self.app.display.sound)
        self.assertFalse(self.session.visible)
        self.tray.change("visible", True)
        self.feed()
        guide = self.tray.guide
        self.assertEqual(guide.x(), area.left() + self.ui.MARGIN)
        self.assertLess(guide.width(), width)
        self.assertAlmostEqual(guide.windowOpacity(), .70, delta=.01)

    def test_dial_moves_from_first_detection_before_focus_or_calibration(self):
        self.app.live = True
        self.tray.choose(2)
        self.hand = None
        self.feed()
        waiting = self.session.image
        with patch("examples.integrated._external_window", return_value=None) as target:
            for x, group in ((.7, 0), (.3, 4), (.5, 2)):
                points = [(.5, .6, 0)] * 21
                points[9] = (x, .4, 0)
                self.hand = HandState("left", landmarks=tuple(points))
                self.feed()
                self.assertFalse(self.app.decoder.armed)
                self.assertEqual(self.app.decoder.dial.group, group)
                self.assertNotEqual(self.session.image.tobytes(), waiting.tobytes())
            target.return_value = 123
            self.hand = HandState("left", FingerState(True, True, True, True, True),
                                  landmarks=tuple(points))
            self.feed(5)
            self.assertTrue(self.app.decoder.armed)
        self.assertFalse(self.log.events)

    def test_menu_shortcuts_dial_and_standby(self):
        self.tray.modes[2].trigger()
        points = [(0.5, 0.6, 0)] * 21
        points[9] = (0.5, 0.4, 0)
        self.hand = HandState("left", FingerState(True, True, True, True, True), landmarks=tuple(points))
        self.feed(10)
        self.assertTrue(self.app.decoder.armed)
        before = self.session.image
        self.hand = HandState("left", FingerState(False, True, True, True, True), landmarks=tuple(points))
        self.feed(6)
        self.assertEqual(self.log.events, [("key_press", "a"), ("key_release", "a")])
        self.assertNotEqual(before.tobytes(), self.session.image.tobytes())
        guide = self.tray.guide
        self.assertTrue(guide.pixels.hasAlphaChannel())
        pixels = guide.grab().toImage()
        self.assertEqual(pixels.pixelColor(20, 20).alpha(), 0)
        self.assertEqual(pixels.pixelColor(pixels.width()//2, pixels.height()-12).alpha(), 0)
        self.assertEqual(pixels.pixelColor(round(pixels.width()*.60), round(pixels.height()*.41)).alpha(), 255)
        area = self.qt.primaryScreen().availableGeometry()
        self.assertEqual(guide.geometry().right(), area.right() - self.ui.DIAL_MARGIN)
        for size in (0, 1, 2):
            for side in ("left", "right"):
                self.tray.change("size", size)
                self.tray.change("side", side)
                self.feed()
                self.assertEqual(guide.geometry().bottom(), area.bottom() - self.ui.DIAL_MARGIN)
                gap = guide.x()-area.x() if side == "left" else area.right()-guide.geometry().right()
                self.assertEqual(gap, self.ui.DIAL_MARGIN)
                self.assertTrue(area.contains(guide.geometry()))
        self.app.poll = Mock(side_effect=[0, 1])
        self.feed()
        self.assertFalse(self.tray.guide.isVisible())
        self.assertFalse(self.tray.bindings.isEnabled())
        self.feed()
        self.assertTrue(self.tray.modes[1].isChecked())
        self.assertTrue(self.tray.guide.isVisible())

    def test_menu_and_dialog_pause_the_decoder(self):
        self.feed(4)
        self.session.set_menu_open(True)
        self.feed(12)
        self.session.set_menu_open(False)
        self.feed(1)
        self.assertFalse(self.log.events)
        with patch.object(self.ui.BindingsDialog, "exec", side_effect=lambda: self.feed(12)):
            self.tray.edit()
        self.assertFalse(self.log.events)
        self.assertFalse(self.app.keyboard.editing)
        self.feed(10)
        self.assertEqual(self.log.events, [("key_press", "a"), ("key_release", "a")])

    def test_tray_cli_uses_recorder_and_exits_when_worker_finishes(self):
        ui = self.ui
        with (patch("sys.argv", ["integrated", "--tray", "--start", "2", "--frames", "3"]),
              patch.object(ui, "_live_shortcuts", return_value=nullcontext()),
              patch.object(ui, "watch_f12", return_value=nullcontext()) as listener,
              patch.object(ui, "QSystemTrayIcon", wraps=ui.QSystemTrayIcon) as icon,
              patch.object(ui.QStandardPaths, "writableLocation", return_value=str(self.folder)),
              patch.object(ui.camera, "run") as run):
            icon.isSystemTrayAvailable.return_value = True
            icon.return_value = Mock()
            ui.camera.main("integrated")
        self.assertEqual(run.call_args.args, (0, 3))
        self.assertFalse(run.call_args.kwargs["preview"])
        session = run.call_args.kwargs["app"]
        self.assertEqual(session.app.choice, 2)
        self.assertIsInstance(session.app.recorder, Recorder)
        listener.assert_called_once_with(session.io)
        self.assertFalse(session.io.state.running)
        icon.return_value.hide.assert_called_once()

    def check_emergency_stop(self, *, ctrl_c):
        # Keep the camera worker alive until the real Qt event loop stops it.
        ui = self.ui
        finished = Event()
        previous = signal.getsignal(signal.SIGINT)
        keyboard = Mock()

        class Listener:
            def __init__(self, on_press):
                self.on_press = on_press

            def __enter__(self):
                ui.QTimer.singleShot(50, interrupt_main if ctrl_c else lambda: self.on_press(keyboard.Key.f12))

            def __exit__(self, *exc):
                finished.set()

        keyboard.Listener = Listener
        fake = SimpleNamespace(keyboard=keyboard, mouse=Mock())

        def camera_loop(*args, app, **kwargs):
            for _ in range(150):
                if not app.io.state.running:
                    return
                finished.wait(.01)
            self.fail("Tray did not stop the camera worker")

        with (patch.dict(sys.modules, pynput=fake), patch.object(sys, "platform", "win32"),
              patch.object(ui, "_live_shortcuts", side_effect=RuntimeError("busy")),
              patch.object(ui, "QSystemTrayIcon") as icon,
              patch.object(ui.QStandardPaths, "writableLocation", return_value=str(self.folder)),
              patch.object(ui.camera, "run", side_effect=camera_loop)):
            ui.run_tray(self.app, SimpleNamespace(camera=0, frames=0), {"preview": False})
        self.assertTrue(finished.is_set())
        self.assertTrue(self.io.state.emergency_stopped)
        self.assertIs(signal.getsignal(signal.SIGINT), previous)
        self.assertEqual(self.log.events, [])
        icon.return_value.hide.assert_called_once()
        keyboard.Controller.assert_not_called()
        fake.mouse.Controller.assert_not_called()

    def test_recorder_tray_stops_on_console_interrupt(self):
        self.check_emergency_stop(ctrl_c=True)

    def test_recorder_tray_stops_on_f12_even_when_standby(self):
        self.app.select(0)
        self.check_emergency_stop(ctrl_c=False)

    def test_full_preview_cannot_be_requested_with_tray(self):
        with (patch("sys.argv", ["integrated", "--tray", "--preview"]),
              patch("sys.stderr"), self.assertRaises(SystemExit)):
            self.ui.camera.main("integrated")
