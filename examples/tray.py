"""Windows tray and click-through desktop guide for the integrated input loop."""
import signal
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Lock

import cv2
from PIL import ImageOps
from PySide6.QtCore import QSettings, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QActionGroup, QColor, QIcon, QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QApplication, QDialog, QMenu, QSystemTrayIcon, QWidget

from core.windows import watch_f12
from . import camera_preview as camera
from .integrated import _live_shortcuts
from .keyboard_display import hand_guide
from .keyboard_settings import HEIGHT, WIDTH


MODES = ("一時停止", "片手", "左手ダイヤル")
SIZES = (0.8, 1, 1.25)
MARGIN = 16
DIAL_MARGIN = 2


class TraySession:
    """Serialize menu actions with input. Publish only the latest rendered guide."""

    def __init__(self, app):
        self.app = app
        self.io = app.io
        self.lock = Lock()
        self.visible = True
        self.side = "right"
        self.menu_open = False
        self.editing = False
        self.image = None
        self.shortcut_error = False

    def select(self, mode):
        with self.lock:
            self.app.select(mode)
            self.image = None

    def set_menu_open(self, opened):
        with self.lock:
            self.menu_open = opened
            if opened:
                self.app.pointer.pause()
                self.app.decoder.reset(keep_center=True)

    def process(self, frame, aspect):
        with self.lock:
            app = self.app
            if self.menu_open or self.editing:
                # Keep tracking loss and releases current while gestures are paused.
                with app.pointer.cursor.lock:
                    self.io.update(frame, camera_connected=True)
                return
            app.process(frame, aspect)
            if not app.choice or not self.visible:
                self.image = None
                return
            recognized = app.decoder.recognized_frame
            if recognized:
                frame = replace(frame, left=recognized.left)
            if app.choice == 2:
                self.image = app.dial.guide(frame, app.decoder, side=self.side)
            else:
                self.image = ImageOps.expand(hand_guide(frame, app.decoder), border=6, fill="white")

    def run(self, args, capture):
        # Win32 thread hotkeys must be read on their registering thread, away
        # from Qt's own message pump. Keep the menu usable on shortcut conflicts.
        with ExitStack() as stack:
            try:
                self.app.poll = stack.enter_context(_live_shortcuts())
            except RuntimeError:
                self.shortcut_error = True
            camera.run(args.camera, args.frames, app=self, **capture)


class Guide(QWidget):
    def __init__(self):
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                         Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.source = None
        self.pixels = QImage()

    def present(self, image, side, size, opacity):
        if image is None:
            self.hide()
            return
        if image is not self.source:
            self.source = image
            data = image.tobytes()
            fmt = QImage.Format_RGBA8888 if image.mode == "RGBA" else QImage.Format_RGB888
            self.pixels = QImage(data, image.width, image.height, image.width * len(image.getbands()), fmt).copy()
            self.update()
        area = QApplication.primaryScreen().availableGeometry()
        dial = image.mode == "RGBA"
        margin = DIAL_MARGIN if dial else MARGIN
        scale = min((556 / 736 if dial else 1) * SIZES[size], (area.width() - 2*margin) / image.width,
                    (area.height() - 2*margin) / image.height)
        w, h = round(image.width * scale), round(image.height * scale)
        x = area.left() + margin if side == "left" else area.right() + 1 - margin - w
        self.setGeometry(x, area.bottom() + 1 - margin - h, w, h)
        self.setWindowOpacity(opacity / 100)
        if not self.isVisible():
            self.show()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            painter.setCompositionMode(QPainter.CompositionMode_Source)
            if not self.pixels.hasAlphaChannel():
                path = QPainterPath()
                path.addRoundedRect(self.rect().toRectF(), 12, 12)
                painter.setClipPath(path)
            painter.drawImage(self.rect(), self.pixels)


class BindingsDialog(QDialog):
    """Use the preview's keyboard editor and its existing save/cancel rules."""

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.setWindowTitle("Finger Input   ·   キー割り当て（入力一時停止中）")
        area = QApplication.primaryScreen().availableGeometry()
        scale = min(1, (area.width()-48)/WIDTH, (area.height()-88)/HEIGHT)
        self.setFixedSize(round(WIDTH*scale), round(HEIGHT*scale))

    def paintEvent(self, event):
        pixels = self.settings.render(self.width(), self.height())
        image = QImage(pixels.data, self.width(), self.height(), pixels.strides[0], QImage.Format_BGR888)
        with QPainter(self) as painter:
            painter.drawImage(0, 0, image)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            point = event.position().toPoint()
            self.settings.mouse(cv2.EVENT_LBUTTONDOWN, point.x(), point.y(), 0, None)
            if not self.settings.editing:
                self.accept()
            self.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.reject()
        elif len(event.text()) == 1:
            self.settings.key(ord(event.text()))
            self.update()


def tray_icon(color):
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#151a20"))
        painter.drawRoundedRect(0, 0, 64, 64, 15, 15)
        painter.setBrush(QColor(color))
        for i, height in enumerate((24, 37, 46, 40, 21)):
            painter.drawRoundedRect(8+i*10, 54-height, 8, height, 4, 4)
    return QIcon(pixmap)


class Tray:
    def __init__(self, session, prefs):
        self.session = session
        self.prefs = prefs
        self.guide = Guide()
        self.icon = QSystemTrayIcon()
        self.menu = QMenu()
        self.icon.setContextMenu(self.menu)
        self.menu.aboutToShow.connect(lambda: session.set_menu_open(True))
        self.menu.aboutToHide.connect(lambda: QTimer.singleShot(0, self.resume))
        self.mode = None
        app = session.app
        self.label = ("実入力" if app.live else "記録のみ") + "  ·  F12 で緊急停止"
        self.menu.addAction(self.label).setEnabled(False)
        self.menu.addSeparator()
        group = QActionGroup(self.menu)
        self.modes = []
        for i, name in enumerate(MODES):
            action = self.menu.addAction(f"{name}\tF{6+i}")
            action.setCheckable(True)
            group.addAction(action)
            action.triggered.connect(lambda checked, n=i: self.choose(n))
            self.modes.append(action)
        self.menu.addSeparator()
        self.toggle("ガイドを表示", "visible", True)
        self.options("表示位置", "side", {"right": "右下", "left": "左下"}, "right")
        self.options("表示サイズ", "size", {0: "小", 1: "中", 2: "大"}, 1)
        self.options("不透明度", "opacity", {n: f"{n}%" for n in (50, 70, 85, 100)}, 85)
        self.menu.addSeparator()
        self.toggle("入力音", "sound", app.display.sound)
        self.bindings = self.menu.addAction("キー割り当て設定…")
        self.bindings.triggered.connect(self.edit)
        self.menu.addSeparator()
        self.menu.addAction("終了", QApplication.quit)
        self.refresh()

    def resume(self):
        if not self.menu.isVisible():
            self.session.set_menu_open(False)

    def choose(self, mode):
        self.session.select(mode)
        self.refresh()

    def change(self, key, value, *, save=True):
        with self.session.lock:
            if key == "visible":
                self.session.visible = value
            elif key == "sound":
                self.session.app.display.sound = value
            elif key == "side":
                self.session.side = value
                self.session.image = None
            else:
                setattr(self, key, value)
        if save:
            self.prefs.setValue(key, value)
            self.prefs.sync()
            self.refresh()

    def toggle(self, title, key, enabled):
        action = self.menu.addAction(title)
        action.setCheckable(True)
        value = enabled and self.prefs.value(key, True, type=bool)
        self.change(key, value, save=False)
        action.setChecked(value)
        action.triggered.connect(lambda checked: self.change(key, checked))

    def options(self, title, key, labels, default):
        menu = self.menu.addMenu(title)
        group = QActionGroup(menu)
        saved = str(self.prefs.value(key, default))
        value = next((n for n in labels if str(n) == saved), default)
        self.change(key, value, save=False)
        for n, name in labels.items():
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(value == n)
            group.addAction(action)
            action.triggered.connect(lambda checked, n=n: self.change(key, n))

    def edit(self):
        session = self.session
        with session.lock:
            session.editing = True
            session.app.pointer.pause()
            session.app.keyboard.open()
        self.guide.hide()
        try:
            BindingsDialog(session.app.keyboard).exec()
        finally:
            with session.lock:
                session.app.keyboard.editing = False
                session.editing = False
                session.image = None

    def refresh(self):
        session = self.session
        if session.shortcut_error:
            for action, name in zip(self.modes, MODES):
                action.setText(name)
            self.icon.showMessage("Finger Input", "F6〜F8 を登録できません。メニューで切り替えてください。")
            session.shortcut_error = False
        with session.lock:
            mode = session.app.choice
            image = session.image if session.visible and not session.editing else None
        if self.mode != mode:
            self.mode = mode
            self.modes[mode].setChecked(True)
            self.bindings.setEnabled(bool(mode))
            color = "#afbed0" if not mode else "#ff8181" if session.app.live else "#72e3c2"
            self.icon.setIcon(tray_icon(color))
            self.icon.setToolTip(f"Finger Input  ·  {MODES[mode]}\n{self.label}")
        self.guide.present(image, session.side, self.size, self.opacity)


def run_tray(app, args, capture):
    qt = QApplication.instance() or QApplication(["Finger Input"])
    qt.setQuitOnLastWindowClosed(False)
    if not QSystemTrayIcon.isSystemTrayAvailable():
        raise RuntimeError("Windows system tray is unavailable. Start without --tray.")
    folder = Path(QStandardPaths.writableLocation(QStandardPaths.GenericConfigLocation))
    prefs = QSettings(str(folder / "Finger_Input" / "guide.ini"), QSettings.IniFormat)
    session = TraySession(app)
    tray = Tray(session, prefs)
    # Live sessions already run the same listener inside windows_input().
    listener = nullcontext() if app.live else watch_f12(app.io)
    interrupted = False

    def on_interrupt(signum, frame):
        # Let the timer handle Ctrl+C outside the interrupted Qt/Python code.
        nonlocal interrupted
        interrupted = True

    def stop():
        if app.io.state.running:
            app.io.emergency_stop()

    with ExitStack() as stack:
        previous = signal.signal(signal.SIGINT, on_interrupt)
        stack.callback(signal.signal, signal.SIGINT, previous)
        stack.enter_context(listener)
        worker = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="tray-camera"))
        tray.icon.show()
        stack.callback(tray.icon.hide)
        stack.callback(tray.guide.hide)
        # Stop input before waiting for the camera worker on every exit path.
        stack.callback(stop)
        if not app.live:
            print("Recorder only. Use --live to send input to Windows.", flush=True)
        print("Tray: F12 or Ctrl+C in this terminal to stop.", flush=True)
        future = worker.submit(session.run, args, capture)
        timer = QTimer()

        def tick():
            if interrupted or future.done() or not app.io.state.running:
                stop()
                qt.quit()
            else:
                tray.refresh()

        timer.timeout.connect(tick)
        timer.start(33)
        stack.callback(timer.stop)
        qt.exec()
    future.result()
