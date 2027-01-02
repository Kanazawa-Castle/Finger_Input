"""One camera, tracker and input controller for the three keyboard layouts and mouse."""
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from time import monotonic_ns

import cv2
import numpy as np
from PIL import Image, ImageDraw

from core.input_controller import InputController, Recorder
from core.keyboard import KeyboardDecoder, TWO_HAND_SHAPES, full_bits
from core.keyboard_dial import DIAL
from . import camera_preview as camera
from .keyboard_camera import _external_window
from .keyboard_dial import DialDisplay
from .keyboard_display import HEIGHT, KeyboardDisplay
from .keyboard_settings import KeyboardSettings
from .mouse_settings import MouseSettings

LABELS = ("Standby", "Left", "Grid", "Dial")
LAYOUTS = {1: 1, 2: 2, 3: DIAL}


@lru_cache(maxsize=16)
def _mode_bar(width, choice, live, status):
    bar = Image.new("RGB", (width, 46), "#10161f")
    draw = ImageDraw.Draw(bar)
    labels = ("待機", "左手", "両手", "ダイヤル") if camera.JP else LABELS
    label = ("実入力  F12 停止" if live else "記録のみ  Q 終了") if camera.JP else (
        "LIVE  F12 stop" if live else "TEST  Q exit")
    draw.text((16, 23), label, anchor="lm", font=camera.SMALL,
              fill="#ff8181" if live else "#72e3c2")
    step = (width - 160) / 5
    for i, name in enumerate((*labels, status)):
        x = 150 + i * step
        active = i == choice
        draw.rounded_rectangle((x, 6, x+step-6, 40), radius=8,
                               fill="#72e3c2" if active else "#222e3a")
        draw.text((x+step/2-3, 23), f"{i}  {name}" if i < 4 else f"M  {status}", anchor="mm", font=camera.SMALL,
                  fill="#10161f" if active else "#e5edf8")
    return cv2.cvtColor(np.asarray(bar), cv2.COLOR_RGB2BGR)


@contextmanager
def _live_shortcuts():
    """Reserve F6 through F9 only during a windowless Windows session."""
    from ctypes import byref, windll, wintypes

    user = windll.user32
    registered = []
    message = wintypes.MSG()

    def poll():
        selected = None
        # Only consume WM_HOTKEY from this thread. Keep the last choice.
        while user.PeekMessageW(byref(message), None, 0x0312, 0x0312, 1):
            if message.wParam in registered:
                selected = message.wParam - 1
        return selected

    try:
        for index in range(4):
            if not user.RegisterHotKey(None, index + 1, 0x4000, 0x75 + index):
                raise RuntimeError(f"F{6+index} is unavailable. Use --preview instead.")
            registered.append(index + 1)
        yield poll
    finally:
        for token in registered:
            user.UnregisterHotKey(None, token)


class IntegratedInput:
    def __init__(self, io, *, live=False, romaji=False, recorder=None, poll=None):
        self.io = io
        self.live = live
        self.recorder = recorder
        self.poll = poll
        self.decoder = KeyboardDecoder(romaji=romaji)
        self.keyboard = KeyboardSettings(self.decoder)
        self.pointer = MouseSettings()
        self.display = KeyboardDisplay(live=live, romaji=romaji)
        self.dial = DialDisplay()
        self.bar_bounds = None
        self.target = None
        self.choice = 0
        self.status = "WAIT"
        self.ready = False

    def select(self, choice):
        if choice not in range(4):
            raise ValueError("Unknown input mode")
        with self.pointer.cursor.lock:
            self.pointer.pause()
            self.io.set_mode("standby")
            self.decoder.reset()
            self.decoder.ime_pending = self.decoder.romaji
            self.target = None
            self.display.waiting_for_target = False
            self.display.letters = ""
            self.ready = False
            self.status = "WAIT"
            if choice in LAYOUTS:
                self.decoder.set_hands(LAYOUTS[choice])
                self.io.set_mode("combined")
            self.choice = choice
        if self.poll:
            print("Mode:", LABELS[choice], flush=True)

    def process(self, frame, aspect):
        if self.poll:
            choice = self.poll()
            if choice is not None:
                self.select(choice)
        with self.pointer.cursor.lock:
            self.ready = self.io.update(frame, camera_connected=True)
            if self.recorder is not None:
                del self.recorder.events[:-20]
            if not self.choice or not self.ready or self.keyboard.editing or self.pointer.editing:
                self.pointer.pause()
                self.status = "WAIT"
                if self.decoder.last_frame_id is not None:
                    self.decoder.reset()
                return
            # Left-hand typing and right-hand pointing share the same frame.
            if self.io.mouse_only_frame:
                self.decoder.reset()
                self.status = self.pointer.handle(frame, self.io)
                return
            # Grid layout needs the refined left hand before dispatching motion.
            if self.choice != 2:
                self.status = self.pointer.handle(frame, self.io)
        self._keyboard(frame, aspect)
        if self.choice == 2:
            effective = self.decoder.recognized_frame or frame
            with self.pointer.cursor.lock:
                if full_bits(effective.left) in TWO_HAND_SHAPES:
                    self.pointer.pause()
                    self.status = "GRID"
                else:
                    self.status = self.pointer.handle(frame, self.io)

    def _keyboard(self, frame, aspect):
        if self.live:
            target = _external_window()
            if target != self.target:
                self.decoder.reset()
                self.decoder.ime_pending = self.decoder.romaji
                self.display.letters = ""
                self.target = target
            self.display.waiting_for_target = target is None
        if self.display.waiting_for_target:
            self.decoder.reset()
            return
        confirmed = self.decoder.process(frame, self.io, aspect=aspect)
        if confirmed is not None:
            self.display.confirm(confirmed)

    def key(self, key):
        if self.pointer.editing:
            self.pointer.key(key)
            return True
        if self.choice and self.keyboard.key(key):
            self.pointer.pause()
            return True
        if key in (ord("m"), ord("M")):
            self.decoder.reset()
            self.pointer.open()
            return True
        if ord("0") <= key <= ord("3"):
            self.select(key - ord("0"))
            return True
        if (self.choice in LAYOUTS and self.recorder is not None and self.ready
                and key in (ord("t"), ord("T"))):
            if self.io.key_tap("a"):
                self.display.confirm("a", probe=True)
            return True
        if self.choice == 3:
            if key in (ord("f"), ord("F")):
                self.decoder.set_dial_fingers(3 if self.decoder.dial_fingers == 5 else 5)
            elif key in (ord("r"), ord("R")):
                self.decoder.reset()
            elif key in (ord("+"), ord("="), ord("-")):
                self.decoder.adjust_dial_hold(20 if key == ord("-") else -20)
        return False

    def mouse(self, event, x, y, flags, param):
        if self.bar_bounds and y >= self.bar_bounds[1]:
            if (event == cv2.EVENT_LBUTTONDOWN and not self.keyboard.editing
                    and not self.pointer.editing):
                width, top = self.bar_bounds
                step = (width - 160) / 5
                index, offset = divmod(x - 150, step)
                if 0 <= index < 5 and offset <= step - 6 and 6 <= y-top <= 40:
                    if index == 4:
                        self.key(ord("m"))
                    else:
                        self.select(int(index))
            return
        if self.pointer.editing:
            self.pointer.mouse(event, x, y, flags, param)
        elif self.keyboard.editing:
            self.keyboard.mouse(event, x, y, flags, param)
        elif self.choice == 3 and event == cv2.EVENT_LBUTTONDOWN:
            self.dial.click(x, y, self.keyboard)

    def render(self, image, frame, footer):
        width = image.shape[1] + camera.PANEL_WIDTH
        height = max(540, image.shape[0]) + HEIGHT
        if self.pointer.editing:
            view = camera.render(image, frame)
            self.pointer.draw(view, camera.FONT, camera.SMALL, camera.JP)
        elif self.choice in LAYOUTS:
            hand_frame = self.decoder.recognized_frame or frame
            if self.keyboard.editing:
                view = self.keyboard.render(width, height)
            elif self.choice == 3:
                view = self.dial.render(image, hand_frame, self.decoder, self.display, width, height)
            else:
                view = self.display.render(camera.render(image, hand_frame), hand_frame, self.decoder)
        else:
            view = camera.render(image, frame)
        status = "Mouse settings" if self.pointer.editing else self.status if self.choice else "Mouse off"
        bar = _mode_bar(width, self.choice, self.live, status)
        top = view.shape[0]
        view = cv2.copyMakeBorder(view, 0, len(bar) + 26 * len(footer), 0, 0, cv2.BORDER_CONSTANT,
                                  value=(32, 26, 21))
        for i, line in enumerate(footer):
            cv2.putText(view, line, (14, top + 18 + 26*i), cv2.FONT_HERSHEY_SIMPLEX,
                        .47, (235, 235, 235), 1, cv2.LINE_AA)
        view[-len(bar):] = bar
        self.bar_bounds = width, len(view) - len(bar)
        return view


def run_integrated(args, capture):
    recorder = None
    if args.live:
        from core.windows import windows_input

        print("LIVE: sends keyboard and mouse input to Windows. F12 stops input.")
        if not capture["preview"]:
            print("F6 standby / F7 left / F8 grid / F9 dial. Mouse active with all layouts.")
        input("Press Enter to enable live input (Ctrl+C to cancel): ")
        session = windows_input()
    else:
        recorder = Recorder()
        session = InputController(recorder, clock_ms=lambda: monotonic_ns() // 1_000_000)
    keys = _live_shortcuts() if args.live and not capture["preview"] else nullcontext()
    with session as io, keys as poll:
        app = IntegratedInput(io, live=args.live, romaji=args.romaji, recorder=recorder, poll=poll)
        with app.pointer.session(io):
            app.select(args.start)
            camera.run(args.camera, args.frames, app=app, **capture)


if __name__ == "__main__":
    camera.main("integrated")
