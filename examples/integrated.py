"""One camera, tracker and input controller for left-hand typing and mouse."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import lru_cache
from time import monotonic_ns

import cv2
import numpy as np
from PIL import Image, ImageDraw

from core.input_controller import InputController, Recorder
from core.keyboard import KeyboardDecoder
from core.keyboard_dial import DIAL, HOLD_MS
from . import camera_preview as camera
from .keyboard_camera import _external_window
from .keyboard_dial import DialDisplay
from .keyboard_display import HEIGHT, KeyboardDisplay
from .keyboard_settings import KeyboardSettings
from .keyboard_sound import play_click
from .mouse_settings import MouseSettings

LAYOUTS = {1: 1, 2: DIAL}
LABELS = {0: "Standby", 1: "Left", 2: "Left dial"}
BUTTONS = (*LABELS, "mouse")


@lru_cache(maxsize=16)
def _mode_bar(width, choice, live, status):
    bar = Image.new("RGB", (width, 46), "#10161f")
    draw = ImageDraw.Draw(bar)
    labels = {0: "待機", 1: "片手", 2: "左手ダイヤル"} if camera.JP else LABELS
    label = ("実入力  F12 停止" if live else "記録のみ  Q 終了") if camera.JP else (
        "LIVE  F12 stop" if live else "TEST  Q exit")
    draw.text((16, 23), label, anchor="lm", font=camera.SMALL,
              fill="#ff8181" if live else "#72e3c2")
    step = (width - 160) / len(BUTTONS)
    for i, action in enumerate(BUTTONS):
        title = f"M  {status}" if action == "mouse" else f"{action}  {labels[action]}"
        x = 150 + i * step
        active = action == choice
        draw.rounded_rectangle((x, 6, x+step-6, 40), radius=8,
                               fill="#72e3c2" if active else "#222e3a")
        draw.text((x+step/2-3, 23), title, anchor="mm", font=camera.SMALL,
                  fill="#10161f" if active else "#e5edf8")
    return cv2.cvtColor(np.asarray(bar), cv2.COLOR_RGB2BGR)


@contextmanager
def _live_shortcuts():
    """Reserve F6, F7 and F8 on the thread that polls for mode changes."""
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
        for index in LABELS:
            if not user.RegisterHotKey(None, index + 1, 0x4000, 0x75 + index):
                raise RuntimeError(f"F{6+index} is unavailable. Use --preview instead.")
            registered.append(index + 1)
        yield poll
    finally:
        for token in registered:
            user.UnregisterHotKey(None, token)


class IntegratedInput:
    def __init__(self, io, *, live=False, romaji=False, recorder=None, poll=None, click=None, mute=False,
                 dial_fingers=5, dial_hold_ms=HOLD_MS):
        self.io = io
        self.live = live
        self.recorder = recorder
        self.poll = poll
        self.decoder = KeyboardDecoder(romaji=romaji, left_only=True, dial_fingers=dial_fingers,
                                       dial_hold_ms=dial_hold_ms)
        self.keyboard = KeyboardSettings(self.decoder)
        self.pointer = MouseSettings()
        self.display = KeyboardDisplay(live=live, romaji=romaji)
        self.click = click
        self.display.sound_key = "V"
        self.display.sound = not mute
        self.dial = DialDisplay()
        self.bar_bounds = None
        self.target = None
        self.choice = 0
        self.status = "WAIT"
        self.ready = False

    def select(self, choice):
        if choice not in LABELS:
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
                if not self.ready and self.choice and not self.keyboard.editing and not self.pointer.editing:
                    self.decoder.tracking_lost(frame.timestamp_ms, left=frame.left, aspect=aspect)
                elif self.decoder.last_frame_id is not None:
                    self.decoder.reset()
                return
            self.status = self.pointer.handle(frame, self.io)
        self._keyboard(frame, aspect)

    def _keyboard(self, frame, aspect):
        if self.live:
            target = _external_window()
            if target != self.target:
                self.decoder.reset(keep_center=True)
                self.decoder.ime_pending = self.decoder.romaji
                self.display.letters = ""
                self.target = target
            self.display.waiting_for_target = target is None
        output = None if self.display.waiting_for_target else self.io
        confirmed = self.decoder.process(frame, output, aspect=aspect)
        if confirmed is not None:
            self.display.confirm(confirmed)
            if self.display.sound and self.click:
                self.click()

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
        if key in (ord("v"), ord("V")):
            self.display.sound = not self.display.sound
            return True
        if self.choice and key in (ord("+"), ord("="), ord("-")):
            self.decoder.adjust_hold(20 if key == ord("-") else -20)
            return True
        if key - ord("0") in LABELS:
            self.select(key - ord("0"))
            return True
        if (self.choice in LAYOUTS and self.recorder is not None and self.ready
                and key in (ord("t"), ord("T"))):
            if self.io.key_tap("a"):
                self.display.confirm("a", probe=True)
            return True
        if self.choice == 2:
            if key in (ord("f"), ord("F")):
                self.decoder.set_dial_fingers(3 if self.decoder.dial_fingers == 5 else 5)
            elif key in (ord("r"), ord("R")):
                self.decoder.reset()
        return False

    def mouse(self, event, x, y, flags, param):
        if self.bar_bounds and y >= self.bar_bounds[1]:
            if (event == cv2.EVENT_LBUTTONDOWN and not self.keyboard.editing
                    and not self.pointer.editing):
                width, top = self.bar_bounds
                step = (width - 160) / len(BUTTONS)
                index, offset = divmod(x - 150, step)
                if 0 <= index < len(BUTTONS) and offset <= step - 6 and 6 <= y-top <= 40:
                    action = BUTTONS[int(index)]
                    if action == "mouse":
                        self.key(ord("m"))
                    else:
                        self.select(action)
            return
        if self.pointer.editing:
            self.pointer.mouse(event, x, y, flags, param)
        elif self.keyboard.editing:
            self.keyboard.mouse(event, x, y, flags, param)
        elif self.choice == 2 and event == cv2.EVENT_LBUTTONDOWN:
            self.dial.click(x, y, self.keyboard)

    def render(self, image, frame, footer):
        width = image.shape[1] + camera.PANEL_WIDTH
        height = max(540, image.shape[0]) + HEIGHT
        if self.pointer.editing:
            view = camera.render(image, frame)
            self.pointer.draw(view, camera.FONT, camera.SMALL, camera.JP)
        elif self.choice in LAYOUTS:
            recognized = self.decoder.recognized_frame
            hand_frame = replace(frame, left=recognized.left) if recognized else frame
            if self.keyboard.editing:
                view = self.keyboard.render(width, height)
            elif self.choice == 2:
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
    if args.tray:
        try:
            from .tray import run_tray
        except ImportError as error:
            raise RuntimeError("Install tray dependencies with python -m pip install -r requirements-tray.txt"
                               f" ({error})") from error
    recorder = None
    if args.live:
        from core.windows import windows_input

        print("LIVE: sends keyboard and mouse input to Windows. F12 stops input.")
        if not capture["preview"]:
            print("F6 standby / F7 left / F8 left dial. Mouse active with all layouts.")
        input("Press Enter to enable live input (Ctrl+C to cancel): ")
        session = windows_input()
    else:
        recorder = Recorder()
        session = InputController(recorder, clock_ms=lambda: monotonic_ns() // 1_000_000)
    keys = _live_shortcuts() if args.live and not capture["preview"] and not args.tray else nullcontext()
    with session as io, keys as poll, ThreadPoolExecutor(max_workers=1) as audio:
        app = IntegratedInput(io, live=args.live, romaji=args.romaji, recorder=recorder, poll=poll,
                              click=lambda: audio.submit(play_click), mute=args.mute,
                              dial_fingers=args.dial_fingers, dial_hold_ms=args.dial_hold_ms)
        with app.pointer.session(io):
            app.select(args.start)
            if args.tray:
                run_tray(app, args, capture)
            else:
                camera.run(args.camera, args.frames, app=app, **capture)


if __name__ == "__main__":
    camera.main("integrated")
