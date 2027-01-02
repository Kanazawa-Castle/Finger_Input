"""Keyboard preview. 1 left, 2 left dial, S bindings."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import cv2

from core.keyboard import KeyboardDecoder
from core.keyboard_dial import DIAL, HOLD_MS
from core.recognition import HandTracker
from . import camera_preview
from .camera_trial import CameraTrial, load_handler
from .keyboard_dial import DialDisplay
from .keyboard_display import HEIGHT, PANEL_WIDTH, KeyboardDisplay
from .keyboard_sound import play_click
from .keyboard_settings import PREFERENCE, KeyboardSettings
from .latest_frame import LatestFrame


def _external_window():
    """Do not feed synthetic keys back into this preview's own shortcuts."""
    from ctypes import byref, windll, wintypes

    user32 = windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    window = user32.GetForegroundWindow()
    owner = wintypes.DWORD()
    if not window or not user32.GetWindowThreadProcessId(wintypes.HWND(window), byref(owner)):
        return None
    return window if owner.value != os.getpid() else None


def preview(args, io, *, trial=None, settings_path=PREFERENCE):
    tracker = HandTracker()
    decoder = KeyboardDecoder(hands=args.hands, dial_fingers=getattr(args, "dial_fingers", 5),
                              dial_hold_ms=getattr(args, "dial_hold_ms", HOLD_MS),
                              romaji=getattr(args, "romaji", False))
    settings = KeyboardSettings(decoder, settings_path)
    display = KeyboardDisplay(live=trial is None, romaji=decoder.romaji)
    display.sound = not getattr(args, "mute", False)
    target = None
    dial_display = DialDisplay()

    def mouse(event, x, y, flags, param):
        if settings.editing:
            settings.mouse(event, x, y, flags, param)
        elif decoder.hands == DIAL and event == cv2.EVENT_LBUTTONDOWN:
            dial_display.click(x, y, settings)

    count = 0
    with camera_preview.detector(args.device) as model:
        camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        try:
            if not camera.isOpened():
                camera.open(args.camera)
            if not camera.isOpened():
                raise RuntimeError("Cannot open camera. Check permissions or use --camera 1.")
            camera_preview._configure_capture(camera)
            exposure = camera_preview._exposure_guard(camera, args.camera)
        except BaseException:
            camera.release()
            raise

        with LatestFrame(camera, exposure) as stream, ThreadPoolExecutor(max_workers=1) as audio:
            while io.state.running:
                timestamp, image = stream.take()
                if timestamp <= tracker.previous.timestamp_ms:
                    continue
                if image.shape[1] > 960:
                    image = cv2.resize(image, (960, round(960 * image.shape[0] / image.shape[1])))
                image = cv2.flip(image, 1)
                camera_preview._brighten_if_dark(image)
                frame = camera_preview.detect(model, tracker, image, timestamp)
                # Filter before io.update: a mouse hand entering or leaving the
                # frame must not reset the dial or invalidate an ongoing hold.
                if decoder.hands == DIAL and frame.right is not None:
                    frame = replace(frame, right=None)
                count += 1
                if trial is not None:
                    trial.update(frame)
                    ready = trial.ready
                else:
                    ready = io.update(frame, camera_connected=True)
                    window = _external_window() if count > 1 else None
                    if window != target:
                        target = window
                        decoder.reset(keep_center=True)
                        decoder.ime_pending = decoder.romaji
                        display.letters = ""
                    display.waiting_for_target = window is None
                aspect = image.shape[1] / image.shape[0]
                if ready and not settings.editing:
                    output = None if display.waiting_for_target else io
                    confirmed = decoder.process(frame, output, aspect=aspect)
                    frame = decoder.recognized_frame or frame
                    if confirmed is not None:
                        display.confirm(confirmed)
                        if display.sound:
                            audio.submit(play_click)
                        print(f"[KEY CONFIRMED] {confirmed}", flush=True)
                elif not ready:
                    decoder.tracking_lost(frame.timestamp_ms, left=frame.left, aspect=aspect)
                else:
                    decoder.reset()

                height = max(540, image.shape[0]) + HEIGHT
                width = image.shape[1] + PANEL_WIDTH
                if settings.editing:
                    view = settings.render(width, height)
                elif decoder.hands == DIAL:
                    view = dial_display.render(image, frame, decoder, display, width, height)
                else:
                    view = display.render(camera_preview.render(image, frame), frame, decoder)
                cv2.imshow(camera_preview.TITLE, view)
                if count == 1:
                    cv2.setMouseCallback(camera_preview.TITLE, mouse)
                key = cv2.waitKey(1) & 255
                if settings.key(key):
                    key = -1
                if key in (27, ord("q"), ord("Q")) or (args.frames and count >= args.frames):
                    break
                if cv2.getWindowProperty(camera_preview.TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("1"):
                    decoder.set_hands(1)
                elif key == ord("2"):
                    decoder.set_hands(DIAL)
                elif decoder.hands == DIAL and key in (ord("f"), ord("F")):
                    decoder.set_dial_fingers(3 if decoder.dial_fingers == 5 else 5)
                elif decoder.hands == DIAL and key in (ord("r"), ord("R")):
                    decoder.reset()
                elif key in (ord("+"), ord("="), ord("-")):
                    decoder.adjust_hold(20 if key == ord("-") else -20)
                elif key in (ord("m"), ord("M")):
                    display.sound = not display.sound
                if trial is not None and ready and key in (ord("t"), ord("T")):
                    trial.probe()
                    display.confirm("a", probe=True)
                    print("Recent recorded actions:", trial.log.events[-3:])
    print(f"Frames processed: {count}, dropped: {stream.dropped}")


def add_dial_options(parser):
    def hold_ms(value):
        ms = int(value)
        if not 70 <= ms <= 300:
            raise argparse.ArgumentTypeError("must be between 70 and 300")
        return ms

    parser.add_argument("--dial-fingers", type=int, choices=(3, 5), default=5)
    parser.add_argument("--dial-hold-ms", type=hold_ms, default=HOLD_MS,
                        help="Dial confirmation time in ms (70-300, default %(default)s)")


def main(*, live=False):
    parser = argparse.ArgumentParser(description="Live Windows keyboard input" if live else __doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames (0: unlimited)")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--hands", type=int, choices=(1,), default=1,
                        help="1 left (default)")
    layout.add_argument("--dial", action="store_const", dest="hands", const=DIAL,
                        help="Start in left-hand dial mode")
    add_dial_options(parser)
    parser.add_argument("--mute", action="store_true", help="Start without key sounds (M toggles sound)")
    output = parser.add_mutually_exclusive_group()
    parser.add_argument("--romaji", action="store_true",
                        help="Preview hiragana and request IME On before typing in a Japanese IME window")
    output.add_argument("--live", action="store_true", default=live,
                        help="Send keys to the focused Windows application (F12 stops input)")
    if not live:
        output.add_argument("--handler", help="Trusted local module:function accepting (frame, io)")
    args = parser.parse_args()
    if args.romaji and getattr(args, "handler", None) not in (None, "examples.keyboard_input:handle"):
        parser.error("--romaji requires the built-in keyboard decoder")

    try:
        if args.live:
            from core.windows import windows_input

            print("This mode sends the configured keys to the currently focused application.")
            if args.romaji:
                print("Select Japanese IME and Romaji input in the target app. IME On precedes the first letter.")
            print("Focus an empty text document after the preview appears. F12 stops input.")
            input("Press Enter to start live keyboard input (Ctrl+C to cancel): ")
            with windows_input() as io:
                io.set_mode("keyboard")
                preview(args, io)
        elif args.handler in (None, "examples.keyboard_input:handle"):
            trial = CameraTrial("keyboard")
            with trial.io:
                preview(args, trial.io, trial=trial)
            print("Recent recorded actions:", trial.log.events)
        else:
            trial = CameraTrial("keyboard", load_handler(args.handler))
            with trial.io:
                camera_preview.run(args.camera, args.frames, trial, device=args.device)
            print("Recent recorded actions:", trial.log.events)
    except (RuntimeError, OSError, cv2.error) as error:
        raise SystemExit(str(error)) from error
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
