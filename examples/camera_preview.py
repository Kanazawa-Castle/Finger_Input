"""Local hand recognition. Mouse input is recorded unless --live is selected."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from math import ceil, hypot, isfinite
from pathlib import Path
from time import perf_counter
from contextlib import nullcontext
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.recognition import CONTACT_LIMITS, CONTACT_TIPS, FINGERS, HandTracker
from .camera_trial import CameraTrial, load_handler
from .latest_frame import LatestFrame

MODEL = Path(__file__).resolve().parents[1] / ".models" / "hand_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/1/hand_landmarker.task")
SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
TITLE = "Finger Input | Camera preview"
VISION = mp.tasks.vision
PANEL_WIDTH = 364
BENT = (255, 111, 113)  # RGB


def _font(size):
    for name in ("meiryob.ttc", "YuGothB.ttc", "msgothic.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return None


FONT = _font(19)
SMALL = _font(14)
JP = FONT is not None and SMALL is not None
if not JP:
    FONT, SMALL = ImageFont.load_default(17), ImageFont.load_default(14)


@lru_cache(maxsize=1)
def _header():
    header = Image.new("RGB", (PANEL_WIDTH, 40), (21, 26, 32))
    ImageDraw.Draw(header).text((18, 6), "曲がっている指" if JP else "BENT FINGERS",
                                font=FONT, fill="white")
    return cv2.cvtColor(np.asarray(header), cv2.COLOR_RGB2BGR)


@lru_cache(maxsize=128)
def finger_panel(fingers, contacts=None):
    """Cache the state display separately from the continuously moving palm."""
    panel = Image.new("RGB", (PANEL_WIDTH, 158), (21, 26, 32))
    draw = ImageDraw.Draw(panel)
    if fingers is None:
        draw.text((18, 10), "手を検出していません" if JP else "No hand",
                  font=FONT, fill="#9ba9b8")
    else:
        names = ("親指", "人差し指", "中指", "薬指", "小指") if JP else FINGERS
        states = [getattr(fingers, name) for name in FINGERS]
        bent = [name for name, state in zip(names, states) if state is False]
        if bent:
            summary = ("・" if JP else ", ").join(bent)
        elif None in states:
            summary = "判定保留" if JP else "Uncertain"
        else:
            summary = "なし" if JP else "None"
        draw.text((18, 3), summary, font=FONT, fill=BENT if bent else "#becbd7")
        labels = ({False: "曲げ", True: "伸び", None: "不明"} if JP
                  else {False: "Bent", True: "Open", None: "?"})
        for i, (name, state) in enumerate(zip(names, states)):
            x = 50 + 66 * i
            color = {False: BENT, True: "#72e3c2", None: "#abb6c4"}[state]
            bg = "#512c35" if state is False else "#222e3a"
            draw.rounded_rectangle((x-31, 42, x+31, 108), radius=7, fill=bg)
            draw.text((x, 61), name, anchor="mm", font=SMALL, fill="#eef2f6")
            draw.text((x, 87), labels[state],
                      anchor="mm", font=SMALL, fill=color)
        if contacts is not None:
            draw.text((12, 133), "親指と" if JP else "Thumb", font=SMALL,
                      anchor="lm", fill="white")
            for i, pair in enumerate(CONTACT_TIPS, 1):
                state = getattr(contacts, pair)
                label = {True: "接触", False: "離れ", None: "不明"} if JP else {
                    True: "Touch", False: "Apart", None: "?"}
                x = 50 + 66 * i
                if state is True:
                    draw.rounded_rectangle((x-31, 117, x+31, 149), radius=6, fill="#ffda61")
                draw.text((x, 133), label[state], font=SMALL, anchor="mm",
                          fill="#151a20" if state is True else "#abb6c4")
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)


def detector(device="auto"):
    if MODEL.exists():
        data = MODEL.read_bytes()
    else:
        print("Downloading Google Hand Landmarker model...", flush=True)
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError(f"Model checksum mismatch. Check {MODEL}")
    if not MODEL.exists():
        MODEL.parent.mkdir(exist_ok=True)
        MODEL.write_bytes(data)
    def create(name):
        base = mp.tasks.BaseOptions(model_asset_buffer=data,
                                    delegate=mp.tasks.BaseOptions.Delegate[name])
        options = VISION.HandLandmarkerOptions(
            base_options=base, running_mode=VISION.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=.45)
        model = VISION.HandLandmarker.create_from_options(options)
        print("MediaPipe delegate:", name)
        return model

    if device != "auto":
        return create(device.upper())
    try:
        return create("GPU")
    except (ValueError, RuntimeError, OSError):
        print("GPU initialization failed. Using CPU.")
        return create("CPU")


def detect(model, tracker, image, timestamp, rgb_buffer=None, region=None):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB, dst=rgb_buffer)
    source = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = model.detect_for_video(source, timestamp)
    if region is not None:
        _restore_landmarks(result.hand_landmarks, region)
    size = region[3:] if region is not None else (image.shape[1], image.shape[0])
    return tracker.convert(result, timestamp, mirrored=True, image_size=size)


def render(image, frame, footer=()):
    height, width = image.shape[:2]
    bottom = max(540, height)
    canvas = cv2.copyMakeBorder(image, 0, bottom - height + 26 * len(footer), 0, PANEL_WIDTH,
                                cv2.BORDER_CONSTANT, value=(32, 26, 21))

    def text(msg, x, y, color=(235, 235, 235), size=0.52):
        cv2.putText(canvas, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, 1, cv2.LINE_AA)

    x = width + 18
    canvas[:40, width:] = _header()
    text("Preview only   /   Q or Esc to exit", x, 54, size=0.42)
    for side, color, top in [("left", (203, 230, 68), 82), ("right", (80, 175, 255), 316)]:
        hand = getattr(frame, side)
        panel = finger_panel(hand.fingers, hand.finger_contacts) if hand else finger_panel(None)
        canvas[top+5:top+5+len(panel), width:] = panel
        text(side.upper(), x, top, color, 0.62)
        if hand is None:
            continue
        points = [(round(px * width), round(py * height)) for px, py, _ in hand.landmarks]
        for edge in VISION.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(canvas, points[edge.start], points[edge.end], color, 2, cv2.LINE_AA)
        for pt in points:
            cv2.circle(canvas, pt, 4, (25, 25, 25), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 3, color, -1, cv2.LINE_AA)
        px, py = hand.palm_position
        text(side.upper(), int(px * width), int(py * height), color)
        text(f"{px:.2f}, {py:.2f}", x + 204, top, color)
        for i, name in enumerate(FINGERS, 1):
            if getattr(hand.fingers, name) is False:
                tip = points[4 * i]
                cv2.circle(canvas, tip, 10, (20, 20, 20), 5, cv2.LINE_AA)
                cv2.circle(canvas, tip, 10, BENT[::-1], 3, cv2.LINE_AA)
        text("Dist", x, top + 178, size=0.42)
        text("On/Off", x, top + 198, size=0.39)
        for i, (pair, tip) in enumerate(CONTACT_TIPS.items(), 1):
            ratio = (hand.contact_distances or {}).get(pair)
            on, off = CONTACT_LIMITS[pair]
            col = width + 50 + 66 * i
            text("--" if ratio is None else f"{ratio:.3f}", col-21, top+178, size=0.42)
            text(f"{on:.2f}/{off:.2f}", col-29, top+198, (165, 155, 145), 0.34)
            if getattr(hand.finger_contacts, pair) is True:
                cv2.line(canvas, points[4], points[tip], (97, 218, 255), 3, cv2.LINE_AA)
                for pt in (points[4], points[tip]):
                    cv2.circle(canvas, pt, 6, (97, 218, 255), -1, cv2.LINE_AA)
    for row, line in enumerate(footer):
        text(line, 14, bottom + 18 + 26 * row, size=0.47)
    return canvas


def _configure_capture(camera):
    width, height = cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT
    original = (camera.get(width), camera.get(height))
    if original[0] > 1280 and original[1] >= 720:
        camera.set(width, 1280)
        camera.set(height, 720)
        # Some drivers silently select a nearby mode with a different aspect ratio.
        if (camera.get(width), camera.get(height)) != (1280, 720):
            camera.set(width, original[0])
            camera.set(height, original[1])
    # Negotiate after resolution changes, which can reset the frame interval.
    fps = camera.get(cv2.CAP_PROP_FPS)
    if fps < 29.9:
        size = camera.get(width), camera.get(height)
        camera.set(cv2.CAP_PROP_FPS, 30)
        if (camera.get(width), camera.get(height)) != size:
            if fps > 0:
                camera.set(cv2.CAP_PROP_FPS, fps)
            camera.set(width, size[0])
            camera.set(height, size[1])


def run(index, limit, trial=None, *, device="auto", live_mouse=None, settings=None, mic=False,
        far=None, follow=False, preview=True, app=None):
    tracker = HandTracker()
    audio_session = nullcontext()
    if mic:
        from core.microphone import microphone
        audio_session = microphone()
    with detector(device) as model:
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if not camera.isOpened():
                camera.open(index)
            if not camera.isOpened():
                raise RuntimeError("Cannot open camera. Check Windows permissions or --camera 1.")
            _configure_capture(camera)
            exposure = None
            if camera.getBackendName() == "DSHOW" and 0 <= index < 100:
                from .exposure import ExposureGuard
                exposure = ExposureGuard(index)
        except BaseException:
            camera.release()
            raise
        session = settings.session(live_mouse or trial.io) if settings else nullcontext()
        with LatestFrame(camera, exposure) as stream, session, audio_session as audio:
            _preview(stream, model, tracker, limit, trial, live_mouse, settings, audio, far, follow,
                     preview=preview, app=app)
        if isinstance(stream.capture_fps, float):
            print(f"Camera FPS: {stream.capture_fps:.2f}")


def _far_region(image, zoom, x, y):
    height, width = image.shape[:2]
    side = max(1, round(min(height, width) / zoom))
    left = min(width - side, max(0, round((1 - x) * width - side / 2)))
    top = min(height - side, max(0, round(y * height - side / 2)))
    return width - left - side, top, side, width, height


def _far_crop(image, zoom, x, y):
    """Fixed square in preview coordinates, cropped before any downsampling."""
    x, y, side, width, _ = _far_region(image, zoom, x, y)
    return image[y:y + side, width - x - side:width - x]


def _restore_landmarks(hands, region):
    """Map preview crop coordinates back before smoothing and computing motion."""
    x, y, side, width, height = region
    if not side:  # Full-frame search uses normalized coordinates.
        return
    for hand in hands:
        for point in hand:
            point.x = (x + point.x * side) / width
            point.y = (y + point.y * side) / height
            point.z *= side / width


class _Follow:
    """Choose one crop for the next detection. Never predict input coordinates."""

    def __init__(self, far):
        self.home = far
        self.region = None
        self.seen = None
        self.count = 0
        self.last_search = None
        self.lost_partner = None
        self.wide = False
        self.tile_index = 0
        self.last_tile = None
        self.search_started = None
        self.thumbnail = None

    def _motion_center(self, image):
        """Use a coarse brightness difference only to prioritize empty-frame searches."""
        thumb = cv2.resize(image, (64, 64), interpolation=cv2.INTER_NEAREST)
        thumb = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        before, self.thumbnail = self.thumbnail, thumb
        if before is None:
            return None
        delta = cv2.blur(cv2.absdiff(before, thumb), (7, 7))
        _, peak, _, (x, y) = cv2.minMaxLoc(delta)
        if peak < 12:
            return None
        return 1 - x/64, y/64

    def _search_due(self, now, interval):
        if self.last_search is not None and now - self.last_search < interval:
            return False
        self.last_search = now
        return True

    def _search_tile(self, home, now):
        """Scan overlapping squares only while no hand is tracked."""
        _, _, minimum, width, height = home
        side = max(minimum, round(.67 * min(width, height)))
        if self.last_tile is not None and now - self.last_tile < 90:
            return home
        # Sweep the long axis first, including both edges and the midline.
        def positions(size):
            if size == side:
                return (0,)
            steps = ceil((size - side) / (.65 * side))
            return tuple(round(i * (size - side) / steps) for i in range(steps + 1))

        xs, ys = positions(width), positions(height)
        sweep = xs if width >= height else ys
        across = ys if width >= height else xs
        offsets = (round((min(width, height) - side) / 2), *across) if len(across) > 1 else across
        row, col = divmod(self.tile_index, len(sweep))
        a, b = sweep[col], offsets[row % len(offsets)]
        self.tile_index += 1
        self.last_tile = now
        return (a, b, side, width, height) if width >= height else (b, a, side, width, height)

    def locate(self, image, previous, now):
        home = _far_region(image, *self.home)
        _, _, minimum, width, height = home
        full = (0, 0, 0, width, height)  # zero side means uncropped
        if self.region is None or self.region[3:] != home[3:]:
            self.region, self.seen, self.count = home, None, 0
            self.last_search, self.lost_partner, self.wide = now, None, False
            self.tile_index, self.last_tile = 0, now
            self.search_started = now
            self.thumbnail = None
            return home
        hands = [h for h in (previous.left, previous.right) if h and h.landmarks]
        if not hands or now - previous.timestamp_ms > 400:
            self.lost_partner = None
            motion = self._motion_center(image)
            if self.seen is None or now - self.seen > 400:
                if self.seen is not None:
                    self.search_started = now
                    self.tile_index = 0
                self.region, self.seen, self.count = home, None, 0
                self.wide = False
                if self._search_due(now, 500):
                    return full
                if now - self.search_started < 500:
                    return home
                if motion and now - self.last_tile >= 90:
                    self.last_tile = now
                    # Sweep along the wider field first. A moving sleeve near a
                    # corner should not pull the crop off the opposite edge.
                    mx, my = motion
                    return _far_region(image, 1.5, mx if width >= height else self.home[1],
                                       my if height > width else self.home[2])
                return self._search_tile(home, now)
            elif now - self.seen >= 90 and self._search_due(now, 90):
                return full
            return self.region
        lost_one = self.count == 2 and len(hands) == 1
        self.thumbnail = None
        self.last_tile = now
        interval = previous.timestamp_ms - self.seen if self.seen is not None else 0
        self.seen, self.count = previous.timestamp_ms, len(hands)
        if len(hands) == 2:
            self.lost_partner = None
        if lost_one:
            self.lost_partner = now
            self.last_search = None
        if (self.lost_partner is not None and now - self.lost_partner <= 350
                and self._search_due(now, 150)):
            return full

        x, y, old, _, _ = self.region
        xs, ys = [], []
        elapsed = now - previous.timestamp_ms
        for hand in hands:
            hx = [p[0]*width for p in hand.landmarks]
            hy = [p[1]*height for p in hand.landmarks]
            if not all(map(isfinite, hx)) or not all(map(isfinite, hy)):
                return full
            dx = dy = 0
            if (not hand.tracking_reset and hand.movement_delta
                    and 0 < interval <= 100 and 0 < elapsed <= 100):
                vx, vy = hand.movement_delta
                speed = hypot(vx*width, vy*height)
                if isfinite(speed) and speed > .02 * old:
                    scale = min(elapsed / interval, 1.5, .35 * old / speed)
                    dx, dy = vx*width*scale, vy*height*scale
            xs.extend((min(hx) + min(dx, 0), max(hx) + max(dx, 0)))
            ys.extend((min(hy) + min(dy, 0), max(hy) + max(dy, 0)))

        span = max(max(xs)-min(xs), max(ys)-min(ys))
        needed = max(minimum, round(1.25 * span))
        limit = min(width, height)
        threshold = max(minimum, .92 * limit) if self.wide else limit
        self.wide = needed > threshold
        if self.wide:
            return full
        # Keep the existing scale while the hands still have a safe margin.
        if .92 * old <= needed and span <= .88 * old:
            needed = old
        side = max(needed, round(.92 * old))

        def move(origin, size, points):
            low, high = min(points), max(points)
            center = origin + old / 2
            offset = (low + high) / 2 - center
            if abs(offset) > side * .10:
                center += max(-side * .08, min(side * .08, offset))
            center = max(high - .45*side, min(low + .45*side, center))
            return max(0, min(size - side, round(center - side / 2)))

        self.region = move(x, width, xs), move(y, height, ys), side, width, height
        return self.region


def _prepare_image(image, buffer=None):
    height, width = image.shape[:2]
    if width <= 960:
        return cv2.flip(image, 1)
    resized = cv2.resize(image, (960, round(960 * height / width)), dst=buffer)
    return cv2.flip(resized, 1, dst=resized)


def _palm_level(image, hand, region):
    """Meter a small patch in preview coordinates, including rotated palms."""
    if hand is None or not hand.palm_position or not hand.landmarks:
        return None
    height, width = image.shape[:2]
    x, y = hand.palm_position
    a, b = hand.landmarks[5], hand.landmarks[17]
    dx, dy = a[0] - b[0], a[1] - b[1]
    if region and region[2]:
        ox, oy, side, w, h = region
        x, y = (x*w-ox)/side, (y*h-oy)/side
        dx, dy = dx*w/side, dy*h/side
    if not (0 <= x < 1 and 0 <= y < 1):
        return None
    x, y = round(x*width), round(y*height)
    radius = max(4, min(64, round(.30 * hypot(dx*width, dy*height))))
    step = max(1, radius // 5)
    patch = image[max(0,y-radius):y+radius:step, max(0,x-radius):x+radius:step]
    # Reject isolated reflections and background leaking into the sampled area.
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return int(np.median(gray))


def _adjust_exposure(image, previous, region, timestamp, history=None):
    """One shared LUT with independent shadow and highlight controls."""
    levels = []
    elapsed = timestamp - previous.timestamp_ms
    for side in ("left", "right"):
        hand = getattr(previous, side)
        level = _palm_level(image, hand, region) if 0 < elapsed <= 100 else None
        if history is not None:
            if level is None:
                history.pop(side, None)
            else:
                old = history.get(side)
                if (old and level and not hand.tracking_reset
                        and abs(level - old) <= 12):
                    # Smooth metering noise only. React to lighting changes now.
                    level = old + min(1., elapsed / 65) * (level - old)
                history[side] = level
        if level is not None:
            levels.append(level)
    if not levels:
        _brighten_if_dark(image)
        return
    _apply_tone(image, min(levels), max(levels))


def _apply_tone(image, dark, bright):
    shadow = max(22.5, round(dark)) if 1 <= dark < 90 else 90
    highlight = min(245, max(200, round(bright)))
    if shadow != 90 or highlight != 200:
        cv2.LUT(image, _tone_curve(shadow, highlight), dst=image)


@lru_cache(maxsize=128)
def _tone_curve(shadow, highlight):
    # Leave 120..160 and the endpoints fixed. No new saturated pixels.
    values = np.interp(np.arange(256), [0, shadow, 120, 160, highlight, 255],
                       [0, 90, 120, 160, 200, 255])
    return np.rint(values).astype(np.uint8)


def _brighten_if_dark(image):
    """With no current palm, lift shadows without clipping bright objects."""
    mean = image[::16, ::16].mean()
    if 1 <= mean < 90:
        _apply_tone(image, mean, 200)


def _preview_key():
    # Win32 can dispatch window events without sleeping. Capture paces the loop.
    if cv2.currentUIFramework() == "WIN32":
        return cv2.pollKey() & 255
    return cv2.waitKey(1) & 255


def _follow_preview(full, region, buffer):
    """Build the overview only after dispatching input for the detected crop."""
    x, y, side, width, height = region
    image = _prepare_image(full, buffer)
    _brighten_if_dark(image)
    if not side:
        return image
    sy, sx = image.shape[0] / height, image.shape[1] / width
    cv2.rectangle(image, (round(x*sx), round(y*sy)),
                  (round((x+side)*sx)-1, round((y+side)*sy)-1), (80, 225, 255), 2)
    return image


class _Recognizer:
    """One ordered VIDEO stream. Only the worker touches the tracker."""
    def __init__(self, stream, model, tracker, far=None, follow=False):
        self.stream = stream
        self.model = model
        self.tracker = tracker
        self.far = far
        self.follow = _Follow(far) if follow else None
        self.meter_history = {}
        self.crop_buffer = None
        self.rgb = None

    def next_frame(self, buffer):
        """Synchronous preview for standalone callers."""
        image, frame, captured, elapsed, region = self.recognize(buffer)
        if region is not None:
            image = _follow_preview(image, region, buffer)
        return image, frame, captured, elapsed

    def recognize(self, buffer):
        timestamp, image = self.stream.take()
        while timestamp <= self.tracker.previous.timestamp_ms:
            timestamp, image = self.stream.take()
        captured = perf_counter()
        region = None
        full = image
        if self.follow:
            region = self.follow.locate(full, self.tracker.previous, timestamp)
            x, y, side, width, height = region
            crop = full[y:y + side, width - x - side:width - x] if side else full
            if crop.shape[1] > 960:
                image = _prepare_image(crop)
            else:
                if self.crop_buffer is None or self.crop_buffer.shape != crop.shape:
                    self.crop_buffer = np.empty_like(crop)
                image = cv2.flip(crop, 1, dst=self.crop_buffer)
        elif self.far is not None:
            image = _prepare_image(_far_crop(image, *self.far), buffer)
        else:
            image = _prepare_image(image, buffer)
        _adjust_exposure(image, self.tracker.previous, region, timestamp, self.meter_history)
        if self.rgb is None or self.rgb.shape != image.shape or self.rgb.dtype != image.dtype:
            self.rgb = np.empty_like(image)
        before = perf_counter()
        if self.follow:
            frame = detect(self.model, self.tracker, image, timestamp, self.rgb, region)
        else:
            frame = detect(self.model, self.tracker, image, timestamp, self.rgb)
        elapsed = perf_counter() - before
        return (full if self.follow else image), frame, captured, elapsed, region


def _preview(stream, model, tracker, limit, trial, live_mouse, settings, audio=None, far=None,
             follow=False, *, preview=True, app=None):
    if audio is not None:
        from dataclasses import replace
    lock = settings.cursor.lock if settings else nullcontext()
    controls = app if app is not None else settings
    count = seen = both = 0
    total = 0
    start = None
    recognizer = _Recognizer(stream, model, tracker, far, follow)
    # Capture already runs in LatestFrame. Without a window there is no drawing
    # to overlap, so dispatch directly on the inference thread.
    worker = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="hand-recognition")
              if preview else None)
    spare = None
    try:
        if worker:
            pending = worker.submit(recognizer.recognize, None)
        elif app is None:
            print("LIVE MOUSE / F12: stop" if live_mouse is not None else
                  "Recorder only / Ctrl+C: stop", flush=True)
        while True:
            if worker:
                image, frame, captured, elapsed, region = pending.result()
            else:
                image, frame, captured, elapsed, region = recognizer.recognize(spare)
                if not follow:
                    spare = image
            if audio is not None:
                frame = replace(frame, audio=audio())
            if start is None:
                start = captured
            total += elapsed
            count += 1
            seen += bool(frame.left or frame.right)
            both += bool(frame.left and frame.right)
            if ((live_mouse is not None and not live_mouse.state.running)
                    or (app is not None and not app.io.state.running)):
                break
            if worker and (not limit or count < limit):
                # Never write into the displayed image. Follow mode keeps its
                # overview buffer exclusively on the UI thread.
                pending = worker.submit(recognizer.recognize, None if follow else spare)
            with lock:
                ready = False
                if app is not None:
                    aspect = region[3] / region[4] if region else image.shape[1] / image.shape[0]
                    app.process(frame, aspect)
                    footer = ()
                elif settings and settings.editing:
                    footer = ("PAUSED / Mouse settings", "Tab: Switch   +/-: Adjust   R: Reset   Enter: Save   Esc: Cancel")
                elif live_mouse is not None:
                    ready = live_mouse.update(frame, camera_connected=True)
                    status = settings.handle(frame, live_mouse) if ready else "WAIT"
                    if preview:
                        footer = (f"LIVE MOUSE / {status} / F12: stop",
                                  f"Cursor {settings.speed:g}x / Scroll {settings.scroll_speed:g}x")
                elif trial:
                    if preview:
                        footer = trial.update(frame)
                    else:
                        trial.dispatch(frame)
                    ready = trial.ready
                else:
                    footer = ()
                if settings and not ready and not settings.editing:
                    settings.pause()
            if not preview:
                if limit and count >= limit:
                    break
                continue
            if region is not None:
                image = _follow_preview(image, region, spare)
            spare = image
            if audio is not None:
                level = frame.audio
                footer = (*footer, "MIC ON | no signal" if level is None else
                          f"MIC ON | RMS {level.rms:.4f}")
            if follow:
                label = (f"FOLLOW {min(region[3:])/region[2]:.1f}x | Yellow square"
                         if region[2] else "FOLLOW | Full frame")
                footer = (*footer, label)
            elif far is not None:
                if image.shape[0] != 540:
                    image = cv2.resize(image, (540, 540))
                footer = (*footer, f"FAR {far[0]:g}x | Keep entire hand inside the square")
            if app is not None:
                canvas = app.render(image, frame, footer)
            elif settings:
                from .mouse_display import add_footer
                canvas = render(image, settings.preview(frame))
                settings.draw(canvas, FONT, SMALL, JP)
                canvas = add_footer(canvas, footer, settings.status, frame.right)
            else:
                canvas = render(image, frame, footer)
            cv2.imshow(TITLE, canvas)
            if count == 1 and controls:
                cv2.setMouseCallback(TITLE, controls.mouse)
            key = _preview_key()
            if controls and controls.key(key):
                key = -1
            if trial and not (settings and settings.editing) and key in (ord("t"), ord("T")):
                trial.probe()
                print("Recent recorded actions:", trial.log.events[-3:])
            if key in (27, ord("q"), ord("Q")) or (limit and count >= limit):
                break
            if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        try:
            if app is not None:
                app.select(0)
            if settings:
                settings.pause()
            if preview:
                cv2.destroyAllWindows()
        finally:
            stream.stop()
            if worker:
                worker.shutdown(wait=True, cancel_futures=True)
        if count:
            print(f"FPS: {count / (perf_counter()-start):.1f}, "
                  f"detect: {1000*total/count:.1f} ms, dropped: {stream.dropped}")
        print(f"Frames: {count}, with hands: {seen}, both sides: {both}")


def main(mode=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--mic", action="store_true", help="Enable microphone level (off by default)")
    parser.add_argument("--far", nargs="?", type=float, const=2.0, metavar="ZOOM",
                        help="Use a fixed square for distant hands (1 to 3, default 2)")
    parser.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"),
                        help="Center of --far crop in preview coordinates (0 to 1)")
    parser.add_argument("--follow", action="store_true", help="Track both hands and search outside the --far crop")
    if mode:
        parser.add_argument("--preview", action=argparse.BooleanOptionalAction,
                            help="Show camera and controls (on for tests, off for live input)")
        if mode == "integrated":
            from .keyboard_camera import add_dial_options
            add_dial_options(parser)
            parser.add_argument("--tray", action="store_true",
                                help="Show the compact Windows tray guide instead of the camera")
            parser.add_argument("--romaji", action="store_true", help="Use Japanese romaji input")
            parser.add_argument("--live", action="store_true", help="Enable Windows input (F12 stops)")
            parser.add_argument("--mute", action="store_true", help="Disable key sounds (V toggles sound)")
            parser.add_argument("--start", type=int, choices=(0, 1, 2), default=1,
                                help="0 standby, 1 left, 2 left dial; mouse active with both layouts")
        else:
            options = parser.add_mutually_exclusive_group()
            options.add_argument("--handler", help="Trusted local module:function accepting (frame, io)")
        if mode == "mouse":
            parser.add_argument("--sensitivity", type=float,
                                help="Override saved cursor speed (0.1 to 10, default 1)")
            options.add_argument("--live", action="store_true",
                                 help="Move and click the Windows mouse with right-hand gestures (F12 stops)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames (0: unlimited)")
    args = parser.parse_args()
    if args.follow and args.far is None:
        parser.error("--follow requires --far")
    if args.center and args.far is None:
        parser.error("--center requires --far")
    if args.far is not None and not 1 <= args.far <= 3:
        parser.error("--far must be between 1 and 3")
    if args.center and not all(0 <= value <= 1 for value in args.center):
        parser.error("--center coordinates must be between 0 and 1")
    far = (args.far, *(args.center or (0.5, 0.5))) if args.far is not None else None
    capture = dict(device=args.device, mic=args.mic, far=far, follow=args.follow)
    if mode == "mouse" and args.sensitivity is not None:
        if not 0.1 <= args.sensitivity <= 10:
            parser.error("--sensitivity must be between 0.1 and 10")
        if args.handler not in (None, "mouse.handler:handle_mouse"):
            parser.error("--sensitivity requires the built-in mouse handler")
    try:
        if mode is None:
            run(args.camera, args.frames, **capture)
            return
        live = mode in ("mouse", "integrated") and args.live
        capture["preview"] = not live if args.preview is None else args.preview
        if mode == "integrated":
            if args.tray:
                if args.preview:
                    parser.error("--tray and --preview cannot be combined")
                capture["preview"] = False
            from .integrated import run_integrated
            run_integrated(args, capture)
            return
        settings = None
        if mode == "mouse" and args.handler in (None, "mouse.handler:handle_mouse"):
            from .mouse_settings import MouseSettings

            settings = MouseSettings(args.sensitivity)
        if live:
            from core.windows import windows_input

            with windows_input() as io:
                io.set_mode("mouse")
                run(args.camera, args.frames, live_mouse=io, settings=settings, **capture)
            return
        if settings:
            handler = settings.handle
        else:
            handler = load_handler(args.handler) if args.handler else None
        trial = CameraTrial(mode, handler)
        with trial.io:
            run(args.camera, args.frames, trial, settings=settings, **capture)
        print("Recent recorded actions:", trial.log.events)
    except KeyboardInterrupt:
        return
    except (RuntimeError, OSError, cv2.error) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
