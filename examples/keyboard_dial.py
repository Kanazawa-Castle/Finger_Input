"""Monochrome left-hand dial within the keyboard preview's color scheme."""
from functools import lru_cache
from math import cos, exp, radians, sin

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from core.keyboard_dial import TRACKED
from core.recognition import FINGERS
from .camera_preview import BENT, FONT, JP, SMALL, _font
from .keyboard_display import AMBER, BACKGROUND, CARD, GREEN, LIVE, MUTED, SHORT, TARGET_HINT

WIDTH, HEIGHT = 1080, 698
# Spread the tiles over a near semicircle without changing physical wrist travel.
ARC_ANGLES = (76, 38, 0, -38, -76)
ARC_RADIUS = 214
GUIDE_TOP = 58
GUIDE_BOTTOM = 440
SIDE_INSET = 118
LIFT_MS = 210
GROUPS = ("濁音ほか", "子音Ⅰ", "母音", "子音Ⅱ", "編集") if JP else (
    "Other", "Cons. I", "Vowels", "Cons. II", "Edit")
LABELS = {
    5: ("親指", "人差し指", "中指", "薬指", "小指") if JP else ("Thumb", "Index", "Middle", "Ring", "Pinky"),
    3: ("人差し指", "中指", "小指", "人＋中", "中＋小") if JP else ("Index", "Middle", "Pinky", "I + M", "M + P"),
}
BUTTONS = {5: (403, 15, 475, 51), 3: (480, 15, 552, 51), "edit": (569, 15, 705, 51)}
KEY_FONT = _font(28) or ImageFont.load_default(28)
TINY = _font(12) or ImageFont.load_default(12)
STATUS = {
    "open": ("左手を開いて入力を開始", "Open left hand to start"),
    "reopen": ("左手を開いて入力を再開", "Open left hand to resume"),
    "calibrating": ("正面を設定中", "Setting center"),
    "ready": ("傾けて選び、指を曲げる", "Tilt, then bend a finger"),
    "release": ("指を伸ばして次の入力へ", "Open hand for next key"),
    "drift": ("角度が変わりました。指を伸ばす", "Angle changed. Open hand"),
    "unknown": ("指の判定を確認中", "Checking fingers"),
    "invalid": ("表の指だけを曲げてください", "Bend only the indicated fingers"),
    "empty": ("未割り当て", "Unassigned"),
    "holding": ("そのまま保持して確定", "Hold to confirm"),
    "drop": ("左グーを素早く下げて止める", "Drop left fist quickly and stop"),
}


@lru_cache(maxsize=256)
def _text_mask(text, font, anchor):
    """Rasterize recurring UI text once instead of on every camera frame."""
    x, y, right, bottom = font.getbbox(text, anchor=anchor)
    mask = Image.new("L", (right-x, bottom-y))
    ImageDraw.Draw(mask).text((-x, -y), text, font=font, fill=255, anchor=anchor)
    return mask, x, y


def _labels(canvas):
    def label(x, y, text, font=SMALL, color="white", anchor="mm"):
        mask, dx, dy = _text_mask(text, font, anchor)
        canvas.paste(color, (x+dx, y+dy, x+dx+mask.width, y+dy+mask.height), mask)
    return label


def positions(group, elapsed, *, compact=False, side=None):
    """Keep the arc stationary. Shift the key row only where the screen ends."""
    t = min(1, max(0, elapsed / LIFT_MS))
    lift = round(17 * (1 + 2.5*(t-1)**3 + 1.5*(t-1)**2))
    base = 445 if compact else 487
    boxes = [(round(368 + ARC_RADIUS*sin(radians(deg))), round(base - ARC_RADIUS*cos(radians(deg))))
             for deg in ARC_ANGLES]
    x, y = boxes[group]
    boxes[group] = x, y - lift
    # Leave room for the two outer keys, their half-width and a small gutter.
    if side == "right":
        x = min(x, 736 - SIDE_INSET - 151)
    elif side == "left":
        x = max(x, SIDE_INSET + 151)
    top = min(cy - 39 for cx, cy in boxes if abs(cx - x) <= 184)
    # Keep the logical finger IDs, placing column 1 at the right edge.
    keys = [(x + (2-i)*59, top-71) for i in range(5)]
    return boxes, keys


class DialDisplay:
    def __init__(self):
        self.scale = 1
        self.offset = (0, 0)
        self._dial = None
        self._angle = 0.0
        self._last_ms = 0
        self._guide_key = None
        self._guide = None

    def _display_angle(self, dial, now):
        """Smooth the preview's angle readout without filtering input."""
        delta = dial.angle - self._angle
        if dial is self._dial and abs(delta) < 4 and now >= self._last_ms:
            self._angle += delta * (1 - exp(-(now - self._last_ms) / 35))
        else:
            self._angle = dial.angle
        self._dial, self._last_ms = dial, now
        return self._angle

    def click(self, x, y, settings):
        x = (x - self.offset[0]) / self.scale
        y = (y - self.offset[1]) / self.scale
        for action, (x1, y1, x2, y2) in BUTTONS.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                if action == "edit":
                    settings.open()
                else:
                    settings.decoder.set_dial_fingers(action)
                return

    def _selector(self, canvas, decoder, now, *, compact=False, side=None):
        draw = ImageDraw.Draw(canvas)
        label = _labels(canvas)
        dial = decoder.dial
        elapsed = now - dial.group_since_ms if dial.group_since_ms is not None else LIFT_MS
        boxes, keys = positions(dial.group, elapsed, compact=compact, side=side)
        caption = SMALL if compact else TINY
        for i, (x, y) in enumerate(boxes):
            active = i == dial.group
            size = 39 if active else 37
            draw.rounded_rectangle((x-size, y-size, x+size, y+size), 9,
                                   fill="white" if active else "#181818", outline="#707070")
            color = "#090909" if active else "#f5f5f5"
            label(x, y-10, f"{i+1:02}", KEY_FONT, color)
            label(x, y+17, GROUPS[i], caption, color)
        for i, (x, y) in enumerate(keys):
            code = (f"{dial.group+1:02}", str(i+1))
            key = decoder.key_for(code)
            text = SHORT.get(key, key or "-")
            if JP and key in ("left", "right"):
                text = "←" if key == "left" else "→"
            hit = decoder.confirmed_code == code
            pending = decoder.candidate_code == code
            # Keep finger names inside each tile so they stay legible over any app.
            draw.rounded_rectangle((x-27, y-26, x+27, y+46), 8, fill="white" if hit else "#222222",
                                   outline="white" if pending else "#777777", width=2 if pending else 1)
            label(x, y-1, text, KEY_FONT if len(text) == 1 else FONT, "#090909" if hit else "#c0c0c0")
            label(x, y+30, LABELS[decoder.dial_fingers][i], TINY, "#222222" if hit else "#dedede")

    def guide(self, frame, decoder, *, side=None):
        """Draw the selector alone. Never resize, convert or display the camera frame."""
        dial = decoder.dial
        needs_release = dial.status == "release" and decoder.confirmed_code is None
        hint = STATUS[dial.status][0 if JP else 1] if (
            not decoder.armed or needs_release or dial.status in ("drift", "unknown", "invalid")) else None
        if frame.left is None and not decoder.armed:
            hint = "左手を映してください" if JP else "Show your left hand"
        # After the lift animation, wrist jitter alone does not change the
        # needle-free guide. Reuse its pixels until a visible property changes.
        moving = dial.group_since_ms is not None and frame.timestamp_ms - dial.group_since_ms < LIFT_MS
        row = f"{dial.group+1:02}"
        keys = tuple(decoder.key_for((row, str(i))) for i in range(1, 6))
        state = (side, row, keys, decoder.dial_fingers, decoder.candidate_code, decoder.confirmed_code, hint)
        if not moving and self._guide_key == state:
            return self._guide
        canvas = Image.new("RGBA", (736, GUIDE_BOTTOM))
        self._selector(canvas, decoder, frame.timestamp_ms, compact=True, side=side)
        if hint:
            ImageDraw.Draw(canvas).rounded_rectangle((211, 358, 525, 404), 20, fill="#242424")
            _labels(canvas)(368, 381, hint, FONT, "white")
        left = SIDE_INSET if side == "left" else 0
        right = 736 - SIDE_INSET if side == "right" else 736
        self._guide_key = None if moving else state
        self._guide = canvas.crop((left, GUIDE_TOP, right, GUIDE_BOTTOM))
        return self._guide

    def render(self, image, frame, decoder, display, width, height):
        canvas = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(canvas)
        dial = decoder.dial
        now = frame.timestamp_ms

        label = _labels(canvas)

        draw.line((0, 65, WIDTH, 65), fill=CARD)
        draw.line((736, 0, 736, HEIGHT), fill=CARD)
        draw.line((0, 630, 736, 630), fill=CARD)
        label(30, 33, "L E F T   D I A L", FONT, GREEN, "lm")
        sound = display.sound_key + ("  音 " if JP else "  Sound ") + ("ON" if display.sound else "OFF")
        label(308, 33, sound, SMALL, MUTED)
        for action, box in BUTTONS.items():
            selected = decoder.dial_fingers == action
            if action == "edit":
                name = "割り当て   S" if JP else "Bindings   S"
            else:
                name = f"{action}本指" if JP else f"{action} digits"
            draw.rounded_rectangle(box, 7, fill=AMBER if selected else CARD)
            label((box[0]+box[2])//2, 33, name, color=BACKGROUND if selected else "white")

        self._selector(canvas, decoder, now)
        shown = self._display_angle(dial, now)
        number = round(shown)
        label(368, 548, f"{number:+d}°" if number else "0°", FONT, "#fafafa")
        label(65, 600, "左に傾ける" if JP else "Tilt left", TINY, "#c0c0c0")
        label(671, 600, "右に傾ける" if JP else "Tilt right", TINY, "#c0c0c0")
        px = round(368 + shown*4.85)
        draw.rounded_rectangle((125, 597, 611, 603), 3, fill="#444444")
        draw.line((125, 600, px, 600), width=4, fill="#e1e1e1")
        draw.ellipse((px-7, 593, px+7, 607), fill="white")
        title = ("ローマ字" if JP else "Romaji") if display.romaji else ("入力履歴" if JP else "History")
        label(28, 663, title, SMALL, MUTED, "lm")
        history = display.recent()
        while draw.textlength("".join(history), font=KEY_FONT) > 580:
            history.pop(0)
        label(702, 661, "".join(history) or "—", KEY_FONT, anchor="rm")
        draw.line((709, 648, 709, 676), fill=GREEN, width=2)

        # Keep the whole mirror image in view, including the left wrist.
        label(763, 33, "LIVE   /   F12 STOP" if display.live else "RECORDER", FONT,
              LIVE if display.live else GREEN, "lm")
        label(1053, 33, f"{decoder.dial_hold_ms} ms", FONT, MUTED, "rm")
        ih, iw = image.shape[:2]
        zoom = min(292/iw, 208/ih)
        w, h = round(iw*zoom), round(ih*zoom)
        thumb = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        preview = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
        if frame.left and frame.left.landmarks:
            points = [(round(x*w), round(y*h)) for x, y, _ in frame.left.landmarks]
            for color, thickness in [((0, 0, 0), 4), ((255, 255, 255), 2)]:
                cv2.line(preview, points[0], points[9], color, thickness, cv2.LINE_AA)
            for name, i in zip((None, *FINGERS), (0, 4, 8, 12, 16, 20)):
                bent = name and getattr(frame.left.fingers, name) is False
                cv2.circle(preview, points[i], 4, (0, 0, 0), -1)
                cv2.circle(preview, points[i], 3, BENT if bent else (255, 255, 255), -1)
        canvas.paste(Image.fromarray(preview), (908-w//2, 190-h//2))
        if frame.left is None:
            status = "左手を映してください" if JP else "Show your left hand"
        elif display.waiting_for_target and decoder.armed:
            status = TARGET_HINT
        else:
            status = STATUS[dial.status][0 if JP else 1]
            if dial.status == "drop" and decoder.enter.locked:
                status = "Enter 確定   左手を開く" if JP else "Enter sent   Open left hand"
            names = TRACKED[decoder.dial_fingers]
            missing = [LABELS[decoder.dial_fingers][i] for i, name in enumerate(names)
                       if getattr(frame.left.fingers, name) is None]
            if missing and dial.status in ("open", "unknown"):
                if JP:
                    status = ("補完中  " if dial.bridging else "不明  ") + "・".join(missing)
                else:
                    status = "Checking " + ", ".join(missing)
        label(908, 325, status, FONT if JP and len(status) <= 15 else SMALL,
              "white" if decoder.armed else AMBER)
        start = decoder.candidate_since_ms if decoder.armed else decoder.start_since_ms
        duration = decoder.dial_hold_ms if decoder.armed else decoder.arm_ms
        draw.line((762, 355, 1054, 355), fill=CARD, width=3)
        if start is not None:
            length = round(292*min(1, (now-start)/max(1, duration)))
            draw.line((762, 355, 762+length, 355), fill=AMBER, width=3)

        last = display.history[-1] if display.history else "-"
        for x, title, value, color in (
            (830, "候補" if JP else "Candidate", decoder.candidate_key or "-", AMBER),
            (982, "確定" if JP else "Last key", last, GREEN),
        ):
            draw.rounded_rectangle((x-68, 373, x+68, 455), 10, fill=CARD)
            label(x, 392, title, color=color)
            label(x, 429, SHORT.get(value, value), KEY_FONT, color)
        draw.line((762, 467, 1054, 467), fill=CARD)
        for i, (shortcut, jp, en) in enumerate((
            ("1 / 2", "片手・ダイヤル", "One / Dial"),
            ("Space", "変換（初期位置 05 の右端）", "Convert (05, rightmost)"),
            ("Enter", "左グーを振り下ろす", "Drop left fist"),
            ("F", "5本指・3本指の切替", "Toggle finger mode"),
            ("+ / -", "速く・遅く", "Faster / slower"),
            ("R", "正面を再設定", "Recenter"),
            ("S", "割り当て", "Bindings"),
            ("Q / Esc", "終了", "Exit"),
        )):
            label(763, 486+i*28, shortcut, SMALL, "white", "lm")
            label(1053, 486+i*28, jp if JP else en, SMALL, MUTED, "rm")

        self.scale = min(width/WIDTH, height/HEIGHT)
        w, h = round(WIDTH*self.scale), round(HEIGHT*self.scale)
        x, y = self.offset = ((width-w)//2, (height-h)//2)
        pixels = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        if (w, h) == (width, height) == (WIDTH, HEIGHT):
            return pixels
        view = np.full((height, width, 3), ImageColor.getrgb(BACKGROUND)[::-1], dtype=np.uint8)
        view[y:y+h, x:x+w] = pixels if (w, h) == (WIDTH, HEIGHT) else cv2.resize(pixels, (w, h))
        return view
