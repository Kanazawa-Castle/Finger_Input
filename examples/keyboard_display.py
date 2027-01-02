"""Keyboard-only feedback below the shared camera and hand diagnostics."""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.keyboard import CELLS, binary_value, is_fist
from core.keyboard_dial import DIAL
from .camera_preview import FONT, JP, PANEL_WIDTH, SMALL, _font
from .keyboard_hands import LEFT_WIDTH, live_left_hand, reference
from .keyboard_romaji import reading


GREEN = "#72e3c2"
AMBER = "#ffcb70"
MUTED = "#afbed0"
BACKGROUND = "#151a20"
CARD = "#222e3a"
LIVE = "#ff8181"
TARGET_HINT = "入力先のアプリを選択してください" if JP else "Focus the target application"
LARGE = _font(44) or ImageFont.load_default(44)
HISTORY = _font(25) or ImageFont.load_default(25)
HEIGHT = 158
MODE_NAMES = {
    1: "片手" if JP else "One",
    DIAL: "左手ダイヤル" if JP else "Left dial",
}
SHORT = {"space": "SP", "backspace": "BS", "enter": "Ent", "delete": "Del",
         "left": "<", "right": ">", "up": "Up", "down": "Dn", "tab": "Tab", "esc": "Esc"}


@lru_cache(maxsize=96)
def layout(shape, assignments):
    labels = tuple(SHORT.get(key, (key or "-").upper()) for key in assignments)
    return reference(1, labels, shape, HEIGHT)


def hand_guide(frame, decoder):
    """The two rightmost panels, without the camera or typing history."""
    assignments = tuple(decoder.key_for(code) for code in CELLS[1])
    grid = layout(binary_value(frame), assignments)
    current = live_left_hand(frame.left.fingers if frame.left else None, HEIGHT)
    guide = Image.new("RGB", (PANEL_WIDTH + LEFT_WIDTH, HEIGHT))
    guide.paste(grid)
    guide.paste(current, (PANEL_WIDTH, 0))
    return guide


def status_text(frame, decoder, shape):
    side = ("左手" if JP else "left hand") if decoder.left_only else ("右手" if JP else "right hand")
    if decoder.enter.locked:
        return f"Enter 確定   {side}を開く" if JP else f"Enter sent   Open {side}"
    if is_fist(frame.left if decoder.left_only else frame.right):
        return f"{side}を握って素早く下げて止める" if JP else f"Drop {side} fist quickly and stop"
    if frame.left is None:
        return "左手を映してください" if JP else "Show left hand"
    if decoder.last_frame_id != frame.frame_id:
        return "追跡の再開を待っています" if JP else "Waiting for tracking"
    if decoder.candidate_key:
        return f"{decoder.debounce_ms} ms 保持で確定" if JP else f"Hold for {decoder.debounce_ms} ms"
    if shape is None:
        return "指の形を確認中" if JP else "Checking fingers"
    if shape == 0:
        return "曲げた指の合計で入力" if JP else "Bend fingers to choose a number"
    code = ("binary", f"{shape:05b}")
    if decoder.confirmed_code == code:
        return "確定済み   連打は一度開く" if JP else "Confirmed   Open to repeat"
    return "未割り当て" if JP else "Unassigned"


class KeyboardDisplay:
    def __init__(self, *, live, romaji=False):
        self.live = live
        self.romaji = romaji
        self.waiting_for_target = False
        self.history = []
        self.probe = False
        self.sound = True
        self.sound_key = "M"
        self.letters = ""

    def confirm(self, key, *, probe=False):
        self.history = (self.history + [key])[-16:]
        self.probe = probe
        if self.romaji and not probe:
            if len(key) == 1 and key.isalpha():
                self.letters = (self.letters + key)[-64:]
            elif key == "backspace":
                self.letters = self.letters[:-1]
            elif key not in ("space", "left", "right", "up", "down"):
                self.letters = ""

    def recent(self):
        if self.romaji and JP and self.letters:
            return list(reading(self.letters))
        return [f"[{SHORT[key]}]" if key in SHORT else key for key in self.history]

    def render(self, canvas, frame, decoder):
        width = canvas.shape[1] - PANEL_WIDTH
        available = width - LEFT_WIDTH
        compact = available < 640
        panel = Image.new("RGB", (max(available, 460 if compact else 640), HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(panel)
        card = 82 if compact else 120
        info_x = 42 + 2 * card
        candidate_x = 24 + card
        last = self.history[-1] if self.history else "-"
        candidate = decoder.candidate_key or "-"
        label = "直前の確定" if JP else "Confirmed"
        if self.probe:
            label = "テスト" if JP else "Test"
        for x, title, value, color in (
            (14, label, last, GREEN),
            (candidate_x, "候補" if JP else "Candidate", candidate, AMBER),
        ):
            draw.rounded_rectangle((x, 10, x+card, 105), radius=10, fill=CARD)
            draw.text((x+card//2, 28), title, font=SMALL, fill=color, anchor="mm")
            text = SHORT.get(value, value)
            font = HISTORY if compact and len(text) > 1 else LARGE
            draw.text((x+card//2, 65), text, font=font, fill=color, anchor="mm")

        started = decoder.candidate_since_ms
        duration = decoder.debounce_ms
        if started is not None:
            progress = min(1, (frame.timestamp_ms - started) / max(1, duration))
            start = candidate_x + 10
            draw.line((start, 98, start + round((card-20) * progress), 98), fill=AMBER, width=4)

        mode = ("実入力" if JP else "LIVE") if self.live else ("記録のみ" if JP else "RECORDER")
        title = MODE_NAMES[decoder.hands]
        heading = f"{title}  /  {mode}"
        draw.text((info_x, 23), heading, font=SMALL, anchor="lm",
                  fill=LIVE if self.live else GREEN)
        shortcuts = "1/2  S 設定" if JP else "1/2  S Edit"
        if not compact:
            shortcuts = "1 片手  2 ダイヤル  S 設定" if JP else "1 Left   2 Dial   S Edit"
        if self.romaji:
            shortcuts = ("ローマ字" if JP else "Romaji") + ("  " + shortcuts if not compact else "")
        draw.text((panel.width-10, 23), shortcuts, font=SMALL, anchor="rm", fill=MUTED)
        recent = self.recent()
        while draw.textlength("".join(recent), font=HISTORY) > panel.width - info_x - 14:
            recent.pop(0)
        draw.text((info_x, 57), "".join(recent) or "-", font=HISTORY, anchor="lm", fill="white")
        shape = binary_value(frame)
        if shape is None:
            bits = "—"
        else:
            terms = [str(1 << i) for i in range(5) if shape & (1 << i)]
            plus = "+" if compact else " + "
            bits = f"{shape:05b}     {plus.join(terms) or '0'} = {shape}"
        draw.text((info_x, 91), bits, font=SMALL if compact else FONT, anchor="lm", fill=MUTED)
        status = TARGET_HINT if self.waiting_for_target else status_text(frame, decoder, shape)
        draw.text((14, 131), status, font=SMALL, anchor="lm", fill="white" if decoder.armed else AMBER)
        hint = "F12  STOP" if self.live else ("T  テスト" if JP else "T  Test")
        sound = self.sound_key + (" 音 " if JP else " Audio ") + ("ON" if self.sound else "OFF")
        speed = f"+/- {decoder.debounce_ms}ms"
        drop = "右振り下ろし → Enter" if JP else "Drop right fist = Enter"
        if decoder.left_only:
            drop = "左振り下ろし → Enter" if JP else "Drop left fist = Enter"
        room = panel.width - 42 - draw.textlength(status, font=SMALL)
        for part in (sound, speed, drop):
            extended = f"{part}   {hint}"
            if draw.textlength(extended, font=SMALL) <= room:
                hint = extended
        draw.text((panel.width-15, 131), hint, font=SMALL, anchor="rm", fill=MUTED)

        footer = Image.new("RGB", (panel.width + PANEL_WIDTH + LEFT_WIDTH, HEIGHT))
        footer.paste(panel)
        footer.paste(hand_guide(frame, decoder), (panel.width, 0))
        strip = cv2.cvtColor(np.asarray(footer), cv2.COLOR_RGB2BGR)
        if footer.width != canvas.shape[1]:
            strip = cv2.resize(strip, (canvas.shape[1], HEIGHT), interpolation=cv2.INTER_AREA)
        if self.live:
            # The shared preview otherwise labels the live session "Preview only".
            canvas[40:62, width:] = (32, 26, 21)
            cv2.putText(canvas, "LIVE   /   F12 stop   /   Q or Esc to exit", (width+18, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (129, 129, 255), 1, cv2.LINE_AA)
        return cv2.vconcat([canvas, strip])
