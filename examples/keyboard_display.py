"""Keyboard-only feedback below the shared camera and hand diagnostics."""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.keyboard import CELLS, TWO_HAND_SHAPES, binary_value, grid_bits, is_fist
from core.keyboard_dial import DIAL
from .camera_preview import FONT, JP, PANEL_WIDTH, SMALL, _font
from .camera_trial import describe
from .keyboard_hands import LIVE_WIDTH, live_hands, reference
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
    2: "両手 6×6" if JP else "Grid 6×6",
    DIAL: "左手ダイヤル" if JP else "Left dial",
}
SHORT = {"space": "SP", "backspace": "BS", "enter": "Ent", "delete": "Del",
         "left": "<", "right": ">", "up": "Up", "down": "Dn", "tab": "Tab", "esc": "Esc"}


def finger_names():
    fingers = "親人中薬小" if JP else "TIMRP"
    return ["".join(name for name, bit in zip(fingers, bits) if bit == "1")
            for bits in TWO_HAND_SHAPES]


@lru_cache(maxsize=96)
def layout(hands, row, shape, assignments):
    """Render the active decoder's assignments, including unused cells."""
    if hands == 1:
        labels = tuple(SHORT.get(key, (key or "-").upper()) for key in assignments)
        return reference(hands, labels, shape, HEIGHT)
    panel = Image.new("RGB", (PANEL_WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(panel)
    codes = dict(zip(CELLS[hands], assignments))
    rows = columns = TWO_HAND_SHAPES
    title = "左↓ 右→" if JP else "L / R"
    top, step = 32, 21
    draw.text((12, 13), title, font=SMALL, anchor="lm", fill=MUTED)
    names_by_column = finger_names()
    for j, bits in enumerate(columns):
        x = 100 + j * 48
        names = names_by_column[j]
        draw.text((x, 13), names, font=SMALL, anchor="mm", fill=AMBER if shape == bits else MUTED)
        draw.text((24, top + j * step), names, font=SMALL, anchor="lm",
                  fill=AMBER if row == bits else MUTED)
    for i, name in enumerate(rows):
        y = top + i * step
        for j, bits in enumerate(columns):
            x = 100 + j * 48
            key = codes.get((name, bits)) or "-"
            selected = row == name and shape == bits and key != "-"
            bg = "#304153" if row == name or shape == bits else "#222c37"
            half = step // 2 - 1
            draw.rounded_rectangle((x-22, y-half, x+22, y+half), radius=4,
                                   fill=AMBER if selected else bg)
            draw.text((x, y-1), SHORT.get(key, key), font=SMALL, anchor="mm",
                      fill=BACKGROUND if selected else "white")
    return panel


def status_text(frame, decoder, row, shape):
    if decoder.enter.locked:
        return "Enter 確定   右手を開く" if JP else "Enter sent   Open right hand"
    if is_fist(frame.right):
        return "右グーを素早く下げて止める" if JP else "Drop right fist quickly and stop"
    if decoder.hands == 2 and (frame.left is None or frame.right is None):
        return "両手を映してください" if JP else "Show both hands"
    if frame.left is None:
        return "左手を映してください" if JP else "Show left hand"
    if decoder.last_frame_id != frame.frame_id:
        return "追跡の再開を待っています" if JP else "Waiting for tracking"
    if decoder.candidate_key:
        return f"{decoder.debounce_ms} ms 保持で確定" if JP else f"Hold for {decoder.debounce_ms} ms"
    if decoder.hands == 1:
        if shape is None:
            return "指の形を確認中" if JP else "Checking fingers"
        if shape == 0:
            return "曲げた指の合計で入力" if JP else "Bend fingers to choose a number"
        code = ("binary", f"{shape:05b}")
    else:
        if row not in TWO_HAND_SHAPES or shape not in TWO_HAND_SHAPES:
            return "左手で行、右手で列を選択" if JP else "Left selects row, right selects column"
        code = row, shape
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
        available = width - LIVE_WIDTH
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
        shortcuts = "1/2/3  S 設定" if JP else "1/2/3  S Edit"
        if not compact:
            shortcuts = "1 片手  2 両手  3 ダイヤル  S 設定" if JP else "1 Left   2 Grid   3 Dial   S Edit"
        if self.romaji:
            shortcuts = ("ローマ字" if JP else "Romaji") + ("  " + shortcuts if not compact else "")
        draw.text((panel.width-10, 23), shortcuts, font=SMALL, anchor="rm", fill=MUTED)
        recent = self.recent()
        while draw.textlength("".join(recent), font=HISTORY) > panel.width - info_x - 14:
            recent.pop(0)
        draw.text((info_x, 57), "".join(recent) or "-", font=HISTORY, anchor="lm", fill="white")
        if decoder.hands == 1:
            row, shape = None, binary_value(frame)
            if shape is None:
                bits = "—"
            else:
                terms = [str(1 << i) for i in range(5) if shape & (1 << i)]
                plus = "+" if compact else " + "
                bits = f"{shape:05b}     {plus.join(terms) or '0'} = {shape}"
        else:
            bits = f"L  {describe('keyboard', frame.left)}       R  {describe('keyboard', frame.right)}"
            row, shape = grid_bits(frame.left), grid_bits(frame.right)
        draw.text((info_x, 91), bits, font=SMALL if compact else FONT, anchor="lm", fill=MUTED)
        status = TARGET_HINT if self.waiting_for_target else status_text(frame, decoder, row, shape)
        draw.text((14, 131), status, font=SMALL, anchor="lm", fill="white" if decoder.armed else AMBER)
        hint = "F12  STOP" if self.live else ("T  テスト" if JP else "T  Test")
        sound = ("M 音 " if JP else "M Audio ") + ("ON" if self.sound else "OFF")
        speed = f"+/- {decoder.debounce_ms}ms"
        drop = "右振り下ろし → Enter" if JP else "Drop right fist = Enter"
        room = panel.width - 42 - draw.textlength(status, font=SMALL)
        for part in (sound, speed, drop):
            extended = f"{part}   {hint}"
            if draw.textlength(extended, font=SMALL) <= room:
                hint = extended
        draw.text((panel.width-15, 131), hint, font=SMALL, anchor="rm", fill=MUTED)

        if decoder.hands == 2:
            row = row if row in TWO_HAND_SHAPES else None
            shape = shape if shape in TWO_HAND_SHAPES else None
        assignments = tuple(decoder.key_for(code) for code in CELLS[decoder.hands])
        grid = layout(decoder.hands, row, shape, assignments)
        footer = Image.new("RGB", (panel.width + PANEL_WIDTH + LIVE_WIDTH, HEIGHT))
        footer.paste(panel)
        footer.paste(grid, (panel.width, 0))
        current = live_hands(frame.left.fingers if frame.left else None,
                             frame.right.fingers if frame.right else None, HEIGHT)
        footer.paste(current, (panel.width + PANEL_WIDTH, 0))
        strip = cv2.cvtColor(np.asarray(footer), cv2.COLOR_RGB2BGR)
        if footer.width != canvas.shape[1]:
            strip = cv2.resize(strip, (canvas.shape[1], HEIGHT), interpolation=cv2.INTER_AREA)
        if self.live:
            # The shared preview otherwise labels the live session "Preview only".
            canvas[40:62, width:] = (32, 26, 21)
            cv2.putText(canvas, "LIVE   /   F12 stop   /   Q or Esc to exit", (width+18, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (129, 129, 255), 1, cv2.LINE_AA)
        return cv2.vconcat([canvas, strip])
