"""Per-layout key editor for the built-in keyboard camera preview."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from core.keyboard import ASSIGNABLE, BINARY_CODES, CELLS, DEFAULTS, TWO_HAND_CODES, KeyboardDecoder
from core.keyboard_dial import DIAL
from .keyboard_dial import GROUPS, LABELS
from .keyboard_display import FONT, JP, MODE_NAMES, SHORT, SMALL, finger_names

PREFERENCE = Path(__file__).resolve().parents[1] / ".keyboard-layout.json"
WIDTH, HEIGHT = 840, 660


def read_layouts(path):
    """Keep bindings attached to the original pose codes across mode changes."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") not in (1, 2, 3, 4):
        raise ValueError("Unknown keyboard settings format")
    version = data["version"]
    if version == 1:
        data = {"2": data.get("2"), DIAL: data.get(DIAL, list(DEFAULTS[DIAL].values()))}
    elif version == 2:
        # The 6x6 cells lived under 5. Never reinterpret two-hand binary slots.
        data["2"] = data.get("5")
        if data.get("1") == list(BINARY_CODES.values()):
            del data["1"]
    layouts = {}
    for hands, cells in CELLS.items():
        if hands == 1 and version < 3 and "1" not in data:
            layouts[hands] = DEFAULTS[hands].copy()
            continue
        keys = data.get(str(hands))
        if not isinstance(keys, list) or len(keys) != len(cells):
            raise ValueError("Wrong keyboard layout size")
        if any(key is not None and key not in ASSIGNABLE for key in keys):
            raise ValueError("Unsupported key")
        layouts[hands] = {code: key for code, key in zip(cells, keys) if key is not None}
    if version < 4 and layouts[2] == TWO_HAND_CODES:
        layouts[2] = DEFAULTS[2].copy()
    return layouts


def write_layouts(path, layouts):
    data = {"version": 4}
    for hands, cells in CELLS.items():
        data[str(hands)] = [layouts[hands].get(code) for code in cells]
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class KeyboardSettings:
    def __init__(self, decoder: KeyboardDecoder, path=PREFERENCE):
        self.decoder = decoder
        self.path = path
        self.editing = False
        self.error = ""
        self.targets = []
        try:
            layouts = read_layouts(path)
        except FileNotFoundError:
            return
        except (ValueError, OSError) as exc:
            self.error = "読み込み失敗。保存すると設定を上書きします" if JP else "Load failed. Save overwrites settings."
            print(f"Keyboard settings ignored: {exc}")
        else:
            for hands, keys in layouts.items():
                decoder.set_layout(hands, keys)

    def open(self):
        self.decoder.reset()
        self.hands = self.decoder.hands
        self.draft = self.decoder.bindings(self.hands)
        # Mirror both the group rows and finger columns, not the saved IDs.
        cells = CELLS[self.hands]
        self.display_cells = cells[::-1] if self.hands == DIAL else cells
        self.selected = self.display_cells[0]
        self.targets = []
        self.editing = True

    def save(self):
        layouts = {n: self.decoder.bindings(n) for n in CELLS}
        layouts[self.hands] = self.draft
        try:
            write_layouts(self.path, layouts)
        except OSError:
            self.error = "保存できません。保存先を確認してください" if JP else "Cannot save. Check file permissions."
            return
        self.decoder.set_layout(self.hands, self.draft)
        self.error = ""
        self.editing = False

    def assign(self, key):
        if key is None:
            self.draft.pop(self.selected, None)
        elif key in ASSIGNABLE:
            self.draft[self.selected] = key

    def key(self, key):
        if not self.editing:
            if key in (ord("s"), ord("S")):
                self.open()
                return True
            return False
        if key == 27:
            self.editing = False
        elif key == 9:
            cells = self.display_cells
            self.selected = cells[(cells.index(self.selected) + 1) % len(cells)]
        elif key in (8, 10, 13, 32, 45):
            self.assign({8: "backspace", 10: "enter", 13: "enter", 32: "space", 45: None}[key])
        elif 0 <= key < 128:
            self.assign(chr(key).lower())
        return True  # Never pass editing keystrokes to preview shortcuts.

    def mouse(self, event, x, y, flags, param):
        if not self.editing or not self.targets or event != cv2.EVENT_LBUTTONDOWN:
            return
        x, y = (x - self.offset) * WIDTH / self.width, y * HEIGHT / self.height
        for (x1, y1, x2, y2), action, value in self.targets:
            if x1 <= x <= x2 and y1 <= y <= y2:
                if action == "select":
                    self.selected = value
                elif action == "key":
                    self.assign(value)
                elif action == "default":
                    self.draft = DEFAULTS[self.hands].copy()
                elif action == "save":
                    self.save()
                else:
                    self.editing = False
                return

    def render(self, width, height):
        self.width, self.height = min(width, round(WIDTH * height / HEIGHT)), height
        self.offset = (width - self.width) // 2
        image = Image.new("RGB", (WIDTH, HEIGHT), "#101010")
        draw = ImageDraw.Draw(image)
        self.targets = []

        def label(x, y, text, font=SMALL, fill="white", anchor="lm"):
            draw.text((x, y), text, font=font, fill=fill, anchor=anchor)

        def button(x, y, w, h, title, action, value=None, active=False):
            box = (x, y, x+w, y+h)
            self.targets.append((box, action, value))
            draw.rounded_rectangle(box, 6, fill="white" if active else "#282828")
            label(x+w/2, y+h/2, title, fill="black" if active else "white", anchor="mm")

        title = MODE_NAMES[self.hands]
        if self.hands == DIAL:
            names = LABELS[self.decoder.dial_fingers][::-1]
            rows = [f"{i:02}   {name}" for i, name in enumerate(GROUPS, 1)][::-1]
            axis = "曲げる指 →" if JP else "Bend >"
        elif self.hands == 1:
            names = []
            rows = []
            axis = ("曲げる指    親 1    人 2    中 4    薬 8    小 16" if JP
                    else "Bend    Thumb 1    Index 2    Middle 4    Ring 8    Pinky 16")
            for i, code in enumerate(CELLS[self.hands]):
                key = self.draft.get(code, "—")
                button(26 + 133*(i % 6), 109 + 44*(i // 6), 125, 38,
                       f"{i+1:02}    {SHORT.get(key, key)}", "select", code, code == self.selected)
            label(811, 91, "右振り下ろし → Enter" if JP else "Right drop = Enter", anchor="rm")
        else:
            names = rows = finger_names()
            axis = "左 ↓  右 →" if JP else "L / R"
        label(26, 29, title + ("   /   キー割り当て" if JP else "   /   Key bindings"), FONT)
        label(814, 29, "入力を一時停止中" if JP else "Input paused", fill="#cccccc", anchor="rm")
        label(26, 64, "1    変更したいマスを選択" if JP else "1    Select a cell")
        step = 672 // max(1, len(names))
        for j, name in enumerate(names):
            label(145 + j*step + step//2, 91, name, anchor="mm")
        label(26, 91, axis)
        for i, name in enumerate(rows):
            label(26, 126 + 39*i, name)
            for j in range(len(names)):
                code = self.display_cells[len(names)*i+j]
                button(148 + step*j, 109 + 39*i, step-6, 34, self.draft.get(code, "—"),
                       "select", code, code == self.selected)
        label(26, 362, "2    割り当てるキーを選択" if JP else "2    Choose a key")
        label(814, 362, self.error, fill="#dddddd", anchor="rm")
        for i, key in enumerate((*ASSIGNABLE, None)):
            title = "BS" if key == "backspace" else key or ("解除" if JP else "Clear")
            button(26+79*(i%10), 384+40*(i//10), 74, 35, title,
                   "key", key, self.draft.get(self.selected) == key)
        button(26, 602, 170, 40, "初期配列に戻す" if JP else "Restore defaults", "default")
        button(505, 602, 150, 40, "キャンセル  Esc" if JP else "Cancel  Esc", "cancel")
        button(666, 602, 146, 40, "保存" if JP else "Save", "save", active=True)
        panel = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        canvas = np.full((height, width, 3), 16, dtype=np.uint8)
        canvas[:, self.offset:self.offset+self.width] = cv2.resize(panel, (self.width, height))
        return canvas
