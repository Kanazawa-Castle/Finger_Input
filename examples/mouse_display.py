"""Mouse gesture reference for the preview, shared by Recorder and live mode."""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .camera_preview import JP, PANEL_WIDTH, SMALL
from .keyboard_hands import INK, LIVE_WIDTH, RED, TIPS, hand_icon


HEIGHT = 158
WIDTH = PANEL_WIDTH + LIVE_WIDTH
CONTACT = "#1266cd"
ROWS = (
    ("MOVE", "移動", "ピースのまま手を動かす", "Move", "Move your hand in a V pose", ()),
    ("LEFT CLICK", "左クリック", "親指と人差し指を合わせて離す", "Left click",
     "Pinch thumb and index, then release", (0, 1)),
    ("RIGHT CLICK", "右クリック", "親指と中指を合わせる", "Right click",
     "Pinch thumb and middle finger", (0, 2)),
    ("DRAG", "ドラッグ", "親指と人差し指を合わせたまま移動し、離す", "Drag",
     "Hold thumb and index together, move, release", (0, 1)),
    ("SCROLL", "スクロール", "親指に人差し指と中指を当てる　手↑で下へ／手↓で上へ", "Scroll",
     "Pinch both to thumb. Hand up: down / down: up", (0, 1, 2)),
)


def selected_action(status, hand):
    if status == "HOLD" and hand:
        return "RIGHT CLICK" if hand.finger_contacts.thumb_middle else "LEFT CLICK"
    return "DRAG" if status == "DROP" else status


@lru_cache(maxsize=16)
def reference(selected):
    panel = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((12, 14), "右手の操作" if JP else "Right hand", font=SMALL, fill=INK, anchor="lm")
    for x, color, label in ((153, RED, "曲げる指" if JP else "Bend"),
                            (260, CONTACT, "合わせる指" if JP else "Touch together")):
        draw.ellipse((x, 10, x+8, 18), fill=color)
        draw.text((x+15, 14), label, font=SMALL, fill=INK, anchor="lm")
    for i, (action, name, hint, english, instruction, tips) in enumerate(ROWS):
        y = 40 + 26*i
        if selected == action:
            draw.rounded_rectangle((4, y-12, WIDTH-5, y+12), 6, fill="#ffdc89")
        icon = hand_icon((True,) * 5, right=True).resize((18, 22), Image.Resampling.LANCZOS)
        panel.paste(icon, (13, y-11), icon)
        for tip, (tx, ty) in enumerate(TIPS):
            if tip not in tips and (tip < 3 or action == "SCROLL"):
                continue
            x, cy = 13 + round(tx*icon.width/128), y-11 + round(ty*icon.height/160)
            draw.ellipse((x-2, cy-2, x+2, cy+2), fill=CONTACT if tip in tips else RED)
        draw.text((44, y), name if JP else english, font=SMALL, fill=INK, anchor="lm")
        draw.text((143, y), hint if JP else instruction, font=SMALL, fill=INK, anchor="lm")
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)


def add_footer(canvas, lines, status, hand):
    width = canvas.shape[1]
    strip = np.full((HEIGHT, max(width, WIDTH+360), 3), (32, 26, 21), dtype=np.uint8)
    strip[:, -WIDTH:] = reference(selected_action(status, hand))
    available = strip.shape[1] - WIDTH - 28
    for i, line in enumerate(lines):
        length = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]
        scale = min(0.47, available / max(length, 1))
        cv2.putText(strip, line, (14, 28 + 32*i), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (235, 235, 235), 1, cv2.LINE_AA)
    if strip.shape[1] != width:
        strip = cv2.resize(strip, (width, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.vconcat([canvas, strip])
