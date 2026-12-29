"""Fingertip guide and live hand diagrams for the binary keyboard footer."""
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont, ImageOps

from core.keyboard import CELLS
from core.recognition import FINGERS
from .camera_preview import JP, PANEL_WIDTH, SMALL, _font


LIVE_WIDTH = 180
INK = "#17191e"
RED = "#ed1729"
GREY = "#68717f"
TINY = _font(12) or ImageFont.load_default(12)
LETTER = _font(17) or ImageFont.load_default(17)

# The template has the thumb at the left, as on a right palm facing the viewer.
# Mirror the full hand including its fingertip marks for a left palm.
TIPS = ((12, 98), (53, 31), (75, 13), (96, 20), (116, 41))
OUTLINE = (
    (59, 155), (34, 134), (5, 103), (4, 96), (9, 90), (16, 90), (44, 110),
    (44, 31), (46, 25), (52, 22), (59, 24), (62, 31), (62, 80),
    (66, 80), (66, 13), (69, 7), (75, 4), (81, 7), (84, 13), (84, 78),
    (87, 78), (87, 20), (90, 14), (96, 11), (102, 14), (105, 20), (105, 87),
    (108, 87), (108, 41), (110, 35), (116, 32), (122, 35), (124, 41),
    (124, 111), (120, 130), (105, 155),
)


@lru_cache(maxsize=160)
def hand_icon(fingers, *, right=False, small=False):
    """True is extended, False is bent, None is unknown. No hand is distinct."""
    icon = Image.new("RGBA", (128, 160))
    pen = ImageDraw.Draw(icon)
    pen.line(OUTLINE, fill=INK if fingers else "#c8cdd4", width=7, joint="curve")
    if fingers:
        for (x, y), extended in zip(TIPS, fingers, strict=True):
            if extended is True:
                continue
            r = 10 if small else 9
            box = (x-r, y-r, x+r, y+r)
            if extended is False:
                pen.ellipse(box, fill=RED)
            else:
                pen.ellipse(box, fill="white", outline=GREY, width=4)
    if not right:
        icon = ImageOps.mirror(icon)
    return icon.resize((22, 27) if small else (64, 80), Image.Resampling.LANCZOS)


def reference(hands, assignments, selected, height):
    """Use the pose codes for the diagrams and the user's bindings for labels."""
    panel = Image.new("RGB", (PANEL_WIDTH, height), "white")
    draw = ImageDraw.Draw(panel)
    for i, (code, label) in enumerate(zip(CELLS[hands], assignments, strict=True)):
        value = int(code[1], 2)
        fingers = tuple(not (value & (1 << bit)) for bit in range(5))
        icon = hand_icon(fingers, small=True)
        row, col = divmod(i, 7) if i < 26 else (4, i - 26)
        x, y = col * 52, row * 31 + 2
        if value == selected:
            draw.rounded_rectangle((x+1, y, x+50, y+29), 6, fill="#ffdc89")
        panel.paste(icon, (x+3, y+1), icon)
        draw.text((x+38, y+14), label, font=LETTER if len(label) == 1 else TINY,
                  fill=INK, anchor="mm")
    draw.text((310, 109), "左手で入力" if JP else "Left hand", font=TINY, fill=GREY, anchor="mm")
    legend = "親 1   人 2   中 4   薬 8   小 16" if JP else "T 1   I 2   M 4   R 8   P 16"
    draw.text((260, 140), legend, font=TINY, fill=GREY, anchor="mm")
    return panel


@lru_cache(maxsize=64)
def live_hands(left_state, right_state, height):
    """Cache only per-finger states so landmark motion does not invalidate the panel."""
    panel = Image.new("RGB", (LIVE_WIDTH, height), "#f0f3f6")
    draw = ImageDraw.Draw(panel)
    draw.text((90, 14), "現在の手形" if JP else "Live hands", font=SMALL, fill=INK, anchor="mm")
    for right, state in enumerate((left_state, right_state)):
        x = 45 + right * 90
        fingers = tuple(getattr(state, name) for name in FINGERS) if state else None
        icon = hand_icon(fingers, right=bool(right))
        panel.paste(icon, (x-32, 29), icon)
        label = ("左手", "右手")[right] if JP else ("Left", "Right")[right]
        if state is None:
            label += " 未検出" if JP else " absent"
        draw.text((x, 119), label, font=TINY, fill=INK if state else GREY, anchor="mm")
    draw.ellipse((16, 138, 24, 146), fill=RED)
    draw.text((30, 142), "曲げた指" if JP else "Bent", font=TINY, fill=INK, anchor="lm")
    draw.ellipse((105, 138, 113, 146), fill="white", outline=GREY, width=2)
    draw.text((119, 142), "不明" if JP else "Unknown", font=TINY, fill=INK, anchor="lm")
    return panel
