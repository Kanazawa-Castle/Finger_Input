"""Extra geometric evidence for keyboard gestures, local to the keyboard."""
from dataclasses import replace
from math import dist, hypot, isfinite

from .hand_state import HandState


def refine_fingers(hand: HandState | None, aspect: float) -> HandState | None:
    """Resolve ambiguous joints only when independent landmark evidence is usable."""
    if hand is None or not hand.landmarks or not hand.finger_angles or not 0 < aspect < 10:
        return hand

    def point(i):
        x, y, z = hand.landmarks[i]
        return x * aspect, y, z * aspect

    changes = {}
    for name, tip in (("index", 8), ("middle", 12), ("ring", 16), ("pinky", 20)):
        if getattr(hand.fingers, name) is not None:
            continue
        angles = hand.finger_angles.get(name)
        if not angles or not all(map(isfinite, angles)):
            continue
        # Extension of the fingertip past the PIP joint, in finger-length units.
        wrist, pip, dip, end = (point(i) for i in (0, tip-2, tip-1, tip))
        near, far = dist(pip, dip), dist(dip, end)
        length = near + far
        if not isfinite(length) or min(near, far, dist(wrist, pip)) < 1e-5:
            continue
        extension = (dist(wrist, end) - dist(wrist, pip)) / length
        angle = min(angles)
        if extension >= 0.70 or (extension >= 0.45 and angle >= 139):
            changes[name] = True
        elif extension <= 0.15 or (extension <= 0.42 and angle <= 136):
            changes[name] = False

    # A thumb folded across the palm can still have straight IP/MCP joints.
    # Measure it along the palm's own lateral axis, not the camera's x axis.
    index, pinky, tip, wrist, middle = (point(i) for i in (5, 17, 4, 0, 9))
    dx, dy = index[0] - pinky[0], index[1] - pinky[1]
    width = hypot(dx, dy)
    length = hypot(middle[0] - wrist[0], middle[1] - wrist[1])
    thumb_angles = hand.finger_angles.get("thumb")
    if (1e-5 < length and 0.42 * length < width < 1.7 * length
            and thumb_angles and all(map(isfinite, thumb_angles))):
        outward = ((tip[0] - index[0])*dx + (tip[1] - index[1])*dy) / width**2
        center = tuple((a + b)/2 for a, b in zip(wrist, middle))
        reach = dist(tip, center) / width
        if hand.fingers.thumb is not False and outward <= 0.08 and reach <= 0.72:
            changes["thumb"] = False
        elif hand.fingers.thumb is None and outward >= 0.35 and reach >= 0.85:
            changes["thumb"] = True

    if not changes:
        return hand
    return replace(hand, fingers=replace(hand.fingers, **changes))
