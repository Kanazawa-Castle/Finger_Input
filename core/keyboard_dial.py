"""Camera-independent left-hand dial geometry and gesture state."""
from math import atan2, degrees, hypot, isfinite

from .hand_state import HandState
from .recognition import FINGERS

DIAL = "dial"
ROWS = ("dzbpf", "kstnh", "aiueo", "myrwg", ("space", "backspace", "enter", "left", "right"))
CODES = {(f"{row:02}", str(col)): key for row, keys in enumerate(ROWS, 1)
         for col, key in enumerate(keys, 1)}
TRACKED = {5: FINGERS, 3: ("index", "middle", "pinky")}
# Each tuple is the set of fingers that must be bent. Other tracked fingers must be open.
BENDS = {
    5: (("thumb",), ("index",), ("middle",), ("ring",), ("pinky",)),
    3: (("index",), ("middle",), ("pinky",), ("index", "middle"), ("middle", "pinky")),
}
# Indexed by group ID (01..05). On the left palm, the thumb side is on the right.
CENTERS = (40, 20, 0, -20, -40)
HOLD_MS = 80
RELEASE_MS = 25
GAP_MS = 100
CENTER_MS = 90
CENTER_TOLERANCE = 8
# Allow two camera intervals even at 15 fps. This does not delay a stable key.
SETTLE_MS = 140
HYSTERESIS = 2
DRIFT_LIMIT = 12
EDGE_HOLD_MIN = 25
TRACKING_GRACE_MS = 250


def palm_angle(hand: HandState, aspect: float) -> float | None:
    """Clockwise degrees from vertical in the mirrored, aspect-corrected image."""
    if hand.landmarks is None or not isfinite(aspect) or aspect <= 0:
        return None
    wrist, base = hand.landmarks[0], hand.landmarks[9]
    dx = (base[0] - wrist[0]) * aspect
    up = wrist[1] - base[1]
    if not isfinite(dx) or not isfinite(up) or hypot(dx, up) < 1e-5:
        return None
    return degrees(atan2(dx, up))


def relative(angle, zero):
    return (angle - zero + 180) % 360 - 180


class LeftDial:
    def __init__(self):
        self.zero = None
        self.reopening = False
        self.start_angle = None
        self.start_ms = None
        self.angle = 0.0
        self.group = 2
        self.group_since_ms = None
        self.bend_angle = None
        self.bend_ms = None
        self.last_known_ms = None
        self.last_bent = ()
        self.bridging = False
        self.gap_expired = False
        self.release_ms = None
        self.locked = False
        self.pressed = ()
        self.status = "open"

    @property
    def armed(self):
        return self.zero is not None and not self.reopening

    def resume_from(self, previous):
        """Keep orientation and repeat protection, never a pending hold."""
        self.zero = previous.zero
        self.group = previous.group
        self.angle = previous.angle
        if previous.reopening:
            self.wait_for_open()
        elif previous.locked:
            self._lock("release", previous.pressed)
        else:
            self.status = "ready"

    def wait_for_open(self):
        """After a tracking gap, re-arm without treating a tilted hand as zero."""
        self.reopening = True
        self.start_ms = None
        self.status = "reopen"

    def _lock(self, status, pressed=()):
        self.locked = True
        self.pressed = pressed
        self.release_ms = None
        self.status = status

    def confirm(self):
        self._lock("release", self.last_bent)

    def begin_drop(self):
        """Suspend selection during a left-fist stroke, retaining the dial center."""
        self._lock("drop")
        self.bend_angle = self.last_known_ms = None
        self.bridging = False

    def _calibrate(self, angle, opened, now, arm_ms):
        if not opened:
            self.start_ms = None
            self.status = "open"
            return
        if self.start_ms is None or abs(relative(angle, self.start_angle)) > CENTER_TOLERANCE:
            self.start_ms, self.start_angle = now, angle
        self.status = "calibrating"
        if now - self.start_ms >= arm_ms:
            self.zero = self.start_angle + relative(angle, self.start_angle) / 2
            self.start_ms = None
            self.status = "ready"

    def _measure(self, angle):
        raw = relative(angle, self.zero)
        # Near the atan2 seam stay on the side we approached.
        if abs(raw) >= 160 and self.group in (0, 4):
            raw = 180 if self.group == 0 else -180
        self.angle = max(-50, min(50, raw))

    def follow(self, angle, now):
        """Track the palm even while a fist stroke suppresses key selection."""
        self._measure(angle)
        self._rotate(now)

    def _rotate(self, now):
        if abs(self.angle - CENTERS[self.group]) > 10 + HYSTERESIS:
            self.group = min(range(5), key=lambda i: abs(CENTERS[i] - self.angle))
            self.group_since_ms = now

    def _read_fingers(self, fingers, count, now):
        """Bridge only compatible readings, measured from the last complete sample."""
        self.gap_expired = self.bridging and now - self.last_known_ms > GAP_MS
        names = TRACKED[count]
        known = [name for name in names if getattr(fingers, name) is not None]
        if len(known) == len(names):
            bent = tuple(name for name in names if not getattr(fingers, name))
            self.last_known_ms, self.last_bent = now, bent
            self.bridging = False
        else:
            bent = None
            self.bridging = (self.last_known_ms is not None and now - self.last_known_ms <= GAP_MS
                             and all(getattr(fingers, name) == (name not in self.last_bent)
                                     for name in known))
        if self.gap_expired or (bent is None and not self.bridging):
            if bent is None:
                self.last_known_ms = None
            self.bend_angle = None
        return bent

    def update(self, angle, fingers, count, now, arm_ms):
        """Only freeze the group during a pending, stable key selection."""
        if self.zero is None:
            # One hidden joint need not block centering. Never calibrate on a
            # known bend or turn an incomplete reading into a key selection.
            values = [getattr(fingers, name) for name in TRACKED[count]]
            opened = False not in values and values.count(None) <= 1
            self._calibrate(angle, opened, now, arm_ms)
            return None

        bent = self._read_fingers(fingers, count, now)
        self._measure(angle)
        if self.reopening:
            self._rotate(now)
            if bent != ():
                self.start_ms = None
                return None
            if self.start_ms is None:
                self.start_ms = now
            if now - self.start_ms < arm_ms:
                return None
            self.reopening = False
            self.start_ms = None
            self.locked = False
            self.pressed = ()

        # Once an end is selected, tolerate a slight inward turn during a bend.
        on_edge = ((self.group == 0 and self.angle >= EDGE_HOLD_MIN)
                   or (self.group == len(CENTERS) - 1 and self.angle <= -EDGE_HOLD_MIN))
        opened = bent == ()
        if bent is None:
            visible = [getattr(fingers, name) for name in TRACKED[count]]
            if False not in visible and visible.count(None) == 1:
                # Release only if every finger used for the last key is visibly open.
                opened = bool(self.pressed) and all(getattr(fingers, name) is True
                                                    for name in self.pressed)
        if opened:
            self.bend_angle = None
            self._rotate(now)
            if self.release_ms is None:
                self.release_ms = now
            if now - self.release_ms >= RELEASE_MS:
                self.locked = False
                self.pressed = ()
            self.status = "release" if self.locked else "ready"
            return None

        # One open frame suffices between distinct poses. Debounce same-pose repeats.
        if self.release_ms is not None and bent is not None:
            changed = self.pressed and bent != self.pressed and bent in BENDS[count]
            if changed or now - self.release_ms >= RELEASE_MS:
                self.locked = False
                self.pressed = ()
        self.release_ms = None
        if self.locked:
            self._rotate(now)
            self.status = "release"
            return None
        if bent is None:
            if not (on_edge and self.bridging and self.last_bent):
                self._rotate(now)
            self.status = "unknown"
            return None
        if bent not in BENDS[count]:
            self.bend_angle = None
            self._rotate(now)
            self.status = "invalid"
            return None
        if self.bend_angle is None or now - self.bend_ms <= SETTLE_MS or abs(self.angle) >= CENTERS[0]:
            if self.bend_angle is None:
                self.bend_ms = now
            if not on_edge:
                self._rotate(now)
            self.bend_angle = self.angle
        if not on_edge and (abs(self.angle - self.bend_angle) > DRIFT_LIMIT
                            or abs(self.angle - CENTERS[self.group]) > 10 + DRIFT_LIMIT):
            self._lock("drift")
            self._rotate(now)
            return None
        self.status = "holding"
        column = BENDS[count].index(bent) + 1
        return f"{self.group + 1:02}", str(column)
