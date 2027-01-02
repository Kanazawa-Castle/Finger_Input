"""Binary and left-hand dial keyboards."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from math import hypot, isfinite
from string import ascii_lowercase, digits

from core.hand_state import HandFrame, HandState
from core.input_controller import InputController
from core.keyboard_dial import (BENDS, CENTER_MS, CODES, DIAL, GAP_MS, HOLD_MS,
                                TRACKING_GRACE_MS, LeftDial, palm_angle)
from core.keyboard_fingers import refine_fingers
from core.recognition import FINGERS

Layout = int | str
PoseCode = tuple[str, str]

# A bent thumb is bit 0, a bent pinky bit 4. Keep open hands and fists neutral.
BINARY_CODES = {("binary", f"{n:05b}"): key
                for n, key in enumerate((*ascii_lowercase, "space", "backspace", "enter"), 1)}
ONE_HAND_CODES = {code: key for code, key in BINARY_CODES.items() if key not in "cfjlqvx"}
CELLS = {1: tuple(BINARY_CODES), DIAL: tuple(CODES)}
DEFAULTS = {1: ONE_HAND_CODES, DIAL: CODES}
ASSIGNABLE = (*ascii_lowercase, *digits, "space", "backspace", "enter", "tab",
              "left", "right", "up", "down", "delete", "esc")


def full_bits(hand: HandState | None) -> str:
    """Return thumb-to-pinky extension bits, preserving unknowns."""
    if hand is None:
        return ""
    symbols = {True: "1", False: "0", None: "?"}
    return "".join(symbols[getattr(hand.fingers, name)] for name in FINGERS)


def binary_value(frame: HandFrame) -> int | None:
    """Left hand, thumb first. Bent fingers contribute 1, 2, 4, 8, 16."""
    bits = full_bits(frame.left)
    if not bits or "?" in bits:
        return None
    return sum(1 << i for i, bit in enumerate(bits) if bit == "0")


def is_fist(hand: HandState | None) -> bool:
    """Ignore the thumb and tolerate one obscured non-thumb finger."""
    fingers = full_bits(hand)[1:]
    return "1" not in fingers and fingers.count("0") >= 3


def fingers_open(hand: HandState | None) -> bool:
    """Re-arm a stroke without requiring a reliable thumb measurement."""
    fingers = full_bits(hand)[1:]
    return "0" not in fingers and fingers.count("1") >= 3


class FistEnter:
    """Detect a downward stroke followed by a stop, in units of palm length."""

    WINDOW_MS = 240
    MAX_GAP_MS = 120
    MIN_TRAVEL = 0.55
    FAST_SPEED = 6.0  # palm lengths per second
    STOP_SPEED = 1.4

    def __init__(self):
        self.steps = deque()
        self.previous_ms = None
        self.locked = False

    def update(self, hand: HandState | None, now: int, fist: bool, aspect: float) -> bool:
        if fingers_open(hand):
            self.locked = False
        if (self.locked or hand is None
                or hand.landmarks is None or hand.movement_delta is None):
            self.steps.clear()
            self.previous_ms = None
            return False

        # Normalize both axes to image height before measuring travel and speed.
        wrist, base = hand.landmarks[0], hand.landmarks[9]
        size = hypot((base[0] - wrist[0]) * aspect, base[1] - wrist[1])
        previous = self.previous_ms
        self.previous_ms = now
        # Keep the sample clock when the user closes and swings at once, but
        # never count travel from a frame without evidence of a grip.
        if (not fist or previous is None or not 0 < now - previous <= self.MAX_GAP_MS
                or not isfinite(aspect) or aspect <= 0 or not isfinite(size) or size <= 1e-6):
            self.steps.clear()
            return False

        dx, dy = hand.movement_delta
        dx, dy = dx * aspect / size, dy / size
        elapsed = (now - previous) / 1000
        if not isfinite(dx) or not isfinite(dy):
            self.steps.clear()
            return False
        while self.steps and now - self.steps[0][0] > self.WINDOW_MS:
            self.steps.popleft()
        if hypot(dx, dy) <= self.STOP_SPEED * elapsed:
            # The stop is not part of the swing. A long slow move or a single
            # tracking jump cannot substitute for two fast downward samples.
            self.locked = len(self.steps) >= 2 and sum(step for _, step in self.steps) >= self.MIN_TRAVEL
            self.steps.clear()
            return self.locked
        elif dy > abs(dx) and dy / elapsed >= self.FAST_SPEED:
            self.steps.append((previous, dy))
        elif dy > abs(dx) and len(self.steps) >= 2:
            # Allow a short deceleration before the stop, without adding travel.
            return False
        else:
            self.steps.clear()
        return False


class KeyboardDecoder:
    """Use one instance per keyboard session, fed only READY frames."""

    def __init__(self, *, hands: Layout = 1, debounce_ms: int = 110, arm_ms: int | None = None,
                 dial_fingers: int = 5, dial_hold_ms: int = HOLD_MS, romaji: bool = False,
                 left_only: bool = False):
        if debounce_ms < 0:
            raise ValueError("debounce_ms must be non-negative")
        if not 70 <= dial_hold_ms <= 300:
            raise ValueError("dial_hold_ms must be between 70 and 300")
        self.debounce_ms = debounce_ms
        self.arm_ms = arm_ms
        self.dial_hold_ms = dial_hold_ms
        self.left_only = left_only
        self.romaji = romaji
        self.ime_pending = romaji
        self._layouts = {hands: dict(keys) for hands, keys in DEFAULTS.items()}
        self.set_hands(hands)
        self.set_dial_fingers(dial_fingers)

    @property
    def arm_ms(self) -> int:
        if self.hands != DIAL:
            return 0
        if self._arm_ms is not None:
            return self._arm_ms
        return CENTER_MS

    @arm_ms.setter
    def arm_ms(self, value: int | None) -> None:
        if value is not None and value < 0:
            raise ValueError("arm_ms must be non-negative")
        self._arm_ms = value

    def adjust_dial_hold(self, change_ms: int) -> None:
        self.dial_hold_ms = max(70, min(300, self.dial_hold_ms + change_ms))
        self._clear_candidate()

    def adjust_hold(self, change_ms: int) -> None:
        if self.hands == DIAL:
            self.adjust_dial_hold(change_ms)
        else:
            self.debounce_ms = max(80, min(400, self.debounce_ms + change_ms))
            self._clear_candidate()

    def set_layout(self, hands: Layout, keys: dict[PoseCode, str]) -> None:
        """Replace one layout, leaving omitted cells unassigned."""
        if hands not in CELLS or any(code not in CELLS[hands] or key not in ASSIGNABLE
                                     for code, key in keys.items()):
            raise ValueError("Invalid keyboard assignment")
        self._layouts[hands] = dict(keys)
        if hands == self.hands:
            self.reset()

    def bindings(self, hands: Layout) -> dict[PoseCode, str]:
        return self._layouts[hands].copy()

    def key_for(self, code: PoseCode) -> str | None:
        return self._layouts[self.hands].get(code)

    def set_hands(self, hands: Layout) -> None:
        """Discard pending gestures on a layout change."""
        if hands not in CELLS:
            raise ValueError("hands must be 1 or 'dial'")
        if hands != getattr(self, "hands", None):
            self.hands = hands
            self.reset()

    def set_dial_fingers(self, count: int) -> None:
        if count not in BENDS:
            raise ValueError("dial_fingers must be 3 or 5")
        if count != getattr(self, "dial_fingers", None):
            self.dial_fingers = count
            if self.hands == DIAL:
                self.reset()

    @property
    def candidate_key(self) -> str | None:
        return self.key_for(self.candidate_code) if self.candidate_code else None

    @property
    def armed(self) -> bool:
        return self.hands != DIAL or self.dial.armed

    def reset(self, *, keep_center: bool = False) -> None:
        """On focus changes keep dial orientation, never an unconfirmed input."""
        previous = self.dial if keep_center and self.hands == DIAL else None
        if previous is None:
            self._resume_until_ms = None
        self.start_since_ms: int | None = None
        self.enter = FistEnter()
        self.dial = LeftDial()
        if previous is not None:
            self.dial.resume_from(previous)
        self.recognized_frame: HandFrame | None = None
        self.confirmed_code: PoseCode | None = None
        self.last_frame_id: int | None = None
        self._clear_candidate()

    def tracking_lost(self, now: int, *, left: HandState | None = None, aspect: float = 1.0) -> None:
        """Cancel input but let a reacquired palm update the dial display."""
        if self.hands != DIAL:
            self.reset()
            return
        if self.recognized_frame is not None:
            if self.dial.zero is not None:
                self._resume_until_ms = self.recognized_frame.timestamp_ms + TRACKING_GRACE_MS
            self.reset(keep_center=True)
        if self.dial.zero is not None and (self._resume_until_ms is None or now > self._resume_until_ms):
            self.dial.wait_for_open()
        # A fast sweep may provide only isolated detections. Never count
        # these reset frames towards a hold, a release or the tracking grace.
        if left is not None and left.tracking_reset and left.handedness == "left":
            angle = palm_angle(left, aspect)
            if angle is not None:
                self.dial.follow(angle, now)

    def _clear_candidate(self) -> None:
        self.candidate_code: PoseCode | None = None
        self.candidate_since_ms: int | None = None
        self._last_pose_ms: int | None = None
        self._last_pose: str | None = None
        self._incomplete = False

    def _standard(self, frame: HandFrame, io: InputController) -> str | None:
        value = binary_value(frame)
        pose = full_bits(frame.left)
        code = ("binary", f"{value:05b}") if value is not None else None

        # Keep time across a brief occlusion only if all visible bits agree.
        # Recheck the gap on recovery, and never send from a partial pose.
        now = frame.timestamp_ms
        if self._incomplete and now - self._last_pose_ms > GAP_MS:
            self._clear_candidate()
        if "?" in pose:
            if (self._last_pose and now - self._last_pose_ms <= GAP_MS
                    and all(a == "?" or a == b for a, b in zip(pose, self._last_pose))):
                self._incomplete = True
            else:
                self._clear_candidate()
            return None
        if value == 0:
            self.confirmed_code = None
        if code is None or code == self.confirmed_code or self.key_for(code) is None:
            self._clear_candidate()
            return None
        self._last_pose, self._last_pose_ms = pose, now
        self._incomplete = False
        return self._confirm(code, now, io)

    def _drop(self, hand: HandState, now: int, io: InputController, aspect: float) -> str | None:
        """Give the fist exclusive use of a stroke, including its stop."""
        self._clear_candidate()
        if self.hands == DIAL:
            self.dial.begin_drop()
        if not self.enter.update(hand, now, True, aspect):
            return None
        self.confirmed_code = None
        return "enter" if io.key_tap("enter") else None

    def _left_dial(self, frame: HandFrame, io: InputController | None, aspect: float) -> str | None:
        angle = palm_angle(frame.left, aspect)
        if angle is None:
            self.reset(keep_center=True)
            if self.dial.zero is not None:
                self.dial.wait_for_open()
            return None
        dial = self.dial
        group = dial.group
        code = dial.update(angle, frame.left.fingers, self.dial_fingers, frame.timestamp_ms, self.arm_ms)
        if dial.gap_expired:
            self._clear_candidate()
        self.start_since_ms = dial.start_ms
        if group != dial.group:
            self.confirmed_code = None
            self._clear_candidate()
        if io is None:
            self._clear_candidate()
            return None
        if dial.bridging and dial.status == "unknown":
            # A compatible dropout may preserve the timer, but never sends a key.
            return None
        if code is None or self.key_for(code) is None:
            if code is not None:
                dial.status = "empty"
            self._clear_candidate()
            return None
        return self._confirm(code, frame.timestamp_ms, io)

    def process(self, frame: HandFrame, io: InputController | None, *, aspect: float = 1.0) -> str | None:
        """Consume one READY frame. With no output, only track the dial."""
        left_only = self.left_only or self.hands == DIAL
        if left_only and frame.right is not None:
            frame = replace(frame, right=None)
        if ((left_only and frame.left is None)
                or (frame.left is not None and frame.left.tracking_reset)
                or (frame.right is not None and frame.right.tracking_reset)):
            self.tracking_lost(frame.timestamp_ms, left=frame.left, aspect=aspect)
            return None

        # The shared camera trial skips callbacks on tracking loss or reset.
        if self.last_frame_id is not None and frame.frame_id != self.last_frame_id + 1:
            self.tracking_lost(frame.timestamp_ms)
        if self._resume_until_ms is not None and frame.timestamp_ms > self._resume_until_ms:
            self.dial.wait_for_open()
        self._resume_until_ms = None
        self.last_frame_id = frame.frame_id
        frame = replace(frame, left=refine_fingers(frame.left, aspect),
                        right=refine_fingers(frame.right, aspect))
        self.recognized_frame = frame
        if io is None:
            if self.hands == DIAL:
                self._left_dial(frame, None, aspect)
            else:
                self._clear_candidate()
            return None
        stroke_hand = frame.left if left_only else frame.right
        fist = self.armed and is_fist(stroke_hand)
        if self.hands == DIAL and (fist or self.enter.locked):
            angle = palm_angle(frame.left, aspect)
            if angle is not None:
                self.dial.follow(angle, frame.timestamp_ms)
        if fist:
            return self._drop(stroke_hand, frame.timestamp_ms, io, aspect)
        # Keep partial releases out of the key decoder until the fingers reopen.
        self.enter.update(stroke_hand, frame.timestamp_ms, False, aspect)
        if self.enter.locked:
            self._clear_candidate()
            return None
        if self.hands == DIAL:
            return self._left_dial(frame, io, aspect)
        return self._standard(frame, io)

    def _confirm(self, code: PoseCode, now: int, io: InputController) -> str | None:
        if code != self.candidate_code or self.candidate_since_ms is None:
            self.candidate_code = code
            self.candidate_since_ms = now
        duration = self.dial_hold_ms if self.hands == DIAL else self.debounce_ms
        if now - self.candidate_since_ms < duration:
            return None

        key = self.candidate_key
        if key is None:
            return None
        if self.ime_pending and len(key) == 1 and key in ascii_lowercase:
            if not io.key_tap("ime_on"):
                return None
            self.ime_pending = False
        if not io.key_tap(key):
            return None
        if self.hands == DIAL:
            self.dial.confirm()
        self.confirmed_code = code
        self._clear_candidate()
        return key
