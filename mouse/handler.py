"""Right-hand peace movement and thumb contact clicks."""
import logging
from collections import deque
from dataclasses import dataclass, field, fields, replace
from math import hypot, isfinite
from weakref import WeakKeyDictionary

from core.hand_state import FingerState, HandFrame
from core.input_controller import InputController


GAIN_X = 1920
GAIN_Y = 1080
DEFAULT_ACCELERATION = 0.5
DEFAULT_STABILIZATION = 0.4
DEFAULT_FINE_SPEED = 0.4
PINCH_LOCK_DISTANCE = 0.60  # in palm widths
DRAG_DELAY_MS = 140
DRAG_THRESHOLD = 0.015
DRAG_WINDOW_MS = 300
TRANSITION_MS = 500
CONTACT_WAIT_MS = 60
SCROLL_STEP = 0.025


@dataclass
class _Motion:
    frame_id: int
    timestamp_ms: int
    peace_ms: int
    moving: bool = True
    dragging: bool = False
    drag_samples: deque[tuple[int, float, float]] = field(default_factory=deque)
    scroll: float | None = None
    pending: str | None = None
    residual: tuple[float, float] = (0, 0)
    fractions: tuple[float, float] = (0, 0)
    pinch_ms: int = 0
    right_clicked: bool = False


_states = WeakKeyDictionary()
_finger_history = WeakKeyDictionary()
_log = logging.getLogger(__name__)


def _drag_start(previous, state, delta):
    # A small tracking bias must not accumulate for the entire pinch.
    samples = state.drag_samples = previous.drag_samples
    now = state.timestamp_ms
    while samples and now - samples[0][0] >= DRAG_WINDOW_MS:
        samples.popleft()
    samples.append((now, *delta))
    dx = sum(x for _, x, _ in samples)
    dy = sum(y for _, _, y in samples)
    distance = hypot(dx, dy)
    _log.debug("pinch_ms=%d dx=%.5f dy=%.5f window_distance=%.5f threshold=%.5f",
               now - state.pinch_ms, *delta, distance, DRAG_THRESHOLD)
    return (dx, dy) if distance >= DRAG_THRESHOLD else None


def _remember_fingers(io: InputController, frame: HandFrame) -> FingerState:
    current = frame.right.fingers
    history = _finger_history.get(io)
    if history:
        frame_id, timestamp, last = history
        if frame.frame_id == frame_id + 1 and 0 < frame.timestamp_ms - timestamp <= TRANSITION_MS:
            current = replace(current, **{
                field.name: getattr(last, field.name)
                for field in fields(current) if getattr(current, field.name) is None
            })
    _finger_history[io] = (frame.frame_id, frame.timestamp_ms, current)
    return current


def display_frame(io, frame: HandFrame) -> HandFrame:
    """Show the effective right-hand pose without modifying recognition data."""
    history = _finger_history.get(io)
    if frame.right and history and history[:2] == (frame.frame_id, frame.timestamp_ms):
        return replace(frame, right=replace(frame.right, fingers=history[2]))
    return frame


def pause_mouse(io):
    _finger_history.pop(io, None)
    state = _states.pop(io, None)
    if state and state.dragging:
        io.mouse_release("left")


def handle_mouse(frame: HandFrame, io: InputController, *, sensitivity: float = 1.0,
                 scroll_sensitivity: float = 1.0, cursor=None,
                 acceleration: float = DEFAULT_ACCELERATION,
                 stabilization: float = DEFAULT_STABILIZATION,
                 fine_speed: float = DEFAULT_FINE_SPEED) -> str:
    """Called once per accepted frame, after the caller's io.update()."""
    previous = _states.get(io)
    hand = frame.right
    if hand is None or hand.tracking_reset:
        if cursor:
            cursor.cancel()
        pause_mouse(io)
        return "WAIT"

    now = frame.timestamp_ms
    if previous and (frame.frame_id != previous.frame_id + 1
                     or not 0 < now - previous.timestamp_ms <= TRANSITION_MS):
        if cursor:
            cursor.cancel()
        pause_mouse(io)
        previous = None
    _states.pop(io, None)
    f = _remember_fingers(io, frame)
    if previous and not previous.dragging and now - previous.peace_ms > TRANSITION_MS:
        previous = None

    contacts = hand.finger_contacts
    left, right = contacts.thumb_index, contacts.thumb_middle
    if left is True and right is True:
        if cursor:
            cursor.cancel()
        if previous and previous.dragging:
            io.mouse_release("left")
        state = _Motion(frame.frame_id, now, now, moving=False, scroll=0.0)
        _states[io] = state
        # Ignore entry motion. Image y increases downwards, wheel steps upwards.
        if previous and previous.scroll is not None and hand.movement_delta is not None:
            dy = hand.movement_delta[1]
            if isfinite(dy):
                total = previous.scroll + dy * scroll_sensitivity
                steps = int(total / SCROLL_STEP)
                state.scroll = total - steps * SCROLL_STEP
                if steps:
                    io.mouse_scroll(0, steps)
        return "SCROLL"
    if previous and previous.scroll is not None:
        # Lifting either finger must not trigger a click.
        return "WAIT"
    if previous and previous.right_clicked:
        if right is True:
            _states[io] = _Motion(frame.frame_id, now, now, moving=False, right_clicked=True)
        return "WAIT"
    if previous and previous.pending:
        button = previous.pending
        if left is False and right is False:
            io.mouse_click(button)
            return button.upper() + " CLICK"
        if (left, right) != (button == "left", button == "right"):
            return "WAIT"
        if now - previous.peace_ms < CONTACT_WAIT_MS:
            previous.frame_id = frame.frame_id
            previous.timestamp_ms = now
            _states[io] = previous
            return "HOLD"
        if button == "right":
            io.mouse_click("right")
            _states[io] = _Motion(frame.frame_id, now, now, moving=False, right_clicked=True)
            return "RIGHT CLICK"
        if not io.mouse_press("left"):
            return "WAIT"
        previous.dragging = True
        previous.pending = None
    if previous and previous.dragging:
        if left is not True or right is not False:
            if cursor and previous.moving and left is False and right is False:
                cursor.tick(finish=True)
            io.mouse_release("left")
            return "DROP" if previous.moving else "LEFT CLICK"
        state = _Motion(frame.frame_id, now, now, moving=previous.moving, dragging=True,
                        pinch_ms=previous.pinch_ms)
        _states[io] = state
        if now - state.pinch_ms < DRAG_DELAY_MS:
            return "HOLD"
        delta = hand.movement_delta
        if delta is None or not all(map(isfinite, delta)):
            return "HOLD"
        if not previous.moving:
            delta = _drag_start(previous, state, delta)
            if delta is None:
                return "HOLD"
            state.moving = True
            state.drag_samples.clear()
        _move(delta, io, sensitivity, previous, state, cursor, acceleration, stabilization, fine_speed)
        return "DRAG"
    if left is True or right is True:
        if cursor:
            cursor.cancel()
        # Allow the other finger to join before committing to a single button.
        if previous and left is not None and right is not None:
            _states[io] = _Motion(frame.frame_id, now, now, moving=False,
                                  pending="left" if left else "right", pinch_ms=now)
            return "HOLD"
        return "WAIT"

    if f.ring is True or f.pinky is True:
        return "WAIT"
    confirmed = (f.index is True and f.middle is True
                 and f.ring is False and f.pinky is False)
    if not confirmed and not previous:
        return "WAIT"
    state = _Motion(frame.frame_id, now, now if confirmed else previous.peace_ms)
    _states[io] = state
    distances = hand.contact_distances or {}
    if any(distances.get(pair, float("inf")) <= PINCH_LOCK_DISTANCE
           for pair in ("thumb_index", "thumb_middle")):
        # Freeze at the displayed position, not the interpolation target.
        if cursor:
            cursor.cancel()
        state.moving = False
        return "LOCK"
    if not confirmed:
        # Fingers may bend before they touch. Stop motion but allow the pinch.
        state.moving = False
        return "WAIT"
    if previous and previous.moving and hand.movement_delta is not None:
        _move(hand.movement_delta, io, sensitivity, previous, state, cursor, acceleration, stabilization,
              fine_speed)
    return "MOVE"


def _axis(delta, residual, radius):
    # Keep a bounded displacement around the last output. Opposite jitter
    # cancels, while sustained sub-threshold motion crosses the boundary.
    total = delta + residual
    if abs(delta) >= 0.005:
        return total, 0.0
    retained = max(-radius, min(radius, total))
    return total - retained, retained


def _move(delta, io, sensitivity, previous, state, cursor, acceleration, stabilization, fine_speed):
    dx, dy = delta
    if not (isfinite(dx) and isfinite(dy)):
        return
    dt = state.timestamp_ms - previous.timestamp_ms
    # Measure speed before sensitivity and filtering, in image units per second.
    speed = hypot(dx, dy) * 1000 / dt
    t = max(0.0, min(1.0, (speed - 0.15) / 1.05))
    gain = sensitivity * (1 + acceleration * t * t * (3 - 2 * t))
    # Blend fine control into normal speed before acceleration starts.
    blend = max(0.0, min(1.0, (speed - 0.04) / 0.08))
    gain *= fine_speed + (1 - fine_speed) * blend * blend * (3 - 2 * blend)
    radius = stabilization * 0.0025
    dx, rx = _axis(dx, previous.residual[0], radius)
    dy, ry = _axis(dy, previous.residual[1], radius)
    state.residual = rx, ry
    px, py = dx * GAIN_X * gain, dy * GAIN_Y * gain
    if cursor:
        cursor.move(px, py, dt)
    else:
        px += previous.fractions[0]
        py += previous.fractions[1]
        x, y = round(px), round(py)
        state.fractions = px - x, py - y
        if x or y:
            io.mouse_move(x, y)
