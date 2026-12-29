"""Convert mirrored MediaPipe detections to the shared interface."""
from dataclasses import replace
from math import acos, degrees, dist, expm1, hypot, isfinite

from .hand_state import FingerContacts, FingerState, HandFrame, HandState

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CONTACT_TIPS = {"thumb_index": 8, "thumb_middle": 12, "thumb_ring": 16, "thumb_pinky": 20}
CONTACT_ON = 0.35
CONTACT_OFF = 0.44
CONTACT_LIMITS = {pair: (CONTACT_ON, CONTACT_OFF) for pair in CONTACT_TIPS}
_OPEN = FingerState(True, True, True, True, True)
_FOUR = FingerState(False, True, True, True, True)
_PEACE = FingerState(False, True, True, False, False)


def _tip_and_pad(world, index, width):
    tip, joint = world[index], world[index - 1]
    length = dist(tip, joint)
    if not isfinite(length) or length < 1e-6:
        return (tip,)
    fraction = min(0.30, 0.06 * width / length)
    return tip, tuple(t + fraction * (j - t) for t, j in zip(tip, joint))


def _looks_like_pinch(world, tip, width):
    """Trust projected proximity only for two opposing, converging fingertips."""
    if tip not in (8, 12):
        return False
    a, b = world[4], world[tip]
    gap = dist(a[:2], b[:2])
    if gap > 0.22 * width or abs(a[2] - b[2]) > width:
        return False
    # A folded hand also projects overlapping tips. Require a free finger.
    if not any(dist(world[0], world[i]) > 1.3 * dist(world[0], world[i - 3])
               for i in (8, 12, 16, 20) if i != tip):
        return False
    p, q = world[3], world[tip - 1]
    if dist(p[:2], q[:2]) < gap + 0.12 * width:
        return False
    ax, ay = a[0] - p[0], a[1] - p[1]
    bx, by = b[0] - q[0], b[1] - q[1]
    lengths = hypot(ax, ay) * hypot(bx, by)
    return lengths > 0 and ax * bx + ay * by < -0.2 * lengths


def contact_distances(world):
    """Palm-width units. Downweight estimated depth but reject large depth gaps."""
    if len(world) != 21:
        return {}
    width = dist(world[5], world[17])
    if not isfinite(width) or width < 1e-6:
        return {}
    thumb = _tip_and_pad(world, 4, width)
    distances = {}
    for pair, tip in CONTACT_TIPS.items():
        other = _tip_and_pad(world, tip, width)
        weight = 0.28 if _looks_like_pinch(world, tip, width) else 0.65
        ratio = min(hypot(a[0]-b[0], a[1]-b[1], weight * (a[2]-b[2]))
                    for a in thumb for b in other) / width
        if isfinite(ratio):
            distances[pair] = ratio
    return distances


def _pixel_gap(points, image_size, i, j):
    return hypot((points[i][0] - points[j][0]) * image_size[0],
                 (points[i][1] - points[j][1]) * image_size[1])


def _refine_pinch(distances, points, image_size):
    """Check one uncertain pinch using the same frame's pixel geometry."""
    # Never turn an existing single contact into a two-finger contact.
    for pair, other in (("thumb_index", "thumb_middle"), ("thumb_middle", "thumb_index")):
        ratio = distances.get(pair, 0)
        if not CONTACT_ON < ratio <= 0.85 or distances.get(other, 0) < CONTACT_OFF:
            continue
        palm = _pixel_gap(points, image_size, 0, 9)
        if not isfinite(palm) or palm < 40:
            return
        tip, free = CONTACT_TIPS[pair], CONTACT_TIPS[other]
        separation = _pixel_gap(points, image_size, 4, tip) / palm
        # Map 20% of the projected palm length to the usual contact threshold.
        if (separation <= 0.22
                and _pixel_gap(points, image_size, 3, tip - 1) >= (separation + 0.18) * palm
                and _pixel_gap(points, image_size, 4, free) >= 0.8 * palm):
            distances[pair] = min(ratio, CONTACT_ON * (separation / 0.20))
            return


def _classify(distances, previous):
    states = {}
    for pair, ratio in distances.items():
        on, off = CONTACT_LIMITS[pair]
        if ratio <= on:
            states[pair] = True
        elif ratio >= off:
            states[pair] = False
        elif previous is not None:
            states[pair] = getattr(previous, pair)
    return FingerContacts(**states)


def finger_contacts(world, previous=None):
    return _classify(contact_distances(world), previous)


def _guard_single_contact(contacts, previous, fingers, points, image_size):
    """Mark ambiguous onsets unknown, without buffering motion or releases."""
    index, middle = contacts.thumb_index, contacts.thumb_middle
    if (index is True) == (middle is True):
        return contacts
    if previous and (previous.thumb_index or previous.thumb_middle):
        return contacts

    # In a fist the thumb may rest across several folded fingers.
    pose = (fingers.index, fingers.middle, fingers.ring, fingers.pinky)
    gripping = True not in pose and pose.count(False) >= 3
    palm = _pixel_gap(points, image_size, 0, 9)
    if gripping or (palm >= 40 and
                    _pixel_gap(points, image_size, 4, 8 if index else 12) > 0.45 * palm):
        if index:
            return replace(contacts, thumb_index=None)
        return replace(contacts, thumb_middle=None)
    return contacts


def _angle(a, b, c):
    ab, bc = dist(a, b), dist(b, c)
    if min(ab, bc) < 1e-6:
        return None
    cosine = (ab**2 + bc**2 - dist(a, c)**2) / (2 * ab * bc)
    return degrees(acos(max(-1, min(1, cosine))))


def _thumb_across_palm(world, states, previous):
    """Check opposition in the hand's own 3D frame, independent of camera roll."""
    base, tip, index, pinky = (world[i] for i in (2, 4, 5, 17))
    width = dist(index, pinky)
    if not isfinite(width) or width < 1e-6:
        return False
    axis = tuple((p - i) / width for i, p in zip(index, pinky))
    across = sum((t - i) * u for t, i, u in zip(tip, index, axis)) / width
    # A straight thumb may hold the folded fingers down beyond the palm plane.
    if (states.get("index") is True and states.get("middle") is True
            and states.get("ring") is False and states.get("pinky") is False):
        # Hysteresis only while the other four fingers still form a V.
        crossing, reach = (0.02, 0.52) if previous == _PEACE else (0.08, 0.45)
        if across >= crossing and any(dist(tip, world[j]) <= reach * width
                                      for j in (14, 15, 16, 18, 19, 20)):
            return True
    advance = sum((t - b) * u for t, b, u in zip(tip, base, axis)) / width
    # A raised thumb can project over the palm while remaining far from it.
    nearest = tuple(i + across * width * u for i, u in zip(index, axis))
    return (0.15 <= across <= 1.15 and advance >= 0.30
            and dist(tip, nearest) <= 0.55 * width)


def _thumb_on_fist(world, states):
    """A straight thumb resting on curled fingers still closes the fist."""
    if states.get("thumb") is False or not all(states.get(name) is False for name in FINGERS[1:]):
        return False
    length = sum(dist(world[i], world[i + 1]) for i in (1, 2, 3))
    palm = dist(world[0], world[9])
    if not all(isfinite(x) and x > 1e-6 for x in (length, palm)):
        return False
    # Keep a definite extension if the thumb appears unusually short.
    if states.get("thumb") is True and length < 0.90 * palm:
        return False
    return any(dist(world[4], world[i]) <= 0.40 * length for i in (6, 7, 8, 10, 11, 12))


def _borderline_thumb(world):
    """Resolve ambiguous thumb angles using curl and separation from the palm."""
    root, base, joint, tip = world[1:5]
    index, middle, pinky = world[5], world[9], world[17]
    width = dist(index, pinky)
    length = dist(root, base) + dist(base, joint) + dist(joint, tip)
    if not all(isfinite(x) and x > 1e-6 for x in (width, length)):
        return None
    extension = dist(root, tip) / length
    gap = dist(tip, index) / width
    if extension <= 0.90 and gap <= 0.65:
        return False
    if gap <= 1.0 and dist(tip, middle) <= 0.85 * width and extension <= 0.94:
        return False
    if extension >= 0.95 and gap >= 1.1 and dist(tip, middle) >= 1.2 * width:
        return True
    return None


def _borderline_finger(wrist, base, tip):
    """Resolve uncertain IP angles only for clear outward or inward direction."""
    scale = dist(wrist, base) * dist(base, tip)
    if not isfinite(scale) or scale < 1e-9:
        return None
    direction = sum((b - w) * (t - b) for w, b, t in zip(wrist, base, tip)) / scale
    if direction >= 0.55:
        return True
    if direction <= -0.20:
        return False
    return None


def finger_shape(world, *, previous=None):
    """Use metric 3D coordinates so image aspect ratio does not bias angles."""
    if len(world) != 21:
        return FingerState(), None
    states, angles = {}, {}
    for name, start in zip(FINGERS, range(1, 21, 4)):
        a, b, c, d = world[start:start + 4]
        near, far = _angle(a, b, c), _angle(b, c, d)
        if near is None or far is None:
            continue
        angles[name] = (near, far)
        if min(near, far) >= 145:
            states[name] = True
        elif min(near, far) <= 130:
            states[name] = False
        elif name != "thumb":
            states[name] = _borderline_finger(world[0], a, d)
            # A curled outer finger may point sideways while staying near the wrist.
            if name in ("ring", "pinky") and states[name] is None:
                radius = dist(world[0], a)
                if isfinite(radius) and radius > 1e-6 and dist(world[0], d) <= 1.2 * radius:
                    states[name] = False
        else:
            states[name] = _borderline_thumb(world)
    # Only reconsider the pinky with a clear extended middle and curled ring.
    if ("pinky" in angles and states.get("middle") is True
            and states.get("ring") is False and states.get("pinky") is not False):
        a, b, c, d = world[17:21]
        radius = dist(world[0], a)
        if isfinite(radius) and radius > 1e-6 and dist(world[0], d) < radius:
            states["pinky"] = False
        elif states.get("pinky") is None and max(angles["pinky"]) < 145:
            length = dist(a, b) + dist(b, c) + dist(c, d)
            if dist(a, d) <= 0.85 * length:
                states["pinky"] = False
    if "thumb" in angles and (_thumb_across_palm(world, states, previous)
                              or _thumb_on_fist(world, states)):
        states["thumb"] = False
    return FingerState(**states), angles or None


def _xyz(points):
    return tuple((p.x, p.y, p.z) for p in points)


def _open_palm(fingers, points, image_size, previous=None, *, world=None):
    """Resolve open and folded fingers using the projected palm."""
    if fingers.ring is False and fingers.pinky is False:
        return fingers

    def gap(i, j):
        return _pixel_gap(points, image_size, i, j)

    palm = gap(0, 9)
    width = gap(5, 17)
    if not (isfinite(palm) and palm >= 20 and 0.5 * palm <= width <= 1.3 * palm):
        return fingers
    # A straight thumb can pin just one outer finger against the palm.
    if world is not None and fingers.index and fingers.middle:
        for bent, free, extended in ((20, 16, fingers.ring), (16, 20, fingers.pinky)):
            if (extended and gap(4, bent) <= 0.28 * palm and gap(4, free) >= 0.6 * palm
                    and 0 < gap(0, bent) <= 1.4 * gap(0, bent - 3)
                    and gap(0, free) >= 1.5 * gap(0, free - 3) > 0):
                length = dist(world[0], world[9])
                if isfinite(length) and length > 1e-6 and dist(world[4], world[bent]) <= 0.5 * length:
                    return FingerState(False, True, True, free == 16, free == 20)
    # A thumb near the little-finger knuckle and inside the wrist-to-index
    # radius is folded across the palm, even if its own joints are straight.
    thumb_radius = gap(0, 4)
    index_radius = gap(0, 5)
    tucked = (0 < thumb_radius <= 1.05 * index_radius and gap(4, 17) <= 0.8 * width)
    if tucked and fingers.index and fingers.middle and fingers.ring and fingers.pinky:
        return _FOUR
    if fingers == _OPEN or palm < 40:
        return fingers
    reach = 1.05 if previous == _OPEN else 1.10
    if not tucked and not (thumb_radius >= reach * index_radius and gap(4, 17) >= width
                           and gap(2, 4) >= 0.97 * (gap(2, 3) + gap(3, 4)) > 0):
        return fingers
    for tip in (20, 16, 12, 8):
        base = tip - 3
        if not gap(0, tip) >= 1.6 * gap(0, base) > 0:
            return fingers
        length = gap(base, base + 1) + gap(base + 1, tip - 1) + gap(tip - 1, tip)
        if not gap(base, tip) >= 0.97 * length > 0:
            return fingers
    return _FOUR if tucked else _OPEN


def _smooth_palm(previous, measured, elapsed_ms, motion=None):
    """Smooth small deviations, with less lag for deliberate motion."""
    # Normalized image units. Use elapsed time rather than a fixed frame count.
    gap = dist(previous, measured)
    if gap >= 0.02:
        return measured
    # 80 ms at rest, 16 ms at a 1% deviation.
    tau_ms = 80 / (1 + (gap / 0.005) ** 2)
    if motion is not None and gap > 0 and elapsed_ms <= 100:
        dx, dy = motion
        advance = (dx * (measured[0] - previous[0]) +
                   dy * (measured[1] - previous[1])) / gap
        # Speed up only for consistent movement. Never extrapolate the palm.
        weight = min(1.0, max(0.0, (min(advance, gap) - 0.0008) / 0.0012))
        tau_ms -= weight * max(0.0, tau_ms - 12)
    alpha = -expm1(-elapsed_ms / tau_ms)
    return tuple(old + alpha * (new - old) for old, new in zip(previous, measured))


class HandTracker:
    def __init__(self):
        self.previous = HandFrame(-1, -1)

    def convert(self, result, timestamp_ms: int, *, mirrored: bool = False,
                image_size: tuple[int, int] | None = None) -> HandFrame:
        """Correct labels for mirrored inference without reflecting coordinates again."""
        prev = self.previous
        if timestamp_ms <= prev.timestamp_ms:
            raise ValueError("Capture timestamps must increase")
        # Keep the strongest candidate if both detections claim the same side.
        best = {}
        for i, (labels, points) in enumerate(zip(result.handedness, result.hand_landmarks)):
            if not labels or len(points) != 21:
                continue
            side = (labels[0].category_name or "").lower()
            score = labels[0].score
            if side not in ("left", "right") or score < 0.6:
                continue
            if mirrored:
                side = "right" if side == "left" else "left"
            if side not in best or score > best[side][0]:
                best[side] = score, i, _xyz(points)

        hands = {}
        for side, (_, i, points) in best.items():
            world = result.hand_world_landmarks
            coords = _xyz(world[i]) if i < len(world) else ()
            old = getattr(prev, side)
            elapsed = timestamp_ms - prev.timestamp_ms
            recent = old.fingers if old is not None and elapsed <= 75 else None
            fingers, angles = finger_shape(coords, previous=recent)
            if image_size is not None and angles and len(angles) == 5:
                fingers = _open_palm(fingers, points, image_size, recent, world=coords)
            palm = tuple(sum(points[j][axis] for j in (0, 5, 9, 13, 17)) / 5
                         for axis in (0, 1))
            reset = old is None or elapsed > 500
            if not reset:
                palm = _smooth_palm(old.palm_position, palm, elapsed,
                                    old.movement_delta)
            distances = contact_distances(coords)
            if image_size is not None:
                _refine_pinch(distances, points, image_size)
            previous_contacts = None if reset else old.finger_contacts
            contacts = _classify(distances, previous_contacts)
            if image_size is not None and (contacts.thumb_index or contacts.thumb_middle):
                contacts = _guard_single_contact(contacts, previous_contacts, fingers,
                                                 points, image_size)
            delta = None if reset else (palm[0] - old.palm_position[0],
                                        palm[1] - old.palm_position[1])
            hands[side] = HandState(side, fingers=fingers, landmarks=points,
                                    finger_angles=angles, palm_position=palm,
                                    movement_delta=delta, tracking_reset=reset,
                                    finger_contacts=contacts, contact_distances=distances or None)
        self.previous = HandFrame(prev.frame_id + 1, timestamp_ms, **hands)
        return self.previous
