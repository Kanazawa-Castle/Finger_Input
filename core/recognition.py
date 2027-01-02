"""Convert MediaPipe detections to the shared interface."""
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
_FIST = FingerState(False, False, False, False, False)


def _tip_and_pad(world, index, width):
    tip, joint = world[index], world[index - 1]
    length = dist(tip, joint)
    if not isfinite(length) or length < 1e-6:
        return (tip,)
    fraction = min(0.30, 0.06 * width / length)
    return tip, tuple(t + fraction * (j - t) for t, j in zip(tip, joint))


def _depth_weight(world, tip, width):
    """Blend depth confidence across the weakest pinch cue."""
    if tip not in (8, 12):
        return .65
    a, b = world[4], world[tip]
    gap = dist(a[:2], b[:2]) / width
    depth = abs(a[2] - b[2]) / width
    if gap >= .26 or depth >= 1.05:
        return .65
    p, q = world[3], world[tip - 1]
    convergence = dist(p[:2], q[:2]) / width - gap
    ax, ay = a[0] - p[0], a[1] - p[1]
    bx, by = b[0] - q[0], b[1] - q[1]
    lengths = hypot(ax, ay) * hypot(bx, by)
    opposition = -(ax * bx + ay * by) / max(lengths, .001 * width**2)
    free = max(dist(world[0], world[i]) / max(dist(world[0], world[i-3]), .01 * width)
               for i in (8, 12, 16, 20) if i != tip)
    confidence = min(1., (.26-gap)/.08, (1.05-depth)/.10, (free-1.25)/.10,
                     (convergence-.08)/.08, (opposition-.10)/.20)
    return .65 - .37 * max(0., confidence)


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
        weight = _depth_weight(world, tip, width)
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


def _implausible_tip(world, tip, palm_length):
    """A misplaced tip can make the last segment longer than the rest of its finger."""
    last = dist(world[tip - 1], world[tip])
    if not last > 0.6 * palm_length > 1e-6:
        return False
    proximal = (dist(world[tip - 3], world[tip - 2])
                + dist(world[tip - 2], world[tip - 1]))
    return last > proximal > 1e-6


def _projected_gap(points, image_size, tip):
    palm = _pixel_gap(points, image_size, 0, 9)
    if not isfinite(palm) or palm < 40:
        return None
    gap = _pixel_gap(points, image_size, 4, tip) / palm
    return gap if isfinite(gap) else None


def _stable_index_pinch(previous, points, image_size, distances):
    """Bridge one depth outlier only when the projected pinch stays closed."""
    if not (previous and previous.contact_distances
            and previous.finger_contacts.thumb_index is True
            and previous.finger_contacts.thumb_middle is False
            and CONTACT_OFF <= distances["thumb_index"] <= .60
            and distances["thumb_middle"] >= CONTACT_OFF):
        return False
    before = _projected_gap(previous.landmarks, image_size, 8)
    now = _projected_gap(points, image_size, 8)
    if before is None or now is None or max(before, now) >= .23 or now - before >= .08:
        return False
    last = previous.contact_distances.get("thumb_index", float("inf"))
    return last <= CONTACT_ON or (last <= .40 and max(before, now) <= .18)


def _guard_single_contact(contacts, previous, fingers, points, image_size, world,
                          distances, recent_hand):
    """Cross-check single contacts without buffering movement."""
    index, middle = contacts.thumb_index, contacts.thumb_middle
    if (index is True) == (middle is True):
        return contacts
    pair, other = ("thumb_index", "thumb_middle") if index else ("thumb_middle", "thumb_index")
    tip = CONTACT_TIPS[pair]
    if previous and getattr(previous, pair) is True:
        # A small but sustained opening can stay inside the hysteresis band.
        # Require two fresh samples and a visible gap. Preserve scroll transitions.
        if (recent_hand and recent_hand.contact_distances
                and getattr(previous, other) is False
                and distances.get(other, 0) >= CONTACT_OFF
                and distances.get(pair, 0) >= 0.365):
            gap = _projected_gap(points, image_size, tip)
            before = _projected_gap(recent_hand.landmarks, image_size, tip)
            if gap is not None and before is not None:
                opened = gap > .45 and before < .23
                sustained = (gap >= .23 and before >= .23
                             and recent_hand.contact_distances.get(pair, 0) >= .365)
                if opened or sustained:
                    return replace(contacts, **{pair: False})
        return contacts

    # In a fist the thumb may rest across several folded fingers.
    pose = (fingers.index, fingers.middle, fingers.ring, fingers.pinky)
    gripping = True not in pose and pose.count(False) >= 3
    palm_px = _pixel_gap(points, image_size, 0, 9)
    palm_length = dist(world[0], world[9])
    gap = _pixel_gap(points, image_size, 4, tip)
    # Depth errors can make the farther projected finger win. A cluster
    # of curled fingers can also look like an isolated pinch.
    conflict = False
    if palm_px >= 40 and distances.get(other, float("inf")) <= 0.60:
        alternate = _pixel_gap(points, image_size, 4, CONTACT_TIPS[other])
        clustered = (alternate <= 0.30 * palm_px
                     and (alternate <= gap + 0.06 * palm_px or True not in pose[:2]))
        conflict = alternate + 0.08 * palm_px < gap or clustered
    if (gripping or conflict or (palm_px >= 40 and gap > 0.45 * palm_px)
            or _implausible_tip(world, tip, palm_length)
            or _implausible_tip(world, 4, palm_length)):
        if index:
            return replace(contacts, thumb_index=None)
        return replace(contacts, thumb_middle=None)
    return contacts


def _angle(a, b, c):
    ab, bc = dist(a, b), dist(b, c)
    if not (isfinite(ab) and isfinite(bc)) or min(ab, bc) < 1e-6:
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


def _thumb_against_folded_finger(world, states, axes):
    """A thumb bracing a curled finger can have straight joints in a side view."""
    if (not axes or axes[2] is None or states.get("thumb") is False
            or states.get("index") is not True or states.get("middle") is True
            or states.get("ring") is not False):
        return False
    length = axes[0]
    if dist(world[0], world[4]) > 1.38 * length:
        return False
    return any(states.get(name) is False
               and dist(world[0], world[tip]) <= 1.3 * dist(world[0], world[tip-3])
               and any(dist(world[4], world[j]) <= .30 * length for j in range(tip-2, tip+1))
               for name, tip in (("middle", 12), ("ring", 16)))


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


def _joint_curl(world, start, name, angles, previous):
    """Two moderate bends can turn the distal segment back toward the palm."""
    if not (130 < min(angles) and max(angles) < 145):
        return False
    base, pip, dip, tip = world[start:start+4]
    holding = previous is not None and getattr(previous, name) is False
    first, last = dist(base, pip), dist(dip, tip)
    length = first + dist(pip, dip) + last
    if dist(base, tip) > (.88 if holding else .86) * length:
        return False
    # Reject a zigzag from a single noisy joint: the end segments must diverge.
    dot = sum((p-b)*(t-d) for b, p, d, t in zip(base, pip, dip, tip))
    return dot <= (.32 if holding else .25) * first * last


def _palm_axes(world):
    """Build one hand-relative frame for all four non-thumb fingers."""
    wrist, index, middle, pinky = world[0], world[5], world[9], world[17]
    length, width = dist(wrist, middle), dist(index, pinky)
    if not (isfinite(length) and isfinite(width) and length >= 1e-6
            and width >= .08 * length and dist(wrist, index) >= .5 * length
            and dist(wrist, pinky) >= .5 * length):
        return None
    axis = tuple((m-w)/length for m, w in zip(middle, wrist))
    if width < .3 * length:
        # A side view can collapse the width while preserving the long axis.
        return length, axis, None
    x, y, z = axis
    a, b, c = ((p-i)/width for p, i in zip(pinky, index))
    normal = (y*c-z*b, z*a-x*c, x*b-y*a)
    size = hypot(*normal)
    # A collapsed palm plane cannot disambiguate flexion from finger spread.
    unit = tuple(v/size for v in normal) if size >= .75 else None
    return length, axis, unit


def _palm_fold(world, start, axes):
    """Check MCP flexion even when the two distal joints are straight."""
    if axes is None:
        return False
    length, axis, normal = axes
    base, pip, dip, tip = world[start:start+4]

    def project(point, direction):
        return sum((p-b)*v for p, b, v in zip(point, base, direction))

    forward = project(tip, axis)
    if (forward < -.22 * length and dist(world[0], tip) < .9 * dist(world[0], base)
            and project(dip, axis) < -.10 * length and project(pip, axis) < .05 * length):
        return True
    if normal is None or forward > .45 * length:
        return False
    reach = dist(base, tip)
    if not .35 * length <= reach <= 1.3 * length:
        return False
    # Both the proximal segment and the whole finger must point out of plane.
    depth = project(tip, normal)
    proximal = project(pip, normal)
    # A finger that has passed perpendicular can point back toward the wrist.
    # Reject sideways spread and isolated depth jumps at the tip.
    if (forward < -.15 * length and abs(depth) >= .40 * length
            and hypot(forward, depth) >= .90 * reach
            and 0 < proximal / depth < project(dip, normal) / depth < 1):
        return True
    # Oblique open fingers sometimes gain spurious depth. Relax the proximal
    # check only for a short reach from the wrist or a nearly transverse tip.
    compact = forward <= .10 * length or dist(world[0], tip) <= 1.35 * dist(world[0], base)
    # The pinky's short proximal segment is less reliable when foreshortened.
    proximal_limit = .65 if start != 17 and compact and abs(forward) <= .25 * reach else .90
    depth_limit = .93 if compact else .94
    return (abs(depth) >= depth_limit * reach and abs(proximal) >= proximal_limit * dist(base, pip)
            and 0 < proximal / depth < project(dip, normal) / depth < 1)


def finger_shape(world, *, previous=None):
    """Use metric 3D coordinates so image aspect ratio does not bias angles."""
    if len(world) != 21:
        return FingerState(), None
    states, angles = {}, {}
    axes = _palm_axes(world)
    for name, start in zip(FINGERS, range(1, 21, 4)):
        a, b, c, d = world[start:start + 4]
        near, far = _angle(a, b, c), _angle(b, c, d)
        if near is None or far is None:
            continue
        angles[name] = (near, far)
        if min(near, far) >= 145:
            states[name] = name == "thumb" or not _palm_fold(world, start, axes)
        elif min(near, far) <= 130:
            states[name] = False
        elif name != "thumb":
            states[name] = _borderline_finger(world[0], a, d)
            if ((states[name] is not False and _palm_fold(world, start, axes))
                    or (states[name] is True and _joint_curl(world, start, name, angles[name], previous))):
                states[name] = False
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
                              or _thumb_on_fist(world, states)
                              or _thumb_against_folded_finger(world, states, axes)):
        states["thumb"] = False
    return FingerState(**states), angles or None


def _xyz(points):
    return tuple((p.x, p.y, p.z) for p in points)


def _compact_fingers(fingers, points, image_size, world):
    """Check foreshortened fingers against both the knuckles and the image."""
    pose = (fingers.index, fingers.middle, fingers.ring, fingers.pinky)
    possible_v = True in pose[:2] and False in pose[2:]
    if fingers in (_PEACE, _FIST) or (not possible_v and pose.count(False) < 2):
        return fingers
    length = dist(world[0], world[9])
    pixels = _pixel_gap(points, image_size, 0, 9)
    if not (isfinite(length) and length > 1e-6 and isfinite(pixels) and pixels >= 40):
        return fingers

    def short(tip, limit):
        base = tip - 3
        return (0 < dist(world[0], world[tip]) <= 1.3 * dist(world[0], world[base])
                and dist(world[base], world[tip]) <= .90 * length
                and 0 < _pixel_gap(points, image_size, 0, tip)
                <= limit * _pixel_gap(points, image_size, 0, base))

    def extended(tip):
        base = tip - 3
        path = sum(_pixel_gap(points, image_size, j, j+1) for j in range(base, tip))
        return (_pixel_gap(points, image_size, 0, tip)
                >= 1.75 * _pixel_gap(points, image_size, 0, base) > 0
                and _pixel_gap(points, image_size, base, tip) >= .98 * path > 0)

    reach = .36
    if (possible_v and short(16, 1.4) and short(20, 1.4)
            and dist(world[0], world[8]) >= 1.5 * dist(world[0], world[5])
            and dist(world[0], world[12]) >= 1.5 * length):
        # Require a clear projected V before overriding an ambiguous joint.
        separated = _pixel_gap(points, image_size, 8, 12) >= .45 * pixels
        if separated and extended(8) and extended(12):
            reach = .42
        elif fingers.index is not True or fingers.middle is not True or pose.count(False) < 2:
            return fingers
        targets = (9, 13, 14, 15, 16, 17, 18, 19, 20)
        candidate = _PEACE
    elif pose.count(False) >= 2 and all(short(i, 1.18) for i in (8, 12, 16, 20)):
        targets = (6, 7, 8, 10, 11, 12)
        candidate = _FIST
    else:
        return fingers
    if (dist(world[0], world[4]) <= 1.4 * length
            and any(dist(world[4], world[j]) <= reach * length
                    and _pixel_gap(points, image_size, 4, j) <= reach * pixels for j in targets)):
        return candidate
    return fingers


def _open_palm(fingers, points, image_size, previous=None, *, world=None, angles=None):
    """Resolve open and folded fingers using the projected palm."""
    def gap(i, j):
        return _pixel_gap(points, image_size, i, j)

    palm = gap(0, 9)
    if world is not None and angles:
        fingers = _compact_fingers(fingers, points, image_size, world)
        # When looking along the hand a raised pinky can appear bent in depth.
        # Require an isolated, straight silhouette and a clearly open thumb.
        if (fingers.thumb is True and fingers.index is False and fingers.ring is False
                and fingers.pinky is not True and palm >= 40 and "pinky" in angles
                and min(angles["pinky"]) >= 120 and gap(0, 4) >= 1.2 * palm
                and gap(0, 20) >= 1.55 * gap(0, 17) > 0 and gap(16, 20) >= .50 * palm
                and gap(17, 20) >= .98 * (gap(17, 18) + gap(18, 19) + gap(19, 20)) > 0):
            fingers = replace(fingers, pinky=True)
    if fingers.ring is False and fingers.pinky is False:
        return fingers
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
    if tucked and world is not None and fingers.thumb is True:
        # Projected overlap alone cannot fold a thumb pointing at the camera.
        length = dist(world[0], world[9])
        if (length > 1e-6 and dist(world[0], world[4]) > 1.12 * dist(world[0], world[5])
                and min(dist(world[4], world[j]) for j in (5, 9, 13, 17)) > .75 * length):
            tucked = False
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
    # A curl toward the camera can look straight in the projected image.
    if world is not None and angles:
        axes = _palm_axes(world)
        for name, start in zip(FINGERS[1:], (5, 9, 13, 17)):
            if getattr(fingers, name) is not False or name not in angles:
                continue
            if (min(angles[name]) >= 145 and _palm_fold(world, start, axes)
                    or _joint_curl(world, start, name, angles[name], previous)):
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


def _predict_palm(hand, elapsed, interval):
    dx, dy = hand.movement_delta or (0, 0)
    x, y = hand.palm_position
    scale = min(1.5, elapsed / interval, .08 / max(.001, hypot(dx, dy)))
    return x + dx * scale, y + dy * scale


def _match_pair(candidates, left, right):
    """Require each predicted palm to prefer its own detection independently."""
    a, b = candidates
    if dist(a[3], b[3]) < .08:
        return None
    if dist(left, a[3]) > dist(left, b[3]):
        a, b = b, a
    for predicted, own, other in ((left, a, b), (right, b, a)):
        error = dist(predicted, own[3])
        if error > .13 or error + .05 > dist(predicted, other[3]):
            return None
    return {"left": a, "right": b}


def _resolve_sides(best, candidates, previous, elapsed, interval, missing):
    """Match detections only. Never synthesize a hand or restore held input."""
    duplicate = len(candidates) == 2 and len(best) == 1
    if elapsed > 100 or not candidates or len(candidates) > 2:
        return best, duplicate
    if len(candidates) == 1:
        side, candidate = next(iter(best.items()))
        opposite = "right" if side == "left" else "left"
        own, other = getattr(previous, side), getattr(previous, opposite)
        if own and other:
            # A lone detection needs stronger evidence than a matched pair.
            if (dist(candidate[3], _predict_palm(own, elapsed, interval)) >= .22
                    and dist(candidate[3], _predict_palm(other, elapsed, interval)) <= .08):
                return {opposite: candidate}, False
        elif other and dist(candidate[3], _predict_palm(other, elapsed, interval)) <= .06:
            # Do not move a continuously observed hand to the vacant slot
            # during a brief label flicker after losing its partner.
            if missing and missing[0] == side and dist(candidate[3], missing[2]) >= .22:
                return {opposite: candidate}, False
        return best, False
    if previous.left and previous.right:
        left = _predict_palm(previous.left, elapsed, interval)
        right = _predict_palm(previous.right, elapsed, interval)
        if not duplicate:
            # Respect labels near a crossing or on a small change of position.
            if (dist(left, best["left"][3]) < .18
                    or dist(right, best["right"][3]) < .18):
                return best, False
    elif duplicate and missing:
        # Only position survives a brief loss. The returning hand is reset.
        side, _, position = missing
        if side == "left" and previous.right:
            left, right = position, _predict_palm(previous.right, elapsed, interval)
        elif side == "right" and previous.left:
            left, right = _predict_palm(previous.left, elapsed, interval), position
        else:
            return best, True
    else:
        return best, duplicate
    matched = _match_pair(candidates, left, right)
    if matched is not None:
        return matched, False
    return best, duplicate


def _dorsal_fingers(fingers, points, size, world, angles, *, right_in_image):
    """Check each silhouette in palm coordinates when the hand lies flat."""
    width, height = size
    dx = (points[9][0] - points[0][0]) * width
    dy = (points[9][1] - points[0][1]) * height
    bx = (points[17][0] - points[5][0]) * width
    by = (points[17][1] - points[5][1]) * height
    # The wrist-to-middle and index-to-pinky axes reverse winding on the palm side.
    cross = dx * by - dy * bx
    if (cross > 0) != right_in_image:
        return fingers
    palm = hypot(dx, dy)
    span = hypot(bx, by)
    # Avoid foreshortened palms and edge-on views.
    if not (palm >= 32 and .45 * palm <= span <= 1.15 * palm
            and abs(cross) >= .75 * palm * span):
        return fingers
    xy = [(x * width, y * height) for x, y, _ in points]

    def forward(i, j):
        return ((xy[j][0] - xy[i][0]) * dx + (xy[j][1] - xy[i][1]) * dy) / (palm * palm)

    changes = {}
    for name, base in zip(FINGERS[1:], (5, 9, 13, 17)):
        tip = base + 3
        state = getattr(fingers, name)
        reach = forward(base, tip)
        radius = dist(world[0], world[base])
        if not radius > 1e-6:
            continue
        ratio = dist(world[0], world[tip]) / radius
        # Hidden fingertips can be reconstructed with nearly straight joints.
        if (state is not False and reach <= .04 and forward(base + 1, tip) <= -.10
                and ratio <= 1.40 and min(angles[name]) < 160):
            changes[name] = False
        elif (state is None and reach >= (.35 if name == "pinky" else .5)
              and ratio >= 1.45 and min(angles[name]) >= 135):
            path = sum(dist(xy[j], xy[j+1]) for j in range(base, tip))
            if dist(xy[base], xy[tip]) >= .97 * path > 0:
                changes[name] = True

    if fingers.thumb is None:
        # Positive on the thumb side for either hand, regardless of roll.
        spread = ((xy[5][0] - xy[4][0]) * bx + (xy[5][1] - xy[4][1]) * by) / (span * span)
        if spread <= -.20 and dist(xy[4], xy[9]) <= .55 * palm:
            changes["thumb"] = False
        elif spread >= .45 and min(angles["thumb"]) >= 135 and dist(xy[2], xy[4]) >= .32 * palm:
            changes["thumb"] = True
    return replace(fingers, **changes) if changes else fingers


class HandTracker:
    def __init__(self):
        self.previous = HandFrame(-1, -1)
        self._index_since = {}
        self._interval = 33
        self._missing = None

    def convert(self, result, timestamp_ms: int, *, mirrored: bool = False,
                image_size: tuple[int, int] | None = None) -> HandFrame:
        """Correct labels for mirrored inference without reflecting coordinates again."""
        prev = self.previous
        if timestamp_ms <= prev.timestamp_ms:
            raise ValueError("Capture timestamps must increase")
        elapsed = timestamp_ms - prev.timestamp_ms
        candidates = []
        best = {}
        for i, (labels, points) in enumerate(zip(result.handedness, result.hand_landmarks)):
            if not labels or len(points) != 21:
                continue
            side = (labels[0].category_name or "").lower()
            score = labels[0].score
            if side not in ("left", "right") or not isfinite(score) or score < 0.6:
                continue
            if mirrored:
                side = "right" if side == "left" else "left"
            points = _xyz(points)
            palm = tuple(sum(points[j][axis] for j in (0, 5, 9, 13, 17)) / 5
                         for axis in (0, 1))
            if not all(map(isfinite, palm)):
                continue
            candidate = score, i, points, palm
            candidates.append(candidate)
            if side not in best or score > best[side][0]:
                best[side] = candidate
        if self._missing and timestamp_ms - self._missing[1] > 100:
            self._missing = None
        best, ambiguous = _resolve_sides(best, candidates, prev, elapsed,
                                         self._interval, self._missing)
        if len(best) != 1 or ambiguous or elapsed > 100:
            self._missing = None
        elif prev.left and prev.right:
            absent = "right" if "left" in best else "left"
            self._missing = absent, prev.timestamp_ms, getattr(prev, absent).palm_position
        self._interval = elapsed

        hands = {}
        index_since = {}
        for side, (_, i, points, palm) in best.items():
            world = result.hand_world_landmarks
            coords = _xyz(world[i]) if i < len(world) else ()
            old = None if ambiguous else getattr(prev, side)
            recent = old.fingers if old is not None and elapsed <= 75 else None
            fingers, angles = finger_shape(coords, previous=recent)
            if image_size is not None and angles and len(angles) == 5:
                fingers = _open_palm(fingers, points, image_size, recent, world=coords,
                                     angles=angles)
                fingers = _dorsal_fingers(fingers, points, image_size, coords, angles,
                                          right_in_image=(side == "right") != mirrored)
            reset = old is None or elapsed > 500
            if not reset:
                palm = _smooth_palm(old.palm_position, palm, elapsed,
                                    old.movement_delta)
            distances = contact_distances(coords)
            if image_size is not None:
                _refine_pinch(distances, points, image_size)
            previous_contacts = None if reset else old.finger_contacts
            since = (self._index_since.get(side, timestamp_ms)
                     if not reset and elapsed <= 50 else timestamp_ms)
            # A bridged sample is not evidence for hysteresis on the next frame.
            if (previous_contacts and previous_contacts.thumb_index and old.contact_distances
                    and old.contact_distances.get("thumb_index", 0) >= CONTACT_OFF):
                previous_contacts = replace(previous_contacts, thumb_index=False)
            contacts = _classify(distances, previous_contacts)
            if image_size is not None and (contacts.thumb_index or contacts.thumb_middle):
                contacts = _guard_single_contact(contacts, previous_contacts, fingers,
                                                 points, image_size, coords, distances,
                                                 old if recent is not None else None)
            if image_size is not None and contacts.thumb_middle is False:
                if contacts.thumb_index is True:
                    index_since[side] = since
                elif (contacts.thumb_index is False and prev.timestamp_ms - since >= 100
                      and _stable_index_pinch(old, points, image_size, distances)):
                    contacts = replace(contacts, thumb_index=True)
            delta = None if reset else (palm[0] - old.palm_position[0],
                                        palm[1] - old.palm_position[1])
            hands[side] = HandState(side, fingers=fingers, landmarks=points,
                                    finger_angles=angles, palm_position=palm,
                                    movement_delta=delta, tracking_reset=reset,
                                    finger_contacts=contacts, contact_distances=distances or None)
        self._index_since = index_since
        self.previous = HandFrame(prev.frame_id + 1, timestamp_ms, **hands)
        return self.previous
