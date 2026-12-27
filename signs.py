"""Recognise the three hand signs from MediaPipe's 21 hand landmarks.

SEAL  index + middle finger up and pressed together, ring + pinky folded
FOX   index + pinky up (ears), middle + ring bent down (snout)
PALM  all four fingers up, thumb out
"""
import numpy as np

SEAL, FOX, PALM = "seal", "fox", "palm"

WRIST, THUMB_TIP = 0, 4
# (knuckle, middle joint, tip) for each finger
INDEX, MIDDLE, RING, PINKY = (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)


def _cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _finger_state(p, finger):
    """True = up, False = folded, None = in between (matches no sign)."""
    knuckle, joint, tip = (p[i] for i in finger)
    along_palm = _cos(tip - knuckle, knuckle - p[WRIST])
    straight = _cos(joint - knuckle, tip - joint)
    # On real photos raised fingers score 0.7 or more on both, while curled
    # ones score below about 0.1 on the first.
    if along_palm > 0.6 and straight > 0.6:
        return True
    if along_palm < 0.5 or straight < 0.2:
        return False
    return None


def finger_states(world):
    p = np.asarray(world, float)
    return tuple(_finger_state(p, f) for f in (INDEX, MIDDLE, RING, PINKY))


def describe(world, sign):
    """One line for the preview's debug view."""
    names = {True: "up", False: "down", None: "?"}
    states = zip(("index", "middle", "ring", "pinky"), finger_states(world))
    return "  ".join(f"{n}:{names[s]}" for n, s in states) + f"  sign:{sign or '-'}"


def classify(world, image):
    """Name the sign one hand is making, or None.

    world: 21x3 landmarks in metres (independent of camera angle).
    image: 21x2 landmarks in pixels, y pointing down.
    """
    p, img = np.asarray(world, float), np.asarray(image, float)

    # Signs only count with the hand held upright (within about 50 degrees).
    up = img[MIDDLE[0]] - img[WRIST]
    if -up[1] < 0.64 * np.linalg.norm(up):
        return None

    fingers = finger_states(p)
    palm = np.linalg.norm(p[MIDDLE[0]] - p[WRIST]) + 1e-9

    if fingers == (True, True, False, False):
        # Fingers together. A peace sign spreads them, and must not trigger.
        parallel = _cos(p[8] - p[5], p[12] - p[9]) > 0.93
        close = np.linalg.norm(p[8] - p[12]) / palm < 0.42
        return SEAL if parallel and close else None
    if fingers == (True, False, False, True):
        return FOX
    if fingers == (True, True, True, True):
        thumb_out = np.linalg.norm(p[THUMB_TIP] - p[INDEX[0]]) / palm > 0.45
        return PALM if thumb_out else None
    return None


class HoldTrigger:
    """Fires once when a sign is held long enough.

    Dropouts shorter than `gap` seconds are forgiven, and the sign must be
    released before it can fire again.
    """

    def __init__(self, hold=0.6, gap=0.2):
        self.hold, self.gap = hold, gap
        self.sign = None
        self.since = self.seen = 0.0
        self.fired = False

    def update(self, sign, now):
        if sign is not None and sign == self.sign:
            self.seen = now
        elif now - self.seen > self.gap or self.sign is None:
            self.sign, self.since, self.seen, self.fired = sign, now, now, False
        if (self.sign and sign == self.sign and not self.fired
                and now - self.since >= self.hold):
            self.fired = True
            return self.sign
        return None

    def progress(self, now):
        if not self.sign or self.fired:
            return 0.0
        return min(1.0, (now - self.since) / self.hold)
