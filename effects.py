"""The two vanish effects. Every shape is drawn from the point lists below.

An effect is a pure function of time: t=0 is "fully here", t=DURATION is "gone
and the air is clear". Playing it backwards is therefore the reappear effect.
"""
import cv2
import numpy as np

FIXED_POINT = 4  # sub-pixel bits for cv2.fillPoly, keeps small shapes smooth


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _fill(img, pts, color):
    pts = np.round(np.asarray(pts) * (1 << FIXED_POINT)).astype(np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA, FIXED_POINT)


def _patchy_noise(h, w, rng):
    """Blotchy h x w field whose values are spread evenly over 0..1."""
    gh, gw = max(2, h // 8), max(2, w // 8)
    total = np.zeros((gh, gw), np.float32)
    for cells, weight in ((7, 1.0), (16, 0.6), (40, 0.3)):
        small = rng.random((cells, cells * 16 // 9)).astype(np.float32)
        total += weight * cv2.resize(small, (gw, gh), interpolation=cv2.INTER_CUBIC)
    return _spread_evenly(total)


def _spread_evenly(field):
    ranks = np.empty(field.size, np.float32)
    ranks[np.argsort(field, axis=None)] = np.linspace(0, 1, field.size, dtype=np.float32)
    return ranks.reshape(field.shape)


class Effect:
    DURATION = 2.8   # seconds, including particles clearing the frame
    DISSOLVE = 1.3   # the body is completely gone by this time
    BAND = 0.30      # how long a patch is tinted before it lets go
    SOFT = 0.10      # how long a patch takes to fade once it lets go
    COUNT = 100
    TINT = (0, 0, 0)  # BGR

    def __init__(self, mask, rng=None):
        """mask: HxW float32, 1 where the person is."""
        self.rng = rng = rng or np.random.default_rng()
        self.h, self.w = h, w = mask.shape
        ys, xs = np.nonzero(mask[::4, ::4] > 0.5)
        if len(xs) < 50:  # nobody found: burst from the middle of the frame
            ys, xs = np.mgrid[h // 12:h // 4, w // 12:w // 6]
            ys, xs = ys.ravel(), xs.ravel()
        pick = rng.integers(0, len(xs), self.COUNT)
        self.origin = np.stack([xs[pick], ys[pick]], 1).astype(np.float32) * 4
        self.center = np.array([xs.mean(), ys.mean()], np.float32) * 4

        field = self._order(_patchy_noise(h, w, rng))
        gy = np.clip(self.origin[:, 1] / h * field.shape[0], 0, field.shape[0] - 1).astype(int)
        gx = np.clip(self.origin[:, 0] / w * field.shape[1], 0, field.shape[1] - 1).astype(int)
        # A particle leaves at the moment the patch of body under it goes.
        self.launch = self._let_go_time(field[gy, gx])
        self.let_go = self._let_go_time(cv2.resize(field, (w, h)))
        self.tint_img = np.full((h, w, 3), self.TINT, np.uint8)
        self._setup()

    def _let_go_time(self, field):
        return self.BAND + field * (self.DISSOLVE - self.SOFT - self.BAND)

    def _order(self, noise):
        """Which parts go first (0) and last (1)."""
        return noise

    def _setup(self):
        pass

    def composite(self, frame, background, mask, t):
        """Live frame dissolving into the empty-room picture, no particles."""
        if t >= self.DISSOLVE:
            return background.copy()
        keep = np.clip((self.let_go + self.SOFT - t) / self.SOFT, 0, 1)
        tint = np.clip(1 - (self.let_go - t) / self.BAND, 0, 1) * mask * 0.94
        body = cv2.blendLinear(frame, self.tint_img, 1 - tint, tint)
        # Off the body, just cross-fade from the live room to the stored one.
        room = 1 - float(smoothstep(t / self.DISSOLVE))
        alpha = (mask * keep + (1 - mask) * room).astype(np.float32)
        return cv2.blendLinear(body, background, alpha, 1 - alpha)

    def render(self, frame, background, mask, t):
        out = self.composite(frame, background, mask, t)
        self.draw(out, t)
        return out


class Crows(Effect):
    """The body blackens in patches and each patch takes off as a crow."""

    DURATION, DISSOLVE, COUNT = 2.8, 1.3, 130
    TINT = (14, 9, 10)

    # Local axes: x = along the body (beak at +x), y = out along the wing.
    BODY = np.array([(1.00, 0.00), (0.72, 0.09), (0.58, 0.15), (0.40, 0.14), (0.10, 0.20),
                     (-0.35, 0.15), (-0.60, 0.10), (-1.05, 0.24), (-1.12, 0.08), (-1.06, 0.0)])
    BODY = np.concatenate([BODY, BODY[-2:0:-1] * (1, -1)])
    WING = np.array([(0.36, 0.08), (0.52, 0.55), (0.40, 1.05), (0.12, 1.62), (-0.10, 1.78),
                     (-0.08, 1.52), (-0.36, 1.58), (-0.24, 1.26), (-0.55, 1.26), (-0.36, 0.95),
                     (-0.62, 0.86), (-0.42, 0.56), (-0.48, 0.10)])

    def _setup(self):
        rng, n = self.rng, self.COUNT
        away = self.origin - self.center
        angle = np.arctan2(away[:, 1] - 0.25 * self.h, away[:, 0]) + rng.normal(0, 0.55, n)
        self.dir = np.stack([np.cos(angle), np.sin(angle)], 1)
        self.speed = rng.uniform(0.5, 0.95, n) * self.w
        self.size = self.h * rng.uniform(0.022, 0.05, n)
        self.grow = rng.uniform(0.1, 1.1, n)  # some fly towards the camera
        self.flap_rate = rng.uniform(15, 24, n)
        self.phase = rng.uniform(0, 2 * np.pi, n)
        self.sway = rng.uniform(-0.05, 0.05, n) * self.w
        sheen = rng.uniform(0, 1, n)[:, None]
        self.colors = np.array([(12, 9, 9)]) + sheen * np.array([(26, 14, 13)])
        self.order = np.argsort(self.size * (1 + self.grow))

    def draw(self, img, t):
        ending = 1 - smoothstep((t - self.DURATION + 0.25) / 0.25)
        for i in self.order:
            dt = t - self.launch[i] + 0.12
            if dt <= 0:
                continue
            d, side = self.dir[i], np.array([-self.dir[i][1], self.dir[i][0]])
            dist = self.speed[i] * (0.25 * dt + 0.8 * dt * dt)
            pos = self.origin[i] + d * dist + side * self.sway[i] * np.sin(3 * dt)
            size = self.size[i] * smoothstep(dt / 0.22) * (1 + self.grow[i] * dt) * ending
            reach = 2.2 * size
            if size < 0.7 or not (-reach < pos[0] < self.w + reach
                                  and -reach < pos[1] < self.h + reach):
                continue
            flap = 0.25 + 0.95 * np.sin(self.flap_rate[i] * dt + self.phase[i])
            self._crow(img, pos, d, side, size, flap, self.colors[i])

    def _crow(self, img, pos, d, side, size, flap, color):
        color = tuple(float(c) for c in color)
        lighter = tuple(c * 1.5 + 5 for c in color)
        for sign, shade in ((1, color), (-1, lighter)):
            x, y = self.WING[:, :1], self.WING[:, 1:]
            wing = x * d + sign * y * np.cos(flap) * side
            wing = wing + y * np.sin(flap) * np.array([0.0, -0.9])
            _fill(img, pos + wing * size, shade)
        _fill(img, pos + (self.BODY[:, :1] * d + self.BODY[:, 1:] * side) * size, color)


class Leaves(Effect):
    """A whirlwind climbs from the floor and carries the body off as leaves."""

    DURATION, DISSOLVE, COUNT = 3.0, 1.6, 240
    TINT = (38, 96, 62)

    _x = np.linspace(-1, 1, 9)
    _half = 0.42 * (1 - _x ** 2) ** 0.8 * (1 - 0.25 * _x)
    BLADE = np.concatenate([np.stack([_x, _half], 1), np.stack([_x, -_half], 1)[::-1]])
    PALETTE = np.array([(52, 128, 74), (44, 160, 112), (60, 104, 48),
                        (40, 176, 196), (36, 120, 214), (40, 72, 182)], float)  # BGR

    def _order(self, noise):
        height = np.linspace(1, 0, noise.shape[0], dtype=np.float32)[:, None]
        return _spread_evenly(0.45 * noise + height)  # feet first, head last

    def _setup(self):
        rng, n = self.rng, self.COUNT
        self.phase = rng.uniform(0, 2 * np.pi, n)
        self.radius = rng.uniform(0.10, 0.34, n) * self.w
        self.spin = rng.uniform(5.0, 7.5, n)
        self.rise = rng.uniform(0.35, 0.8, n) * self.h
        self.size = rng.uniform(0.014, 0.032, n) * self.h
        self.tumble = rng.uniform(4, 10, n)
        self.turn = rng.uniform(-6, 6, n)
        self.colors = self.PALETTE[rng.integers(0, len(self.PALETTE), n)]

    def draw(self, img, t):
        dt = t - self.launch + 0.15
        orbit = self.phase + self.spin * dt
        depth = np.sin(orbit)  # +1 = near the camera
        radius = self.radius * (0.7 + 0.5 * dt)
        whirl = np.stack([
            self.center[0] + radius * np.cos(orbit),
            self.origin[:, 1] - self.rise * dt * dt * 0.8 + radius * 0.28 * depth], 1)
        pull = smoothstep(dt / 0.55)[:, None]
        pos = self.origin * (1 - pull) + whirl * pull
        # Shrink away towards the end so nothing pops out of existence.
        ending = 1 - smoothstep((t - self.DURATION + 0.8) / 0.75)
        size = self.size * smoothstep(dt / 0.2) * (1 + 0.45 * depth) * ending

        for i in np.argsort(depth):
            if dt[i] <= 0 or size[i] < 0.7:
                continue
            a = self.phase[i] + self.turn[i] * dt[i]
            along = np.array([np.cos(a), np.sin(a)])
            across = np.array([-along[1], along[0]]) * np.cos(self.tumble[i] * dt[i])
            shade = 0.8 + 0.25 * depth[i]
            color = tuple(np.clip(self.colors[i] * shade, 0, 255).tolist())
            vein = tuple(np.clip(self.colors[i] * shade * 0.6, 0, 255).tolist())
            blade = pos[i] + (self.BLADE[:, :1] * along + self.BLADE[:, 1:] * across) * size[i]
            _fill(img, blade, color)
            ends = [pos[i] - along * size[i] * 1.35, pos[i] + along * size[i] * 0.8]
            ends = [tuple(np.round(e * 16).astype(int).tolist()) for e in ends]
            cv2.line(img, *ends, vein, 1, cv2.LINE_AA, FIXED_POINT)
