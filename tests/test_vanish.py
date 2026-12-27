"""Run with: python -m pytest   (no webcam, OBS or model download needed)"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signs  # noqa: E402
import vanish  # noqa: E402
from effects import Crows, Leaves  # noqa: E402


# --- signs

def hand(up, spread=0.0, thumb_out=False, rotate=0.0, fold="curl"):
    """Build a right hand in metres. `up` lists the raised fingers (0=index)."""
    p = np.zeros((21, 3))
    p[1:5] = [(-.02, -.02, 0), (-.035, -.04, 0), (-.03, -.06, 0), (-.01, -.07, -.02)]
    if thumb_out:
        p[2:5] = [(-.045, -.045, 0), (-.065, -.065, 0), (-.085, -.08, 0)]
    for f in range(4):
        base = np.array([-.027 + .018 * f, -.09, 0])
        lean = spread * (f - 1.5)
        straight = np.array([np.sin(lean), -np.cos(lean), 0])
        if f in up:
            steps = [straight * .035, straight * .06, straight * .08]
        elif fold == "curl":
            steps = [(0, -.02, -.03), (0, .005, -.035), (0, .02, -.02)]
        else:  # straight finger bent forward at the knuckle, as in the fox snout
            steps = [(0, -.015, -.032), (0, -.024, -.055), (0, -.03, -.073)]
        p[5 + 4 * f] = base
        p[6 + 4 * f:9 + 4 * f] = base + np.array(steps)
    c, s = np.cos(rotate), np.sin(rotate)
    p = p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return p, p[:, :2] * 2000 + 500


@pytest.mark.parametrize("args, expected", [
    (dict(up=[0, 1]), signs.SEAL),
    (dict(up=[0, 1], rotate=0.4), signs.SEAL),
    (dict(up=[0, 1], spread=0.45), None),                 # peace sign
    (dict(up=[0, 3]), signs.FOX),
    (dict(up=[0, 3], spread=0.1, fold="snout"), signs.FOX),
    (dict(up=[0, 1, 2, 3], spread=0.12, thumb_out=True), signs.PALM),
    (dict(up=[0, 1, 2, 3], thumb_out=True, rotate=1.5), None),  # sideways
    (dict(up=[0]), None),                                 # pointing
    (dict(up=[]), None),                                  # fist
    (dict(up=[0, 1, 2]), None),
])
def test_classify(args, expected):
    assert signs.classify(*hand(**args)) == expected


def test_hold_trigger_fires_once_per_hold():
    trigger = signs.HoldTrigger(hold=0.6, gap=0.2)
    fired = [trigger.update(signs.SEAL, i / 30) for i in range(60)]
    assert [f for f in fired if f] == [signs.SEAL]
    assert 0.55 < fired.index(signs.SEAL) / 30 < 0.7
    for i in range(60, 75):
        trigger.update(None, i / 30)
    assert signs.SEAL in [trigger.update(signs.SEAL, i / 30) for i in range(75, 100)]


def test_hold_trigger_forgives_dropouts_but_not_brief_signs():
    trigger = signs.HoldTrigger(hold=0.6, gap=0.2)
    flicker = [trigger.update(None if i % 5 == 0 else signs.FOX, i / 30) for i in range(1, 30)]
    assert signs.FOX in flicker
    trigger = signs.HoldTrigger(hold=0.6, gap=0.2)
    assert not any(trigger.update(signs.FOX if i < 10 else None, i / 30) for i in range(60))


# --- effects and the state machine

H, W = 180, 320
ROOM = np.full((H, W, 3), (90, 120, 150), np.uint8)
LIVE = ROOM.copy()
LIVE[40:, 110:210] = (20, 30, 240)
MASK = np.zeros((H, W), np.float32)
MASK[40:, 110:210] = 1


class FakeVision:
    sign = None
    seen = []

    def find_sign(self, frame, now):
        return self.sign

    def person_mask(self, frame):
        return (np.abs(frame.astype(int) - ROOM).max(axis=2) > 60).astype(np.float32)


@pytest.mark.parametrize("effect_class", [Crows, Leaves])
def test_effect_starts_live_and_ends_empty(effect_class):
    effect = effect_class(MASK, np.random.default_rng(1))
    assert np.abs(effect.render(LIVE, ROOM, MASK, 0).astype(int) - LIVE).max() <= 1
    assert np.array_equal(effect.composite(LIVE, ROOM, MASK, effect.DISSOLVE), ROOM)
    middle = effect.render(LIVE, ROOM, MASK, 0.8)
    assert not np.array_equal(middle, effect.composite(LIVE, ROOM, MASK, 0.8))
    assert np.array_equal(effect.render(LIVE, ROOM, MASK, effect.DURATION), ROOM)


def test_effect_with_nobody_in_frame():
    for effect_class in (Crows, Leaves):
        empty = np.zeros_like(MASK)
        assert effect_class(empty).render(ROOM, ROOM, empty, 0.8).shape == ROOM.shape


class Clock:
    def __init__(self, app):
        self.app, self.now = app, 0.0

    def run(self, seconds, frame=LIVE):
        for _ in range(round(seconds * 30)):
            self.now += 1 / 30
            out = self.app.process(frame, self.now)
        return out


@pytest.mark.parametrize("sign, effect_class", [(signs.SEAL, Crows), (signs.FOX, Leaves)])
def test_sign_vanish_and_reappear(sign, effect_class):
    vision = FakeVision()
    app = vanish.Vanisher(vision, ROOM)
    clock = Clock(app)
    vision.sign = signs.PALM
    clock.run(2)
    assert app.state == vanish.VISIBLE  # a palm does nothing while visible

    vision.sign = sign
    clock.run(1)
    assert app.state == vanish.VANISHING and app.effect_class is effect_class
    assert np.array_equal(clock.run(4), ROOM)
    assert app.state == vanish.HIDDEN  # still holding the sign changes nothing

    vision.sign = None
    clock.run(1)
    vision.sign = signs.PALM
    clock.run(1.2)
    assert app.state == vanish.APPEARING
    assert np.array_equal(clock.run(4), LIVE)
    assert app.state == vanish.VISIBLE


def test_hidden_output_never_contains_the_live_frame():
    app = vanish.Vanisher(FakeVision(), ROOM)
    clock = Clock(app)
    app.vanish(Crows, LIVE, 0)
    clock.run(4)
    noise = np.random.default_rng(0).integers(0, 256, LIVE.shape, dtype=np.uint8)
    assert np.array_equal(clock.run(0.1, noise), ROOM)


def test_no_vanish_without_background():
    app = vanish.Vanisher(FakeVision())
    app.vanish(Crows, LIVE, 0)
    assert app.state == vanish.VISIBLE and "press B" in app.message


@pytest.mark.parametrize("frame, message", [(ROOM, "Empty room saved"), (LIVE, "someone")])
def test_background_capture(frame, message):
    app = vanish.Vanisher(FakeVision())
    clock = Clock(app)
    app.start_capture(0)
    clock.run(4.5, LIVE)
    assert app.background is None
    clock.now = 5.0
    clock.run(1, frame)
    assert app.new_background and np.array_equal(app.background, frame)
    assert message in app.message


def test_stored_room_follows_a_lighting_change():
    app = vanish.Vanisher(FakeVision(), ROOM)
    app.vision.person_mask = lambda frame: MASK
    brighter = np.clip(LIVE * 1.2, 0, 255).astype(np.uint8)
    app.vanish(Crows, brighter, 0)
    out = Clock(app).run(4, brighter)
    assert np.abs(out[0, 0].astype(int) - brighter[0, 0]).max() <= 4


def test_background_file_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(vanish, "BACKGROUND_FILE", tmp_path / "привет.png")
    assert vanish.load_background((W, H)) is None
    vanish.save_background(LIVE)
    assert np.array_equal(vanish.load_background((W, H)), LIVE)
    assert vanish.load_background((640, 480)) is None


def test_someone_in_view_does_not_replace_a_good_background():
    app = vanish.Vanisher(FakeVision(), ROOM)
    app.start_capture(0)
    Clock(app).run(7, LIVE)
    assert np.array_equal(app.background, ROOM) and not app.new_background
    assert "kept" in app.message
    assert app.capture_at is None  # and B works again


def test_capture_while_hidden_explains_what_to_do():
    app = vanish.Vanisher(FakeVision(), ROOM)
    app.vanish(Crows, LIVE, 0)
    Clock(app).run(4)
    app.start_capture(4)
    assert app.state == vanish.HIDDEN and app.capture_at is None
    assert "Reappear first" in app.message


@pytest.mark.parametrize("problem, message", [
    (OSError("no route"), "internet connection"), (b"damaged", "try again")])
def test_failed_model_download_is_explained(tmp_path, monkeypatch, problem, message):
    def urlopen(*args, **kwargs):
        if isinstance(problem, Exception):
            raise problem
        return io.BytesIO(problem)
    monkeypatch.setattr(vanish, "HERE", tmp_path)
    monkeypatch.setattr(vanish.urllib.request, "urlopen", urlopen)
    with pytest.raises(SystemExit, match=message):
        vanish.load_model("hand_landmarker.task")
    assert not (tmp_path / "models").exists()
