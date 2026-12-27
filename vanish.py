"""Vanish on video calls with hand signs. Run `python vanish.py --help`."""
import argparse
import hashlib
import http.client
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

import signs
from effects import Crows, Leaves

HERE = Path(__file__).resolve().parent
BACKGROUND_FILE = HERE / "background.png"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {  # name: (path on Google's model server, sha256)
    "hand_landmarker.task": (
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"),
    "selfie_segmenter.tflite": (
        "image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
        "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b"),
}

VISIBLE, VANISHING, HIDDEN, APPEARING = "visible", "vanishing", "hidden", "appearing"
SIGN_EFFECTS = {signs.SEAL: Crows, signs.FOX: Leaves}
WINDOW = "Vanish preview"


# ---------------------------------------------------------------- MediaPipe

def load_model(name):
    path = HERE / "models" / name
    remote, digest = MODELS[name]
    if path.exists():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == digest:
            return data
    print(f"Downloading {name} (first run only)...")
    try:
        with urllib.request.urlopen(MODEL_URL + remote, timeout=60) as response:
            data = response.read()
    except (OSError, http.client.HTTPException) as error:
        sys.exit(f"Could not download {name}. Check your internet connection and start "
                 f"Vanish again.\n({error})")
    if hashlib.sha256(data).hexdigest() != digest:
        sys.exit(f"{name} did not download correctly. Please try again.")
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    return data


class Vision:
    """MediaPipe Hands and selfie segmentation (Tasks API)."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        # Models are passed as bytes because paths with non-English characters
        # (common in Windows user names) can fail to open.
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=load_model("hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.6))
        self.segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=load_model("selfie_segmenter.tflite")),
            running_mode=vision.RunningMode.IMAGE, output_confidence_masks=True))
        self.last_ms = 0
        self.seen = []  # one line per hand, for the debug view

    def close(self):
        self.hands.close()
        self.segmenter.close()

    def _image(self, frame):
        h, w = frame.shape[:2]
        if w > 640:
            frame = cv2.resize(frame, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)

    def find_sign(self, frame, now):
        """The sign being made in this frame by either hand, or None."""
        self.last_ms = max(self.last_ms + 1, int(now * 1000))  # must always increase
        result = self.hands.detect_for_video(self._image(frame), self.last_ms)
        h, w = frame.shape[:2]
        found, self.seen = [], []
        for world, image in zip(result.hand_world_landmarks, result.hand_landmarks):
            world = [(p.x, p.y, p.z) for p in world]
            found.append(signs.classify(world, [(p.x * w, p.y * h) for p in image]))
            self.seen.append(signs.describe(world, found[-1]))
        return next((sign for sign in found if sign), None)

    def person_mask(self, frame):
        """HxW float32, 1 where a person is and 0 elsewhere."""
        result = self.segmenter.segment(self._image(frame))
        mask = np.squeeze(result.confidence_masks[-1].numpy_view()).astype(np.float32)
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        return np.clip((mask - 0.25) / 0.5, 0, 1)  # firm up the soft edge


# ---------------------------------------------------------------- the app

class Vanisher:
    """Turns webcam frames into output frames. No windows or devices here."""

    COUNTDOWN = 5.0      # seconds to leave the frame
    CAPTURE_FRAMES = 20  # merged to remove camera noise
    HOLD = {signs.SEAL: 0.6, signs.FOX: 0.6, signs.PALM: 0.8}

    def __init__(self, vision, background=None):
        self.vision = vision
        self.background = background
        self.state = VISIBLE
        self.effect = None
        self.effect_class = Crows
        self.started = 0.0
        self.mask = None
        self.gain = np.ones(3)
        self.trigger = signs.HoldTrigger()
        self.capture_at = None
        self.shots = []
        self.message, self.message_until = "", 0.0
        self.new_background = False  # set when there is one to save

    # --- commands, from signs or keys

    def say(self, text, now, seconds=4):
        self.message, self.message_until = text, now + seconds

    def start_capture(self, now):
        if self.state == VISIBLE:
            self.capture_at, self.shots = now + self.COUNTDOWN, []
        else:
            self.say("Reappear first (R), then press B", now)

    def vanish(self, effect_class, frame, now):
        if self.state != VISIBLE or self.capture_at is not None:
            return
        if self.background is None:
            self.say("No empty-room picture yet: press B first", now)
            return
        self._begin(VANISHING, effect_class, frame, now)

    def reappear(self, frame, now):
        if self.state == HIDDEN:
            self._begin(APPEARING, self.effect_class, frame, now)

    def _begin(self, state, effect_class, frame, now):
        self.mask = self.vision.person_mask(frame)
        if state == VANISHING:
            self.gain = self._match_light(frame)
        self.effect_class = effect_class
        self.effect = effect_class(self.mask)
        self.state, self.started = state, now

    # --- per-frame work

    def _match_light(self, frame):
        """Per-channel gain that makes the stored room as bright as it is now."""
        room = self.mask[::8, ::8] < 0.05
        if room.mean() < 0.05:
            return self.gain
        now = np.median(frame[::8, ::8][room], axis=0)
        stored = np.median(self.background[::8, ::8][room], axis=0)
        return np.clip((now + 4) / (stored + 4), 0.6, 1.6)

    def _room(self):
        ramp = np.arange(256)[:, None] * self.gain
        table = np.clip(np.round(ramp), 0, 255).astype(np.uint8).reshape(256, 1, 3)
        return cv2.LUT(self.background, table)

    def _look_for_sign(self, frame, now):
        sign = self.vision.find_sign(frame, now)
        # A raised palm means nothing while visible, nor the others while hidden.
        wanted = (signs.SEAL, signs.FOX) if self.state == VISIBLE else (signs.PALM,)
        sign = sign if sign in wanted else None
        self.trigger.hold = self.HOLD.get(sign or self.trigger.sign, 0.6)
        fired = self.trigger.update(sign, now)
        if fired == signs.PALM:
            self.reappear(frame, now)
        elif fired:
            self.vanish(SIGN_EFFECTS[fired], frame, now)

    def _capture(self, frame, now):
        if now < self.capture_at:
            return
        self.shots.append(frame.copy())
        if len(self.shots) < self.CAPTURE_FRAMES:
            return
        picture = np.median(np.stack(self.shots), axis=0).astype(np.uint8)
        self.capture_at, self.shots = None, []
        occupied = (self.vision.person_mask(picture) > 0.5).mean() > 0.03
        if occupied and self.background is not None:
            self.say("Someone is in view. Old picture kept. B = retake", now, 10)
            return
        self.background = picture
        self.new_background = True
        if occupied:
            self.say("Saved, but someone seems to be in the picture. B = retake", now, 10)
        else:
            self.say("Empty room saved. You can vanish now", now)

    def process(self, frame, now):
        if self.capture_at is not None:
            self._capture(frame, now)
        elif self.state in (VISIBLE, HIDDEN):
            self._look_for_sign(frame, now)

        if self.state == VISIBLE:
            return frame
        if self.state == HIDDEN:
            # Only the stored picture is sent, so no part of you can leak in.
            return self._room()

        mask = self.vision.person_mask(frame)
        self.mask = cv2.addWeighted(self.mask, 0.4, mask, 0.6, 0)  # less flicker
        elapsed = now - self.started
        duration = self.effect.DURATION
        if self.state == APPEARING:
            self.gain = self.gain + 0.08 * (self._match_light(frame) - self.gain)
        if elapsed >= duration:
            self.state = HIDDEN if self.state == VANISHING else VISIBLE
            self.effect = None
            return self._room() if self.state == HIDDEN else frame
        t = elapsed if self.state == VANISHING else duration - elapsed
        return self.effect.render(frame, self._room(), self.mask, t)


# ---------------------------------------------------------------- devices and UI

def load_background(size):
    if not BACKGROUND_FILE.exists():
        return None
    image = cv2.imdecode(np.fromfile(BACKGROUND_FILE, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[1::-1] != size:
        print("The saved empty-room picture does not fit this camera. Press B to retake it.")
        return None
    return image


def save_background(image):
    BACKGROUND_FILE.write_bytes(cv2.imencode(".png", image)[1].tobytes())


def open_camera(index, width, height, fps):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    # Most USB webcams only reach 30 fps at 720p with MJPG.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    for _ in range(30):  # some cameras need a moment before the first frame
        ok, frame = cap.read()
        if ok:
            return cap, frame
        time.sleep(0.1)
    cap.release()
    sys.exit(f"Could not read from camera {index}. Close other apps that use the webcam, "
             "or try --camera 1.")


def open_virtual_camera(width, height, fps):
    import pyvirtualcam
    try:
        return pyvirtualcam.Camera(width, height, fps, fmt=pyvirtualcam.PixelFormat.BGR)
    except RuntimeError as error:
        sys.exit(f"Could not start the virtual camera: {error}\n"
                 "Install OBS Studio, close it, and make sure its own virtual camera is "
                 "stopped.\nTo try the effects without it, add --no-virtual-cam.")


def preview(app, output, now, fps, show_help, debug=False):
    """Mirrored copy of the output with status text. Never sent to the call."""
    view = cv2.flip(output, 1)
    h, w = view.shape[:2]
    scale = h / 720

    def text(line, x, y, size=0.7, color=(255, 255, 255)):
        at = (int(x * scale), int(y * scale))
        thick = max(1, round(2 * scale))
        cv2.putText(view, line, at, cv2.FONT_HERSHEY_SIMPLEX, size * scale, (0, 0, 0),
                    thick * 3, cv2.LINE_AA)
        cv2.putText(view, line, at, cv2.FONT_HERSHEY_SIMPLEX, size * scale, color,
                    thick, cv2.LINE_AA)

    if show_help:
        text(f"{app.state.upper()}  {fps:.0f} fps", 20, 36)
        text("1 crows   2 leaves   R reappear   B empty room   H text   D debug   Q quit", 20, 700, 0.6)
        if app.background is None and app.capture_at is None:
            text("Press B, then step out of the frame", 20, 76, 0.8, (80, 200, 255))
    if app.capture_at is not None:
        left = max(0, int(np.ceil(app.capture_at - now)))
        text(f"Leave the frame: {left}" if left else "Hold on, taking the picture...",
             20, 380, 1.6, (80, 200, 255))
    elif now < app.message_until:
        text(app.message, 20, 116, 0.8, (80, 200, 255))
    if debug:
        for n, line in enumerate(app.vision.seen or ["no hand seen"]):
            text(line, 20, 620 + 32 * n, 0.6, (120, 255, 120))
    held = app.trigger.progress(now)
    if held and app.state in (VISIBLE, HIDDEN):
        cv2.rectangle(view, (0, 0), (int(w * held), max(4, h // 90)), (80, 200, 255), -1)
    return view


def parse_args():
    parser = argparse.ArgumentParser(description="Vanish on video calls with hand signs.")
    parser.add_argument("--camera", type=int, default=0, help="webcam number (default 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-virtual-cam", action="store_true",
                        help="preview window only, OBS not needed")
    return parser.parse_args()


def main():
    args = parse_args()
    vision = Vision()
    try:
        cap, frame = open_camera(args.camera, args.width, args.height, args.fps)
    except SystemExit:
        vision.close()
        raise
    height, width = frame.shape[:2]  # what the camera really gave us
    app = Vanisher(vision, load_background((width, height)))
    virtual = None
    try:
        if not args.no_virtual_cam:
            virtual = open_virtual_camera(width, height, args.fps)
            print(f"Sending to '{virtual.device}'. Pick it as the camera in your call app.")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960, round(960 * height / width))
        run(app, cap, virtual)
    finally:
        cap.release()
        vision.close()
        if virtual:
            virtual.close()
        cv2.destroyAllWindows()


def run(app, cap, virtual):
    show_help, debug = True, False
    fps, last, failures = 30.0, time.monotonic(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            failures += 1
            if failures > 50:
                sys.exit("The webcam stopped sending pictures.")
            time.sleep(0.05)
            continue
        failures = 0
        now = time.monotonic()
        fps, last = 0.95 * fps + 0.05 / max(now - last, 1e-3), now

        output = app.process(frame, now)
        if virtual:
            virtual.send(output)
        if app.new_background:
            save_background(app.background)
            app.new_background = False
        cv2.imshow(WINDOW, preview(app, output, now, fps, show_help, debug))

        key = cv2.waitKey(1) & 0xFF
        key = chr(key).lower() if key < 128 else ""
        if key in ("q", "\x1b") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return
        if key == "1":
            app.vanish(Crows, frame, now)
        elif key == "2":
            app.vanish(Leaves, frame, now)
        elif key in ("r", "3"):
            app.reappear(frame, now)
        elif key == "b":
            app.start_capture(now)
        elif key == "h":
            show_help = not show_help
        elif key == "d":
            debug = not debug


if __name__ == "__main__":
    main()
