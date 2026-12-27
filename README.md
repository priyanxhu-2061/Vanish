# Vanish

Make a hand sign on a video call and disappear. Your webcam goes in, the effect
is added, and the result comes out as a virtual webcam that Google Meet, Zoom
and Discord can use.

| Sign (hold it for about half a second) | What happens |
| --- | --- |
| **Seal**: index and middle finger up and pressed together, other fingers folded | You break into a burst of black crows |
| **Fox**: index finger and pinky up, middle and ring finger bent down to the thumb | A whirlwind of leaves climbs up and carries you off |
| **Open palm**: all fingers up, thumb out | The last effect plays backwards and you return |

Hold your hand upright, facing the camera, with all fingers in view. One hand is
enough. A peace sign, with the fingers spread, does not trigger anything.

**Your microphone is not affected.** People can still hear you after you vanish.

## Windows setup

You need Windows 10 or 11 (64-bit Intel or AMD) and a webcam.

1. **Install Python 3.12** from [python.org](https://www.python.org/downloads/windows/).
   Tick **Add python.exe to PATH** in the installer.
2. **Install [OBS Studio](https://obsproject.com/download).** It provides the
   virtual webcam. Open it once, then close it. It does not need to be running.
3. **Get this project**: on GitHub choose **Code > Download ZIP** and extract it,
   or use `git clone`.
4. **Open PowerShell in the project folder** (in File Explorer, type `powershell`
   in the address bar and press Enter), then run:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   .venv\Scripts\python vanish.py
   ```

The first start downloads two small MediaPipe models (about 8 MB). After that,
only the last command is needed.

## First use

1. Put the webcam where it will stay.
2. Click the preview window, press **B** and leave the frame within 5 seconds.
   Wait about a second more for the picture of your empty room.
3. Come back and press **1** and **R** to test, then try the signs.
4. In your call app, choose **OBS Virtual Camera**:
   - **Google Meet**: Settings > Video > Camera
   - **Zoom**: Settings > Video > Camera
   - **Discord**: User Settings > Voice & Video > Camera

Start Vanish before the call app. If the camera is missing from the list, restart
the call app or browser. Turn off the call app's own background blur or
replacement, because it can cut out the crows and leaves.

Press **B** again whenever the camera, furniture or lighting changes. The picture
is saved as `background.png` on your computer and reused next time.

## Keyboard shortcuts

Click the preview window first. The keys only work there.

| Key | Action |
| --- | --- |
| `1` | Vanish into crows |
| `2` | Vanish into leaves |
| `R` or `3` | Reappear |
| `B` | Take the empty-room picture |
| `H` | Hide or show the preview text |
| `D` | Show which fingers the detector sees |
| `Q` or `Esc` | Quit |

The preview is mirrored and has text on it. The call gets the plain, unmirrored
picture without text.

## Options

```powershell
.venv\Scripts\python vanish.py --no-virtual-cam          # try it without OBS
.venv\Scripts\python vanish.py --camera 1                # use another webcam
.venv\Scripts\python vanish.py --width 640 --height 480  # for slower computers
```

## Troubleshooting

- **"Could not read from camera"**: another app is using the webcam. Close it, or
  select OBS Virtual Camera there so that only Vanish uses the real one. Also try
  `--camera 1`.
- **"Could not start the virtual camera"**: check that OBS is installed and that
  **Stop Virtual Camera** was pressed in OBS.
- **The preview shows a placeholder or black picture**: camera 0 may be the
  virtual camera itself. Try `--camera 1`.
- **A sign is not recognised**: press `D` and look at the finger states while you
  make it. Better light and showing your whole hand help most. The cutoffs are in
  `signs.py`.
- **"Old picture kept", but nobody is there**: something in the room, such
  as a coat on a chair, looks like a person. Move it, or close Vanish, delete
  `background.png` and press `B` again after restarting.
- **The room jumps slightly when you vanish**: the camera moved. Press `B` again.

## How it works

- `signs.py` turns MediaPipe's 21 hand landmarks into a sign, and requires the
  sign to be held.
- `effects.py` draws both effects. The crows and leaves are original shapes built
  from short point lists in that file.
- `vanish.py` runs the webcam, MediaPipe, the preview and the virtual camera.

While you are hidden, only the stored picture of the room is sent, so a detection
mistake cannot reveal you. The other side of that is that the room looks frozen:
people or pets walking through it do not show up either.

Run the tests with `python -m pip install pytest` and `python -m pytest`.

## Contributors

- [@priyanxhu-2061](https://github.com/priyanxhu-2061): idea and author
- Claude (Anthropic): implementation
