# Air Writing — Hand Tracking Project Plan

## Goal
Build a Python app that uses the Mac webcam to track hand/finger movements via MediaPipe and lets the user "write" in the air on a live video overlay. Keep it simple and working first.

---

## Stack
- **Python 3.10+**
- **OpenCV** — camera feed + drawing on frames
- **MediaPipe** — real-time hand landmark detection

```bash
pip install mediapipe opencv-python
```

---

## Project Structure

```
air_writing/
├── main.py          # Entry point
├── tracker.py       # Hand landmark detection logic
├── canvas.py        # Drawing / trail logic
└── README.md
```

---

## Phase 1 — Camera + Hand Detection

**Goal:** Get the webcam feed running and detect hand landmarks in real time.

- Open webcam using `cv2.VideoCapture(0)`
- Pass each frame through `mediapipe.solutions.hands`
- Draw the 21 hand landmarks on screen so you can confirm detection is working
- Print the index fingertip coordinates (landmark 8) to the console
- Show the live video in a window; press `Q` to quit

**Done when:** You can see your hand landmarks drawn on the video feed in real time.

---

## Phase 2 — Writing Mode with Gesture Trigger

**Goal:** Only draw when the user makes a deliberate "pen down" gesture.

- **Trigger:** Pinch — index fingertip (landmark 8) and thumb tip (landmark 4) come within a certain pixel distance (e.g. < 40px)
- When pinching → writing mode ON → track fingertip trail
- When not pinching → writing mode OFF → no trail added
- Draw a small circle indicator on screen showing current mode (red = off, green = on)

**Done when:** Moving your hand freely does nothing; pinching starts drawing a trail.

---

## Phase 3 — Trail Drawing on Canvas

**Goal:** Draw a smooth, persistent trail on a transparent overlay on top of the video.

- Maintain a list of (x, y) points collected while writing mode is ON
- Draw lines between consecutive points using `cv2.polylines` or `cv2.line`
- Apply a simple moving average (last 5 points) to smooth out jitter
- When writing mode turns OFF, end the current stroke (start a new list next time)
- Overlay the canvas on the video frame using `cv2.addWeighted`

**Configurable:**
- Trail color (default: white)
- Trail thickness (default: 4px)

**Done when:** You can write letters in the air and they appear smoothly on screen.

---

## Phase 4 — Clear & Undo

**Goal:** Give the user basic controls.

- Press `C` key → clear entire canvas
- Press `Z` key → undo last stroke (remove last completed stroke)
- Display key hints as text overlay in the corner of the screen

**Done when:** You can clear the screen and undo a stroke with keyboard shortcuts.

---

## Phase 5 — Save Screenshot

**Goal:** Let the user save what they wrote.

- Press `S` key → save the current frame (video + drawing overlay) as a PNG
- Save to a `screenshots/` folder with a timestamp filename e.g. `writing_2026-03-28_14-30.png`

**Done when:** Pressing S saves the image to disk.

---

## Known Challenges to Handle

**Jitter** — Raw landmark coords are noisy. Use a rolling average of the last 5 positions before appending to the trail.

**Pinch sensitivity** — The threshold distance for pinch detection needs to be relative to hand size (hands closer to camera appear larger). Normalize against the wrist-to-middle-finger distance.

**Lighting** — MediaPipe works best in decent light. Note this in the README.

**Mirroring** — Webcam frames should be flipped horizontally (`cv2.flip`) so it feels like a mirror, making writing more natural.

---

## What's Out of Scope (for now)
- OCR / character recognition (converting air writing to actual text)
- Multi-hand support
- Any GUI beyond the OpenCV window

---

## How to Run

```bash
cd air_writing
python main.py
```

Controls shown on screen. Press `Q` to quit.
