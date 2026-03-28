# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Applications

**Install dependencies:**
```bash
pip install mediapipe opencv-python pygame numpy
```

**Run Air Piano:**
```bash
cd air_piano && python main.py
```

**Run Air Web (two-hand visualization):**
```bash
cd air_web && python main.py
```

The MediaPipe hand landmark model (`hand_landmarker.task`, ~5MB) is auto-downloaded via curl on first run if missing.

**Controls:** Q or ESC to quit; fingertips trigger piano keys.

## Architecture

Two standalone Python apps sharing the same patterns:

### `air_piano/` — Virtual Piano
Real-time webcam → MediaPipe hand detection → fingertip collision with piano key overlay → pygame audio synthesis.

- **`main.py`** — capture/flip/detect/render loop
- **`tracker.py`** — `HandTracker` wrapping MediaPipe HandLandmarker (single hand, 21 landmarks); exposes fingertip positions, gesture detection (pinch, grab, finger states)
- **`piano.py`** — `Piano` class: key layout calculation, sound synthesis (harmonic series + exponential decay envelope via NumPy/pygame), collision detection, overlay rendering
- **`canvas.py`** — `Canvas` class for air-writing (stroke management, smoothing, undo); not yet wired into main loop

### `air_web/` — Two-Hand Web Visualization
Same webcam loop but tracks both hands and draws color-coded lines between all cross-hand landmark pairs (distance → hue).

- **`tracker.py`** — Extended `HandTracker` for up to 2 hands; `get_all_landmarks()` returns per-hand landmark lists
- **`main.py`** — web line rendering with animated hue cycling

### Data Flow
```
Webcam → flip (mirror) → BGR→RGB → MediaPipe → landmarks
  → fingertip (x,y) pairs → Piano.check_touch() → sound play
  → Piano.draw() overlay → cv2.imshow()
```

### Key Constants (hardcoded in `piano.py`)
- `start_octave = 4`, `num_octaves = 2` → C4–B5, 24 keys total
- `num_channels = 32` concurrent notes
- Sound: 44100 Hz, 16-bit PCM, 1.8s decay envelope

### MediaPipe Landmark Indices
Fingertips are landmarks 4 (thumb), 8 (index), 12 (middle), 16 (ring), 20 (pinky).
