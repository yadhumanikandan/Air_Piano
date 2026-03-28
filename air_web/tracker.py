import os
import subprocess

import cv2
import mediapipe as mp

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmark model (~5 MB) …")
        subprocess.run(["curl", "-L", "-o", MODEL_PATH, MODEL_URL], check=True)
        print("Model ready.")


class HandTracker:
    def __init__(self, num_hands=2, detection_confidence=0.7, tracking_confidence=0.7):
        _ensure_model()

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process(self, rgb_frame):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        return self._landmarker.detect(mp_image)

    def get_all_landmarks(self, result, frame_shape):
        """Return a list of landmark lists — one per detected hand (up to num_hands)."""
        if not result.hand_landmarks:
            return []
        h, w = frame_shape[:2]
        hands = []
        for hand in result.hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
            hands.append(pts)
        return hands

    def draw_hand(self, frame, landmarks, color):
        """Draw skeleton for a single hand given its landmark list."""
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, landmarks[a], landmarks[b], color, 2, cv2.LINE_AA)
        for pt in landmarks:
            cv2.circle(frame, pt, 5, (255, 255, 255), -1)
            cv2.circle(frame, pt, 5, color, 1)

    def __del__(self):
        if hasattr(self, "_landmarker"):
            self._landmarker.close()
