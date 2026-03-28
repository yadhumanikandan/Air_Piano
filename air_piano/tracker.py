import math
import os
import subprocess

import cv2
import mediapipe as mp

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Landmark connections for manual skeleton drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # index
    (0, 9), (9, 10), (10, 11), (11, 12),      # middle
    (0, 13), (13, 14), (14, 15), (15, 16),    # ring
    (0, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (5, 9), (9, 13), (13, 17),                # palm
]


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmark model (~5 MB) …")
        subprocess.run(
            ["curl", "-L", "-o", MODEL_PATH, MODEL_URL],
            check=True,
        )
        print("Model ready.")


class HandTracker:
    def __init__(self, num_hands=1, detection_confidence=0.7, tracking_confidence=0.7):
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

    def get_landmarks(self, result, frame_shape):
        """Return list of 21 (x, y) pixel coords, or None if no hand detected."""
        if not result.hand_landmarks:
            return None
        h, w = frame_shape[:2]
        return [
            (int(lm.x * w), int(lm.y * h))
            for lm in result.hand_landmarks[0]
        ]

    def get_finger_states(self, landmarks):
        """
        Returns dict of which fingers are extended, or None if no landmarks.
        Uses tip-vs-PIP y-comparison (works when hand faces camera upright).
        Keys: 'index', 'middle', 'ring', 'pinky', 'thumb'
        """
        if landmarks is None:
            return None

        # (tip_idx, pip_idx) for each finger
        finger_joints = {
            'index':  (8, 6),
            'middle': (12, 10),
            'ring':   (16, 14),
            'pinky':  (20, 18),
        }

        states = {}
        for name, (tip_idx, pip_idx) in finger_joints.items():
            # Extended if tip is higher than PIP (smaller y = higher on screen)
            states[name] = landmarks[tip_idx][1] < landmarks[pip_idx][1]

        # Thumb: extended if tip is farther from wrist than the IP joint
        def dist(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        wrist = landmarks[0]
        states['thumb'] = dist(landmarks[4], wrist) > dist(landmarks[3], wrist)

        return states

    def is_index_only(self, landmarks):
        """True when only the index finger is clearly extended."""
        states = self.get_finger_states(landmarks)
        if states is None:
            return False
        return (states['index'] and
                not states['middle'] and
                not states['ring'] and
                not states['pinky'])

    def is_pinching(self, landmarks, threshold=0.15):
        """
        True when index fingertip (8) and thumb tip (4) are close.
        Normalized against wrist-to-middle-tip distance so it's scale-invariant.
        """
        if landmarks is None:
            return False

        def dist(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        pinch_dist = dist(landmarks[8], landmarks[4])
        ref_dist = dist(landmarks[0], landmarks[12])
        if ref_dist == 0:
            return False
        return (pinch_dist / ref_dist) < threshold

    def is_grabbing(self, landmarks):
        """
        True when all four fingers are deeply curled into a fist.
        Uses tip-vs-MCP (base knuckle) comparison — stricter than tip-vs-PIP,
        so a loose pinch does not accidentally trigger this.
        """
        if landmarks is None:
            return False

        # (tip_idx, mcp_idx) for each finger
        finger_mcp = [
            (8,  5),   # index
            (12, 9),   # middle
            (16, 13),  # ring
            (20, 17),  # pinky
        ]
        for tip_idx, mcp_idx in finger_mcp:
            # Tip must be below the base knuckle (larger y) — deeply curled
            if landmarks[tip_idx][1] <= landmarks[mcp_idx][1]:
                return False
        return True

    def get_palm_center(self, landmarks):
        """Returns the centroid of the palm using wrist + base knuckles."""
        if landmarks is None:
            return None
        palm_pts = [landmarks[i] for i in [0, 5, 9, 13, 17]]
        cx = int(sum(p[0] for p in palm_pts) / len(palm_pts))
        cy = int(sum(p[1] for p in palm_pts) / len(palm_pts))
        return (cx, cy)

    def draw_landmarks(self, frame, result):
        if not result.hand_landmarks:
            return
        h, w = frame.shape[:2]
        pts = [
            (int(lm.x * w), int(lm.y * h))
            for lm in result.hand_landmarks[0]
        ]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (80, 200, 80), 1, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(frame, pt, 4, (255, 255, 255), -1)
            cv2.circle(frame, pt, 4, (80, 200, 80), 1)

    def __del__(self):
        if hasattr(self, "_landmarker"):
            self._landmarker.close()
