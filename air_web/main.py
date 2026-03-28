import math
import time

import cv2
import numpy as np

from tracker import HandTracker

# Colors for each hand's skeleton
HAND_COLORS = [
    (80, 220, 100),   # green  — hand 0
    (100, 160, 255),  # blue   — hand 1
]


def _hsv_to_bgr(h, s, v):
    """h in [0,179], s/v in [0,255]."""
    hsv = np.uint8([[[h, s, v]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def _draw_web(frame, lm0, lm1, hue_offset):
    """
    Draw a line from every node on hand 0 to every node on hand 1.
    Lines are colored by distance: shorter → warmer hue, longer → cooler.
    All lines are drawn on a semi-transparent overlay for a glow effect.
    """
    overlay = frame.copy()

    # Pre-compute max possible distance for normalization
    h, w = frame.shape[:2]
    max_dist = math.hypot(w, h)

    for i, pt0 in enumerate(lm0):
        for j, pt1 in enumerate(lm1):
            dist = math.hypot(pt0[0] - pt1[0], pt0[1] - pt1[1])
            t = dist / max_dist  # 0 = close, 1 = far

            # Hue: close → red/yellow (0–30), far → cyan/blue (90–130)
            hue = int((hue_offset + t * 80) % 180)
            # Brightness: closer lines are brighter
            val = int(255 * (1 - t * 0.6))
            color = _hsv_to_bgr(hue, 220, val)

            thickness = max(1, int(2 * (1 - t)))
            cv2.line(overlay, pt0, pt1, color, thickness, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    tracker = HandTracker(num_hands=2)
    cv2.namedWindow("Air Web", cv2.WINDOW_NORMAL)

    hue_offset = 0
    last_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Darken the camera feed so the effect pops
        frame = (frame * 0.35).astype("uint8")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = tracker.process(rgb)
        hands = tracker.get_all_landmarks(result, frame.shape)

        # Draw the cross-hand web first (behind skeletons)
        if len(hands) == 2:
            _draw_web(frame, hands[0], hands[1], hue_offset)

        # Draw each hand's skeleton on top
        for idx, lm in enumerate(hands):
            tracker.draw_hand(frame, lm, HAND_COLORS[idx % len(HAND_COLORS)])

        # Slowly cycle the hue over time for a living-color effect
        now = time.time()
        hue_offset = (hue_offset + 60 * (now - last_time)) % 180
        last_time = now

        # HUD
        h, w = frame.shape[:2]
        status = f"hands: {len(hands)}/2"
        cv2.putText(frame, status, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)
        cv2.putText(frame, "Q: quit", (w - 78, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1, cv2.LINE_AA)

        cv2.imshow("Air Web", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
