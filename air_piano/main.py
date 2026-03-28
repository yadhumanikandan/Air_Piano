import cv2

from piano import Piano
from tracker import HandTracker

# All five fingertip landmark indices (thumb, index, middle, ring, pinky)
_TIP_IDS = [4, 8, 12, 16, 20]


def _draw_hud(frame: "cv2.Mat", notes: list[str]) -> None:
    h, w = frame.shape[:2]
    bar_h = 36
    cv2.rectangle(frame, (0, h - bar_h), (w, h), (12, 12, 12), -1)

    if notes:
        text = "  ".join(notes)
        cv2.putText(frame, text, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (90, 240, 90), 2, cv2.LINE_AA)

    cv2.putText(frame, "Q: quit", (w - 78, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1, cv2.LINE_AA)


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    ret, frame = cap.read()
    if not ret:
        print("Error: could not read from webcam.")
        cap.release()
        return

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    tracker = HandTracker()
    piano = Piano(frame_w=w, frame_h=h, start_octave=4, num_octaves=2)

    cv2.namedWindow("Air Piano", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = tracker.process(rgb)
        landmarks = tracker.get_landmarks(result, frame.shape)

        fingertips: list[tuple[int, int]] = []
        if landmarks:
            for tid in _TIP_IDS:
                fingertips.append(landmarks[tid])
            tracker.draw_landmarks(frame, result)

        piano.check_touch(fingertips)
        piano.draw(frame)
        _draw_hud(frame, piano.active_notes)

        cv2.imshow("Air Piano", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
