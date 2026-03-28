from collections import deque

import cv2
import numpy as np


class Canvas:
    def __init__(self, shape, color=(255, 255, 255), thickness=4, smooth_window=5):
        self.shape = shape          # (h, w, 3)
        self.color = color
        self.thickness = thickness

        self._strokes = []          # list of completed strokes; each stroke = list of (x,y)
        self._current = []          # points in the stroke being drawn right now
        self._buffer = deque(maxlen=smooth_window)  # rolling-average smoothing buffer
        self._canvas = np.zeros(shape, dtype=np.uint8)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, point, writing: bool):
        """Call once per frame with the fingertip position and writing state."""
        if writing:
            self._buffer.append(point)
            smoothed = (
                int(sum(p[0] for p in self._buffer) / len(self._buffer)),
                int(sum(p[1] for p in self._buffer) / len(self._buffer)),
            )
            self._current.append(smoothed)
            self._redraw()
        else:
            if self._current:
                self._strokes.append(self._current)
                self._current = []
            self._buffer.clear()

    def erase(self, point, radius=30):
        """
        Remove all stroke segments within radius pixels of point.
        Strokes are split at erased regions so gaps appear naturally.
        """
        x, y = point
        r2 = radius * radius

        def in_range(p):
            return (p[0] - x) ** 2 + (p[1] - y) ** 2 <= r2

        new_strokes = []
        for stroke in self._strokes:
            segment = []
            for pt in stroke:
                if not in_range(pt):
                    segment.append(pt)
                else:
                    if len(segment) >= 2:
                        new_strokes.append(segment)
                    segment = []
            if len(segment) >= 2:
                new_strokes.append(segment)
        self._strokes = new_strokes

        # Also clip the stroke currently being drawn
        if self._current:
            self._current = [pt for pt in self._current if not in_range(pt)]

        self._redraw()

    def commit_offset(self, dx, dy):
        """Permanently shift all strokes by (dx, dy)."""
        self._strokes = [
            [(px + dx, py + dy) for px, py in stroke]
            for stroke in self._strokes
        ]
        if self._current:
            self._current = [(px + dx, py + dy) for px, py in self._current]
        self._redraw()

    def clear(self):
        self._strokes.clear()
        self._current = []
        self._buffer.clear()
        self._canvas = np.zeros(self.shape, dtype=np.uint8)

    def undo(self):
        """Remove the most recent stroke (or abandon the current one)."""
        if self._current:
            self._current = []
            self._buffer.clear()
        elif self._strokes:
            self._strokes.pop()
        self._redraw()

    def overlay(self, frame, offset=(0, 0), alpha=0.8):
        """Return frame with the canvas blended on top.
        If offset is non-zero (during a move gesture), the canvas is shifted
        as a live preview before the offset is committed."""
        if offset != (0, 0):
            dx, dy = offset
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(
                self._canvas, M,
                (self._canvas.shape[1], self._canvas.shape[0])
            )
            return cv2.addWeighted(frame, 1.0, shifted, alpha, 0)
        return cv2.addWeighted(frame, 1.0, self._canvas, alpha, 0)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _redraw(self):
        self._canvas = np.zeros(self.shape, dtype=np.uint8)
        for stroke in self._strokes:
            self._draw_stroke(stroke)
        if self._current:
            self._draw_stroke(self._current)

    def _draw_stroke(self, stroke):
        if len(stroke) < 2:
            return
        pts = np.array(stroke, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            self._canvas, [pts],
            isClosed=False,
            color=self.color,
            thickness=self.thickness,
            lineType=cv2.LINE_AA,
        )
