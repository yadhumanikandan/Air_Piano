import cv2
import numpy as np
import pygame

# Chromatic note frequencies (Hz)
_FREQS = {
    'C4': 261.63, 'C#4': 277.18, 'D4': 293.66, 'D#4': 311.13,
    'E4': 329.63, 'F4': 349.23, 'F#4': 369.99, 'G4': 392.00,
    'G#4': 415.30, 'A4': 440.00, 'A#4': 466.16, 'B4': 493.88,
    'C5': 523.25, 'C#5': 554.37, 'D5': 587.33, 'D#5': 622.25,
    'E5': 659.25, 'F5': 698.46, 'F#5': 739.99, 'G5': 783.99,
    'G#5': 830.61, 'A5': 880.00, 'A#5': 932.33, 'B5': 987.77,
}

_WHITE_NAMES = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
# (name, center offset in white-key-width units within one octave)
_BLACK_SLOTS = [('C#', 1), ('D#', 2), ('F#', 4), ('G#', 5), ('A#', 6)]


class _Key:
    __slots__ = ('note', 'freq', 'x', 'y', 'w', 'h', 'is_black', 'pressed', 'sound')

    def __init__(self, note, freq, x, y, w, h, is_black):
        self.note = note
        self.freq = freq
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.is_black = is_black
        self.pressed = False
        self.sound = None


class Piano:
    """Transparent piano overlay with finger-touch note triggering."""

    _KEY_Y      = 10    # pixels from top of frame
    _WHITE_H    = 260   # white key height in pixels
    _BLACK_H_R  = 0.62  # black key height as fraction of white
    _BLACK_W_R  = 0.58  # black key width as fraction of white

    # BGR colors
    _C_WHITE_IDLE    = (235, 235, 235)
    _C_WHITE_HIT     = (130, 210, 255)
    _C_BLACK_IDLE    = (28,  28,  28)
    _C_BLACK_HIT     = (80,  80,  200)
    _C_BORDER        = (60,  60,  60)
    _C_PANEL         = (12,  12,  12)
    _C_LABEL         = (100, 100, 100)

    def __init__(self, frame_w: int, frame_h: int,
                 start_octave: int = 4, num_octaves: int = 2):
        self._frame_w = frame_w
        self._keys: list[_Key] = []
        self._prev_touched: set[str] = set()

        pygame.mixer.pre_init(44100, -16, 2, 256)
        pygame.mixer.init()
        pygame.mixer.set_num_channels(32)

        self._build_layout(start_octave, num_octaves)
        self._bake_sounds()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_layout(self, start_octave: int, num_octaves: int) -> None:
        n_white = 7 * num_octaves
        ww = self._frame_w // n_white
        bw = max(int(ww * self._BLACK_W_R), 10)
        bh = int(self._WHITE_H * self._BLACK_H_R)

        white_keys, black_keys = [], []

        for oi in range(num_octaves):
            oct_n = start_octave + oi
            base = oi * 7  # white-key index offset for this octave

            for wi, name in enumerate(_WHITE_NAMES):
                note = f"{name}{oct_n}"
                x = (base + wi) * ww
                white_keys.append(_Key(
                    note, _FREQS.get(note, 440.0),
                    x, self._KEY_Y, ww - 1, self._WHITE_H, False
                ))

            for name, slot in _BLACK_SLOTS:
                note = f"{name}{oct_n}"
                cx = (base + slot) * ww
                x = cx - bw // 2
                black_keys.append(_Key(
                    note, _FREQS.get(note, 440.0),
                    x, self._KEY_Y, bw, bh, True
                ))

        # White first so black renders on top
        self._keys = white_keys + black_keys

    # ------------------------------------------------------------------
    # Sound generation
    # ------------------------------------------------------------------

    def _bake_sounds(self) -> None:
        sr = 44100
        dur = 1.8
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        env = np.exp(-3.2 * t)  # piano-like decay

        for key in self._keys:
            f = key.freq
            wave = (
                0.50 * np.sin(2 * np.pi * f * t) +
                0.25 * np.sin(2 * np.pi * 2 * f * t) +
                0.13 * np.sin(2 * np.pi * 3 * f * t) +
                0.07 * np.sin(2 * np.pi * 4 * f * t) +
                0.03 * np.sin(2 * np.pi * 5 * f * t)
            ) * env

            peak = np.max(np.abs(wave))
            if peak > 0:
                wave /= peak
            wave *= 0.82

            pcm = (wave * 32767).astype(np.int16)
            stereo = np.ascontiguousarray(np.column_stack([pcm, pcm]))
            key.sound = pygame.sndarray.make_sound(stereo)

    # ------------------------------------------------------------------
    # Touch detection
    # ------------------------------------------------------------------

    def check_touch(self, fingertips: list[tuple[int, int]]) -> None:
        """Update pressed state and fire sounds. fingertips = [(x,y), ...]"""
        for key in self._keys:
            key.pressed = False

        touched: set[str] = set()

        for fx, fy in fingertips:
            # Black keys take priority (visually on top)
            hit = None
            for key in self._keys:
                if (key.is_black
                        and key.x <= fx <= key.x + key.w
                        and key.y <= fy <= key.y + key.h):
                    hit = key
                    break
            if hit is None:
                for key in self._keys:
                    if (not key.is_black
                            and key.x <= fx <= key.x + key.w
                            and key.y <= fy <= key.y + key.h):
                        hit = key
                        break
            if hit:
                hit.pressed = True
                touched.add(hit.note)
                if hit.note not in self._prev_touched:
                    hit.sound.play()

        self._prev_touched = touched

    @property
    def active_notes(self) -> list[str]:
        return [k.note for k in self._keys if k.pressed]

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def draw(self, frame: np.ndarray) -> None:
        """Draw semi-transparent piano overlay onto frame (in-place)."""
        panel_h = self._KEY_Y + self._WHITE_H + 8
        overlay = frame.copy()

        # Dark background panel
        cv2.rectangle(overlay, (0, 0), (self._frame_w, panel_h), self._C_PANEL, -1)

        # White keys
        for k in self._keys:
            if k.is_black:
                continue
            color = self._C_WHITE_HIT if k.pressed else self._C_WHITE_IDLE
            cv2.rectangle(overlay, (k.x, k.y), (k.x + k.w, k.y + k.h), color, -1)
            cv2.rectangle(overlay, (k.x, k.y), (k.x + k.w, k.y + k.h), self._C_BORDER, 1)
            label = k.note.rstrip('0123456789')
            lx = k.x + k.w // 2 - 5
            ly = k.y + k.h - 10
            cv2.putText(overlay, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, self._C_LABEL, 1, cv2.LINE_AA)

        # Black keys (on top)
        for k in self._keys:
            if not k.is_black:
                continue
            color = self._C_BLACK_HIT if k.pressed else self._C_BLACK_IDLE
            cv2.rectangle(overlay, (k.x, k.y), (k.x + k.w, k.y + k.h), color, -1)
            cv2.rectangle(overlay, (k.x, k.y), (k.x + k.w, k.y + k.h), (80, 80, 80), 1)

        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
