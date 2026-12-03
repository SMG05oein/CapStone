"""Laptop and Raspberry Pi direction cues for directional tactile paving."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import sys
from threading import Event
import wave

import cv2
import numpy as np


def tactile_target(result, directional_class: int) -> tuple[int, int] | None:
    """Find the center of a visible piece of the strip near the camera."""
    if result.masks is None:
        return None

    indices = [
        i for i, class_id in enumerate(result.boxes.cls.int().cpu().tolist())
        if class_id == directional_class
    ]
    if not indices:
        return None
    masks = result.masks.data[indices].cpu().numpy()
    confidences = result.boxes.conf[indices].cpu().tolist()
    height, _ = result.orig_shape
    candidates = []
    for mask, confidence in zip(masks, confidences):
        _, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for component, (_, top, _, span, area) in enumerate(stats[1:], start=1):
            bottom = top + span - 1
            # slightly looser so mid-range / partial masks still guide
            if bottom < 0.52 * height or span < 0.028 * height or area < 28:
                continue
            target_y = int(np.clip(0.80 * height, top, bottom))
            radius = max(2, round(0.025 * height))
            ymin, ymax = max(top, target_y - radius), min(bottom, target_y + radius)
            centers = []
            for row in components[ymin : ymax + 1]:
                columns = np.flatnonzero(row == component)
                if columns.size:
                    centers.append((columns[0] + columns[-1]) / 2)
            if centers:
                candidates.append((bottom, confidence, area, round(np.median(centers)), target_y))

    if not candidates:
        return None
    closest = max(candidate[0] for candidate in candidates)
    comparable = [candidate for candidate in candidates if closest - candidate[0] <= 0.05 * height]
    _, _, _, x, y = max(comparable, key=lambda candidate: (candidate[1], candidate[2]))
    return x, y


class TactileGuidance:
    def __init__(self) -> None:
        self.direction = "NO PATH"
        self.offset = None

    def update(self, target: tuple[int, int] | None, width: int) -> str:
        if target is None:
            self.offset = None
            self.direction = "NO PATH"
            return self.direction

        offset = target[0] / width - 0.5
        if self.offset is None or offset * self.offset < 0:
            self.offset = offset
        else:
            self.offset = 0.6 * self.offset + 0.4 * offset
        left_limit = -0.04 if self.direction == "LEFT" else -0.065
        right_limit = 0.04 if self.direction == "RIGHT" else 0.065
        if self.offset < left_limit:
            self.direction = "LEFT"
        elif self.offset > right_limit:
            self.direction = "RIGHT"
        else:
            self.direction = "ALIGNED"
        return self.direction


def draw_guidance(
    frame: np.ndarray,
    direction: str,
    target: tuple[int, int] | None,
    obstacle_note: str | None = None,
) -> None:
    height, width = frame.shape[:2]
    color = (80, 235, 255)
    if target is not None:
        center = (width // 2, round(0.92 * height))
        cv2.arrowedLine(frame, center, target, (18, 23, 30), 7, cv2.LINE_AA, tipLength=0.14)
        cv2.arrowedLine(frame, center, target, color, 3, cv2.LINE_AA, tipLength=0.14)
        cv2.circle(frame, target, 7, color, -1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(0.8, width / 630)
    padding = max(5, round(width / 100))
    band = max(36, round(64 * scale))
    cv2.rectangle(frame, (0, 0), (width - 1, band), (24, 30, 39), -1)
    for side, label in (("LEFT", "< LEFT"), ("RIGHT", "RIGHT >")):
        tw, _ = cv2.getTextSize(label, font, scale, 2)[0]
        x = padding if side == "LEFT" else width - padding - tw
        if direction == side:
            cv2.rectangle(frame, (x - 4, 4), (x + tw + 4, band - 4), color, -1)
        ink = (18, 23, 30) if direction == side else (166, 175, 187)
        cv2.putText(frame, label, (x, round(band * 0.67)), font, scale, ink, 2, cv2.LINE_AA)
    status = {
        "LEFT": "MOVE LEFT",
        "RIGHT": "MOVE RIGHT",
        "ALIGNED": "ALIGNED",
        "NO PATH": "NO PATH",
    }[direction]
    tw, _ = cv2.getTextSize(status, font, scale * 0.85, 2)[0]
    cv2.putText(
        frame,
        status,
        ((width - tw) // 2, round(band * 0.68)),
        font,
        scale * 0.85,
        (242, 246, 250),
        2,
        cv2.LINE_AA,
    )
    if obstacle_note:
        note_scale = scale * 0.7
        nw, nh = cv2.getTextSize(obstacle_note, font, note_scale, 2)[0]
        y0 = band + padding
        cv2.rectangle(
            frame,
            (padding - 2, y0 - nh - 4),
            (padding + nw + 6, y0 + 6),
            (0, 40, 200),
            -1,
        )
        cv2.putText(
            frame,
            obstacle_note,
            (padding, y0),
            font,
            note_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


class DirectionBeeper:
    """Play one pulse for left and two for right without blocking video."""

    def __init__(self, pin: int | None = None, active_low: bool = False) -> None:
        self.buzzer = None
        self.winsound = None
        if pin is not None:
            try:
                from gpiozero import Buzzer
            except ImportError as exc:
                raise RuntimeError("The GPIO buzzer requires gpiozero on the Raspberry Pi.") from exc
            self.buzzer = Buzzer(pin, active_high=not active_low, initial_value=False)
        elif sys.platform == "win32":
            import winsound

            self.winsound = winsound
            rate = 24000
            ramp = np.linspace(0, 1, rate // 200)
            tone = np.sin(2 * np.pi * 850 * np.arange(rate // 10) / rate)
            tone[:len(ramp)] *= ramp
            tone[-len(ramp):] *= ramp[::-1]
            pulse = (tone * 11000).astype("<i2").tobytes()
            gap = bytes(2 * round(rate * 0.08))
            self.sounds = {}
            for direction, pcm in (("LEFT", pulse), ("RIGHT", pulse + gap + pulse)):
                buffer = BytesIO()
                with wave.open(buffer, "wb") as sound:
                    sound.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    sound.writeframes(pcm)
                self.sounds[direction] = buffer.getvalue()
        else:
            raise RuntimeError("Use --buzzer-pin on the Raspberry Pi or --mute for silent testing.")

        self.cancel = Event()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.direction = None
        self.next_beep = 0.0

    def _play(self, direction: str) -> None:
        if self.cancel.is_set():
            return
        if self.winsound is not None:
            self.winsound.PlaySound(self.sounds[direction], self.winsound.SND_MEMORY | self.winsound.SND_NODEFAULT)
            return

        for pulse in range(1 if direction == "LEFT" else 2):
            if pulse and self.cancel.wait(0.08):
                return
            if self.cancel.is_set():
                return
            self.buzzer.on()
            try:
                self.cancel.wait(0.10)
            finally:
                self.buzzer.off()

    def update(self, direction: str, now: float) -> None:
        if direction != self.direction:
            self.cancel.set()
            self.direction = direction
            self.next_beep = 0.0
        if self.future is not None:
            if not self.future.done():
                return
            self.future.result()
            self.future = None
        if direction in {"LEFT", "RIGHT"} and now >= self.next_beep:
            self.cancel.clear()
            self.future = self.executor.submit(self._play, direction)
            self.next_beep = now + 1.2

    def test(self, direction: str) -> None:
        self._play(direction)

    def close(self) -> None:
        self.cancel.set()
        self.executor.shutdown(wait=True)
        if self.buzzer is not None:
            self.buzzer.close()
