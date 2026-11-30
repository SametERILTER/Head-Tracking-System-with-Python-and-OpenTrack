"""Hybrid Eye Gaze estimation and blink-freeze logic using MediaPipe Iris landmarks."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

from core.filters import OneEuroFilter

# MediaPipe FaceMesh (refine_landmarks=True) indices
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_IRIS_CENTER = 468

RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
RIGHT_IRIS_CENTER = 473


class EyeGazeEstimator:
    """Estimates horizontal eye gaze offset (deg) with blink freeze and deadzone."""

    def __init__(
        self,
        max_angle: float = 15.0,
        deadzone: float = 0.12,
        blink_ear_threshold: float = 0.12,
    ) -> None:
        self.max_angle = float(max_angle)
        self.deadzone = float(deadzone)
        self.blink_ear_threshold = float(blink_ear_threshold)

        self._filter = OneEuroFilter(min_cutoff=0.7, beta=0.02, d_cutoff=1.0)
        self._zero_offset = 0.0
        self._last_ratio = 0.0

    def update_params(self, max_angle: float, deadzone: float) -> None:
        self.max_angle = max(0.0, float(max_angle))
        self.deadzone = max(0.0, min(0.8, float(deadzone)))

    def calibrate(self) -> None:
        """Set current smoothed gaze ratio as the center zero reference."""
        self._zero_offset = self._last_ratio

    @staticmethod
    def _eye_metrics(
        landmarks: Sequence,
        outer_idx: int,
        inner_idx: int,
        top_idx: int,
        bot_idx: int,
        iris_idx: int,
    ) -> Tuple[float, float]:
        """Return (horizontal_ratio_in_image_x, eye_aspect_ratio)."""
        outer = landmarks[outer_idx]
        inner = landmarks[inner_idx]
        top = landmarks[top_idx]
        bot = landmarks[bot_idx]
        iris = landmarks[iris_idx]

        width = math.hypot(inner.x - outer.x, inner.y - outer.y)
        height = math.hypot(top.x - bot.x, top.y - bot.y)
        ear = height / max(width, 1e-6)

        mid_x = 0.5 * (outer.x + inner.x)
        half_w = max(0.5 * abs(inner.x - outer.x), 1e-6)
        # Natural monitor-edge glance shifts iris ~15-18% of half_w; scale by 5.5x
        ratio = max(-1.0, min(1.0, ((iris.x - mid_x) / half_w) * 5.5))
        return ratio, ear

    def estimate_yaw_offset(self, landmarks: Sequence, timestamp: float, invert_yaw: bool) -> Tuple[float, bool]:
        """Return (gaze_yaw_deg, is_blinking) from 478 MediaPipe landmarks."""
        if len(landmarks) <= RIGHT_IRIS_CENTER:
            return 0.0, False

        l_ratio, l_ear = self._eye_metrics(
            landmarks, LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_IRIS_CENTER
        )
        r_ratio, r_ear = self._eye_metrics(
            landmarks, RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_IRIS_CENTER
        )

        is_blinking = min(l_ear, r_ear) < self.blink_ear_threshold
        if is_blinking:
            smoothed_ratio = self._last_ratio
        else:
            raw_ratio = 0.5 * (l_ratio + r_ratio)
            smoothed_ratio = self._filter(raw_ratio, timestamp)
            self._last_ratio = smoothed_ratio

        cal_ratio = smoothed_ratio - self._zero_offset
        if invert_yaw:
            cal_ratio = -cal_ratio

        mag = abs(cal_ratio)
        if mag <= self.deadzone:
            return 0.0, is_blinking

        span = max(1.0 - self.deadzone, 1e-6)
        norm = min((mag - self.deadzone) / span, 1.0)
        angle = norm * self.max_angle
        return (angle if cal_ratio >= 0.0 else -angle), is_blinking
