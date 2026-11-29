"""Display helpers for fitting OpenCV frames to a practical viewport."""

from __future__ import annotations

import cv2
import numpy as np


DISPLAY_MAX_WIDTH = 1600
DISPLAY_MAX_HEIGHT = 800


def fit_frame_to_display(
    frame: np.ndarray,
    max_width: int = DISPLAY_MAX_WIDTH,
    max_height: int = DISPLAY_MAX_HEIGHT,
) -> np.ndarray:
    """Shrink a frame to fit the viewport while preserving its aspect ratio."""
    if max_width <= 0 or max_height <= 0:
        raise ValueError("Display dimensions must be positive.")

    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale == 1.0:
        return frame

    display_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA)
