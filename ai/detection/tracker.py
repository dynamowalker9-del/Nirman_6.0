"""Phase 2: Person tracking engine for the detection pipeline.

Leverages ByteTrack with optimizations:
- Vectorized tensor extraction for lower per-frame CPU overhead.
- SurvivorTracker state manager tracking cumulative unique survivors vs active survivors.
- Breadcrumb motion trails (centroids) showing victim movement or immobility.
- High-contrast, color-coded bounding boxes and anti-collision labels.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
from ultralytics.engine.results import Results

try:
    from config import (
        DRAW_TRAILS,
        INFERENCE_SIZE,
        MAX_TRAIL_LENGTH,
        TRACK_BUFFER,
        TRACKER_TYPE,
    )
except ImportError:
    from ai.detection.config import (
        DRAW_TRAILS,
        INFERENCE_SIZE,
        MAX_TRAIL_LENGTH,
        TRACK_BUFFER,
        TRACKER_TYPE,
    )


def get_color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Generate a visually distinct, stable BGR color for a given track ID."""
    golden_ratio = 0.618033988749895
    hue = int(((track_id * golden_ratio) % 1.0) * 180)
    hsv_pixel = np.uint8([[[hue, 210, 255]]])
    bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def run_tracker(
    model,
    frame: np.ndarray,
    conf: float,
    iou: float,
    device: str,
    persist: bool,
    imgsz: int = INFERENCE_SIZE,
) -> Results:
    """Run YOLO detection + ByteTrack on a single frame.

    Args:
        model: Ultralytics YOLO instance.
        frame: BGR image (NumPy array).
        conf: Confidence threshold.
        iou: NMS IoU threshold.
        device: 'cpu' or 'cuda'.
        persist: True to keep tracker state across frames (video/webcam).
        imgsz: Inference frame dimension.

    Returns:
        Ultralytics Results object.
    """
    results = model.track(
        frame,
        conf=conf,
        iou=iou,
        device=device,
        classes=[0],  # Class 0 = person in COCO
        tracker=f"{TRACKER_TYPE}.yaml",
        persist=persist,
        imgsz=imgsz,
        verbose=False,
    )
    return results[0]


def tracked_boxes(result: Results) -> List[Tuple[int, int, int, int, float, int]]:
    """Extract (x1, y1, x2, y2, confidence, track_id) via fast NumPy conversion.

    Returns empty list if no boxes or tracker ID is unassigned.
    """
    if result.boxes is None or len(result.boxes) == 0:
        return []

    boxes = result.boxes
    if boxes.id is None:
        return []

    # Vectorized conversion minimizes tensor-to-Python scalar copies
    xyxy = boxes.xyxy.int().cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    ids = boxes.id.int().cpu().numpy()

    return [
        (int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(c), int(i))
        for b, c, i in zip(xyxy, confs, ids)
    ]


class SurvivorTracker:
    """Tracks survivor identities, motion trails, and mission-wide statistics."""

    def __init__(
        self,
        max_trail_length: int = MAX_TRAIL_LENGTH,
        track_buffer: int = TRACK_BUFFER,
        draw_trails: bool = DRAW_TRAILS,
    ) -> None:
        self.max_trail_length = max_trail_length
        self.track_buffer = track_buffer
        self.draw_trails = draw_trails

        # Cumulative set of all unique survivor IDs spotted
        self.unique_survivor_ids: Set[int] = set()
        # ID -> deque of (cx, cy) points
        self.trails: Dict[int, deque[Tuple[int, int]]] = {}
        # ID -> last seen frame index for cleanup
        self.last_seen_frame: Dict[int, int] = {}
        self.frame_count = 0

    def update(
        self, tracked: List[Tuple[int, int, int, int, float, int]]
    ) -> List[Tuple[int, int, int, int, float, int]]:
        """Update tracker state with new frame detections."""
        self.frame_count += 1
        active_ids = set()

        for x1, y1, x2, y2, _, tid in tracked:
            active_ids.add(tid)
            self.unique_survivor_ids.add(tid)
            self.last_seen_frame[tid] = self.frame_count

            # Update motion trail
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            if tid not in self.trails:
                self.trails[tid] = deque(maxlen=self.max_trail_length)
            self.trails[tid].append((cx, cy))

        # Clean up stale trails to preserve memory
        stale_threshold = self.frame_count - self.track_buffer
        for tid in list(self.trails.keys()):
            if tid not in active_ids and self.last_seen_frame.get(tid, 0) < stale_threshold:
                del self.trails[tid]
                self.last_seen_frame.pop(tid, None)

        return tracked

    @property
    def total_unique_count(self) -> int:
        return len(self.unique_survivor_ids)

    def draw(
        self,
        frame: np.ndarray,
        tracked: List[Tuple[int, int, int, int, float, int]],
    ) -> None:
        """Render color-coded boxes, breadcrumb trails, and high-contrast labels."""
        h, w = frame.shape[:2]

        # 1. Draw breadcrumb motion trails
        if self.draw_trails:
            for tid, points in self.trails.items():
                if len(points) < 2:
                    continue
                color = get_color_for_id(tid)
                pts_list = list(points)
                for i in range(1, len(pts_list)):
                    # Fade thickness toward older points
                    thickness = max(1, int(3 * (i / len(pts_list))))
                    cv2.line(frame, pts_list[i - 1], pts_list[i], color, thickness)
                    # Draw current head
                    cv2.circle(frame, pts_list[-1], 3, color, -1)

        # 2. Draw boxes and collision-resolved labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 1
        placed_label_rects: List[Tuple[int, int, int, int]] = []

        # Sort top-to-bottom so upper boxes place their labels first
        sorted_detections = sorted(tracked, key=lambda t: t[1])

        for x1, y1, x2, y2, conf, tid in sorted_detections:
            color = get_color_for_id(tid)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label text: e.g. "Person #001 0.89"
            label = f"Person #{tid:03d} {conf:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

            # Initial preferred position: above the box
            pad = 4
            lbl_w = text_w + 2 * pad
            lbl_h = text_h + baseline + 2 * pad

            lbl_x = max(0, min(x1, w - lbl_w))
            lbl_y = y1 - lbl_h

            # If above frame, shift inside box
            if lbl_y < 0:
                lbl_y = y1 + pad

            # Fast collision resolution against previously placed labels
            for px, py, pw, ph in placed_label_rects:
                # Check overlap
                if not (lbl_x + lbl_w < px or lbl_x > px + pw or lbl_y + lbl_h < py or lbl_y > py + ph):
                    # Overlap detected, shift down
                    lbl_y = py + ph + 2
                    if lbl_y + lbl_h > h:
                        lbl_y = max(0, py - lbl_h - 2)

            placed_label_rects.append((lbl_x, lbl_y, lbl_w, lbl_h))

            # Draw high-contrast solid background pill for sunlight/debris readability
            cv2.rectangle(
                frame,
                (lbl_x, lbl_y),
                (lbl_x + lbl_w, lbl_y + lbl_h),
                (20, 20, 20),
                cv2.FILLED,
            )
            # Outline with track color
            cv2.rectangle(
                frame,
                (lbl_x, lbl_y),
                (lbl_x + lbl_w, lbl_y + lbl_h),
                color,
                1,
            )
            # Draw text
            text_origin = (lbl_x + pad, lbl_y + lbl_h - baseline - pad + 1)
            cv2.putText(
                frame,
                label,
                text_origin,
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )


# Global fallback tracker instance for backward compatibility
_default_tracker = SurvivorTracker()


def draw_tracked_boxes(
    frame: np.ndarray,
    tracked: List[Tuple[int, int, int, int, float, int]],
) -> None:
    """Backward-compatible drawing function using the optimized SurvivorTracker."""
    _default_tracker.update(tracked)
    _default_tracker.draw(frame, tracked)
