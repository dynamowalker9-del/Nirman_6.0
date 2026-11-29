"""Vision Detector Wrapper

This module provides a simple interface to run the person detection model
using the existing detect_people.py and aerial_inference.py logic.
It captures webcam frames, runs detection, and returns JPEG-encoded frame bytes
along with a person count.

The wrapper is designed to be used by the vision_stream coroutine in server.py.
"""
import os
import cv2
import numpy as np
import base64
from pathlib import Path
import time

# Import the existing detection modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from ai.detection.tracker import run_tracker, tracked_boxes, SurvivorTracker
    from ai.detection.aerial_inference import predict_tiled, calculate_slice_regions
    from ai.detection.config import (
        CONFIDENCE_THRESHOLD,
        IOU_THRESHOLD,
        INFERENCE_SIZE,
        MODEL_NAME,
        DEVICE,
    )
    # Load the YOLO model once
    from ultralytics import YOLO
    _model = YOLO(MODEL_NAME)
except ImportError as e:
    print(f"[Vision] Warning: Could not import detection modules: {e}")
    _model = None

# Cache for camera
_models = {}

def get_camera_status():
    """Check if camera is available without keeping it open."""
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        cap.release()
        return True
    return False

def get_detector(mode: str = "webcam"):
    """
    Return a callable that can process a frame and give (jpeg_bytes, person_count).

    Parameters
    ----------
    mode : str
        - "webcam" – use detect_people.py logic (YOLO + ByteTrack)
        - "aerial" – use aerial_inference.py logic (SAHI tiled inference)

    Returns
    -------
    callable
        Function with signature `process_frame() -> Tuple[bytes, int]`
        where the first element is JPEG bytes and the second is the person count.
    """
    # Initialize webcam capture if not already done
    if not hasattr(_models, "cap"):
        _models["cap"] = cv2.VideoCapture(0)
        if not _models["cap"].isOpened():
            def camera_unavailable():
                return None, -1  # None for frame, -1 for error
            return camera_unavailable
        # Warm up the camera
        time.sleep(2.0)

    # Pre-compute slices for aerial mode
    if not hasattr(_models, "aerial_slices"):
        _models["aerial_slices"] = None

    async def process_frame():
        # Read a frame
        ret, frame = _models["cap"].read()
        if not ret:
            # If we can't read, skip this iteration
            return np.array([]), 0

        count = 0

        try:
            if mode == "aerial":
                # Use SAHI tiled inference for high-res aerial footage
                h, w = frame.shape[:2]

                # Compute slices once
                if _models["aerial_slices"] is None:
                    _models["aerial_slices"] = calculate_slice_regions(w, h)

                detections = predict_tiled(
                    _model,
                    frame,
                    conf=CONFIDENCE_THRESHOLD,
                    iou=IOU_THRESHOLD,
                    device=DEVICE,
                    tile_size=INFERENCE_SIZE,
                    overlap_ratio=0.15,
                    slices=_models["aerial_slices"],
                    include_full_frame=False,
                )
                count = len(detections)

                # Draw boxes on frame for visualization
                for (x1, y1, x2, y2, conf) in detections:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"Person {conf:.2f}", (x1, y1-5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            else:
                # Use standard detection with ByteTrack
                result = run_tracker(
                    _model,
                    frame,
                    conf=CONFIDENCE_THRESHOLD,
                    iou=IOU_THRESHOLD,
                    device=DEVICE,
                    persist=True,
                    imgsz=INFERENCE_SIZE,
                )
                tracked = tracked_boxes(result)
                count = len(tracked)

                # Draw boxes for visualization
                for x1, y1, x2, y2, conf, tid in tracked:
                    color = (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"Person #{tid:03d} {conf:.2f}", (x1, y1-5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        except Exception as e:
            print(f"[Vision] Detection error: {e}")
            count = 0

        # Encode frame to JPEG
        success, buf = cv2.imencode('.jpg', frame)
        if not success:
            raise RuntimeError("Failed to encode frame as JPEG")
        jpeg_bytes = buf.tobytes()
        return jpeg_bytes, count

    return process_frame

def process_frame_sync(mode: str = "webcam"):
    """Synchronous wrapper for testing."""
    import asyncio
    detector = get_detector(mode)
    return asyncio.run(detector())