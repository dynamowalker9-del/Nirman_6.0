

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    from config import (
        CONFIDENCE_THRESHOLD,
        DEFAULT_SOURCE,
        DEVICE,
        DRAW_TRAILS,
        INFERENCE_SIZE,
        IOU_THRESHOLD,
        LONG_DISTANCE_CONFIDENCE,
        LONG_DISTANCE_INFERENCE_SIZE,
        MODEL_NAME,
        TARGET_CLASS_NAME,
        WINDOW_NAME,
    )
    from tracker import SurvivorTracker, run_tracker, tracked_boxes
except ImportError:
    from ai.detection.config import (
        CONFIDENCE_THRESHOLD,
        DEFAULT_SOURCE,
        DEVICE,
        DRAW_TRAILS,
        INFERENCE_SIZE,
        IOU_THRESHOLD,
        LONG_DISTANCE_CONFIDENCE,
        LONG_DISTANCE_INFERENCE_SIZE,
        MODEL_NAME,
        TARGET_CLASS_NAME,
        WINDOW_NAME,
    )
    from ai.detection.tracker import SurvivorTracker, run_tracker, tracked_boxes

try:
    from display import fit_frame_to_display
except ImportError:
    from ai.detection.display import fit_frame_to_display


def resolve_device(device: str) -> str:
    requested = device.strip().lower()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested in {"cpu", "cuda"}:
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "DEVICE=cuda but this PyTorch install cannot see a GPU. "
                "Use DEVICE=cpu or DEVICE=auto."
            )
        return requested
    raise ValueError(f"Unsupported device '{device}'. Use cpu, cuda, or auto.")


def parse_source(raw: str) -> int | str:
    if raw.isdigit():
        return int(raw)
    return raw


def open_capture(source: int | str) -> cv2.VideoCapture:
    if isinstance(source, int):
        capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture = cv2.VideoCapture(source)
    else:
        capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open source {source!r}. "
            "Check the webcam index or file path."
        )
    return capture


def draw_hud(
    frame: np.ndarray,
    active_count: int,
    total_unique: int,
    fps: float,
    inference_ms: float,
    device: str,
) -> None:
    """Draw a clean, high-contrast search-and-rescue status HUD header."""
    h, w = frame.shape[:2]
    hud_h = 52

    # Draw semi-translucent dark banner at top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (15, 15, 15), cv2.FILLED)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Status text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.78
    thickness = 2

    hud_text = (
        f"SURVIVORS: {active_count} active | {total_unique} unique total   |   "
        f"FPS: {fps:.1f}   |   "
        f"INFER: {inference_ms:.1f} ms   |   "
        f"DEV: {device}"
    )

    # Accent indicator dot (green = operational)
    cv2.circle(frame, (18, hud_h // 2), 6, (0, 255, 128), -1)

    cv2.putText(
        frame,
        hud_text,
        (34, int(hud_h * 0.66)),
        font,
        font_scale,
        (240, 240, 240),
        thickness,
        cv2.LINE_AA,
    )


def run_stream(
    model: YOLO,
    source: int | str,
    conf: float,
    iou: float,
    device: str,
    imgsz: int = INFERENCE_SIZE,
    draw_trails: bool = DRAW_TRAILS,
    stride: int = 1,
) -> None:
    if stride < 1:
        raise ValueError("--stride must be at least 1.")

    capture = open_capture(source)
    tracker = SurvivorTracker(draw_trails=draw_trails)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        last_tick = time.perf_counter()
        fps = 0.0
        frame_id = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_id % stride == 0:
                infer_start = time.perf_counter()
                # YOLO detection + ByteTrack in one pass
                result = run_tracker(
                    model,
                    frame,
                    conf=conf,
                    iou=iou,
                    device=device,
                    persist=True,
                    imgsz=imgsz,
                )
                inference_ms = (time.perf_counter() - infer_start) * 1000.0

                # Extract tracked survivor boxes with stable IDs
                tracked = tracked_boxes(result)
                tracker.update(tracked)

            # Timing & FPS calculation
            now = time.perf_counter()
            dt = now - last_tick
            last_tick = now
            if dt > 0:
                fps = 1.0 / dt

            # Render single-pass visualizations
            tracker.draw(frame, tracked)
            draw_hud(
                frame,
                active_count=len(tracked),
                total_unique=tracker.total_unique_count,
                fps=fps,
                inference_ms=inference_ms,
                device=device,
            )

            cv2.imshow(WINDOW_NAME, fit_frame_to_display(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_id += 1
    finally:
        capture.release()
        cv2.destroyAllWindows()


def run_image(
    model: YOLO,
    image_path: Path,
    conf: float,
    iou: float,
    device: str,
    show_window: bool,
    imgsz: int = INFERENCE_SIZE,
    draw_trails: bool = DRAW_TRAILS,
) -> None:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    tracker = SurvivorTracker(draw_trails=draw_trails)

    infer_start = time.perf_counter()
    result = run_tracker(
        model,
        frame,
        conf=conf,
        iou=iou,
        device=device,
        persist=False,
        imgsz=imgsz,
    )
    inference_ms = (time.perf_counter() - infer_start) * 1000.0

    tracked = tracked_boxes(result)
    tracker.update(tracked)

    # Render visualizations
    tracker.draw(frame, tracked)
    draw_hud(
        frame,
        active_count=len(tracked),
        total_unique=tracker.total_unique_count,
        fps=0.0,
        inference_ms=inference_ms,
        device=device,
    )

    print(
        f"people={len(tracked)} total_unique={tracker.total_unique_count} "
        f"inference_ms={inference_ms:.1f} device={device}"
    )
    for x1, y1, x2, y2, confidence, tid in tracked:
        print(f"  survivor_id={tid:03d} box=({x1},{y1},{x2},{y2}) conf={confidence:.3f}")

    if not show_window:
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.imshow(WINDOW_NAME, fit_frame_to_display(frame))
    print("Press any key in the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 & 2: RGB Person Detection & Survivor Tracking (YOLO + ByteTrack)."
    )
    parser.add_argument(
        "--source",
        default=str(DEFAULT_SOURCE),
        help="Webcam index, video path, or unused when --image is set.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Run once on a still image instead of a stream.",
    )
    parser.add_argument("--model", default=MODEL_NAME, help="YOLO weights file.")
    parser.add_argument(
        "--conf",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help="Confidence threshold.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=IOU_THRESHOLD,
        help="NMS IoU threshold.",
    )
    parser.add_argument(
        "--device",
        default=DEVICE,
        help="cpu, cuda, or auto.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=INFERENCE_SIZE,
        help="Input resolution for YOLO inference (default 640).",
    )
    parser.add_argument(
        "--trails",
        action="store_true",
        help="Enable centroid motion breadcrumb trails (disabled by default for a clean view).",
    )
    parser.add_argument(
        "--long-distance",
        action="store_true",
        help="Use higher resolution and lower confidence for distant people.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Run inference every Nth video frame and reuse the latest boxes (default: 1).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Skip the OpenCV window (still image only).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        device = resolve_device(args.device)
        if args.long_distance:
            args.conf = min(args.conf, LONG_DISTANCE_CONFIDENCE)
            args.imgsz = max(args.imgsz, LONG_DISTANCE_INFERENCE_SIZE)
        if args.stride < 1:
            raise ValueError("--stride must be at least 1.")
        if args.no_display and args.image is None:
            raise ValueError("--no-display is only valid with --image.")
        model = YOLO(args.model)
        if args.image is not None:
            run_image(
                model,
                args.image,
                args.conf,
                args.iou,
                device,
                show_window=not args.no_display,
                imgsz=args.imgsz,
                draw_trails=args.trails,
                stride=args.stride,
            )
        else:
            run_stream(
                model,
                parse_source(args.source),
                args.conf,
                args.iou,
                device,
                imgsz=args.imgsz,
                draw_trails=args.trails,
            )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
