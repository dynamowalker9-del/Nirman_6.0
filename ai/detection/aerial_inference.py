"""High-Resolution Tiled / Sliced Aerial Inference (SAHI) for Drone SAR.

Optimized for high-throughput edge processing:
1. Batched Forward Pass: All image slices processed in a single vectorized YOLO batch.
2. OpenCV C++ NMS: Near-instant cross-tile deduplication using cv2.dnn.NMSBoxes.
3. Slice Geometry Caching: Grid computed once per video stream rather than per frame.
4. Temporal Frame Stride (--stride): Multiplies stream FPS by running tiled inference on keyframes.
5. High-Contrast HUD: Live survivor count, tile breakdown, and latency overlay.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    from config import (
        CONFIDENCE_THRESHOLD,
        DEVICE,
        INFERENCE_SIZE,
        IOU_THRESHOLD,
        MODEL_NAME,
        WINDOW_NAME,
    )
    from tracker import SurvivorTracker
except ImportError:
    from ai.detection.config import (
        CONFIDENCE_THRESHOLD,
        DEVICE,
        INFERENCE_SIZE,
        IOU_THRESHOLD,
        MODEL_NAME,
        WINDOW_NAME,
    )
    from ai.detection.tracker import SurvivorTracker

try:
    from display import fit_frame_to_display
except ImportError:
    from ai.detection.display import fit_frame_to_display


def calculate_slice_regions(
    image_width: int,
    image_height: int,
    tile_width: int = 640,
    tile_height: int = 640,
    overlap_ratio: float = 0.15,
) -> List[Tuple[int, int, int, int]]:
    """Generate (x1, y1, x2, y2) bounding slices across a high-res frame."""
    if image_width <= tile_width and image_height <= tile_height:
        return [(0, 0, image_width, image_height)]

    step_x = max(1, int(tile_width * (1.0 - overlap_ratio)))
    step_y = max(1, int(tile_height * (1.0 - overlap_ratio)))

    x_starts = list(range(0, max(1, image_width - tile_width + 1), step_x))
    if not x_starts or x_starts[-1] + tile_width < image_width:
        x_starts.append(max(0, image_width - tile_width))

    y_starts = list(range(0, max(1, image_height - tile_height + 1), step_y))
    if not y_starts or y_starts[-1] + tile_height < image_height:
        y_starts.append(max(0, image_height - tile_height))

    regions = []
    for ys in sorted(set(y_starts)):
        for xs in sorted(set(x_starts)):
            regions.append((xs, ys, min(xs + tile_width, image_width), min(ys + tile_height, image_height)))

    return regions


def nms_fast(
    boxes: List[Tuple[int, int, int, int, float]],
    iou_threshold: float = 0.45,
) -> List[Tuple[int, int, int, int, float]]:
    """High-speed Non-Maximum Suppression using OpenCV C++ backend."""
    if not boxes:
        return []

    # OpenCV NMS expects [x, y, w, h] boxes and float scores
    cv_boxes = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]
    scores = [float(b[4]) for b in boxes]

    indices = cv2.dnn.NMSBoxes(
        bboxes=cv_boxes,
        scores=scores,
        score_threshold=0.0,
        nms_threshold=iou_threshold,
    )
    if len(indices) == 0:
        return []

    return [boxes[i] for i in indices.flatten()]


def predict_tiled(
    model: YOLO,
    frame: np.ndarray,
    conf: float = CONFIDENCE_THRESHOLD,
    iou: float = IOU_THRESHOLD,
    device: str = "cpu",
    tile_size: int = 640,
    overlap_ratio: float = 0.15,
    slices: Optional[List[Tuple[int, int, int, int]]] = None,
    include_full_frame: bool = False,
) -> List[Tuple[int, int, int, int, float]]:
    """Run batched tiled inference to detect tiny survivors in high-resolution frames.

    Args:
        model: Ultralytics YOLO instance.
        frame: Full resolution BGR frame (e.g. 1080p, 4K).
        conf: Confidence cutoff.
        iou: NMS IoU threshold.
        device: 'cpu' or 'cuda'.
        tile_size: Square tile dimension.
        overlap_ratio: Overlap fraction between adjacent tiles.
        slices: Precalculated slice coordinates (avoids per-frame geometry recalculation).
        include_full_frame: Also run one downscaled global pass.

    Returns:
        List of merged (x1, y1, x2, y2, confidence) boxes in global coordinates.
    """
    h, w = frame.shape[:2]
    raw_detections: List[Tuple[int, int, int, int, float]] = []

    # Use cached slices or compute once
    if slices is None:
        slices = calculate_slice_regions(w, h, tile_size, tile_size, overlap_ratio)

    # 1. Prepare batch of all tiles in memory
    tiles = [frame[sy1:sy2, sx1:sx2] for sx1, sy1, sx2, sy2 in slices]

    # Optional: include global downsampled frame into the batch
    if include_full_frame and (w > tile_size or h > tile_size):
        tiles.append(frame)

    # 2. Vectorized Batched Forward Pass
    batch_results = model.predict(
        tiles,
        conf=conf,
        iou=iou,
        device=device,
        classes=[0],
        imgsz=tile_size,
        verbose=False,
    )

    # 3. Translate tile predictions back to global coordinates
    tile_results = batch_results[: len(slices)]
    for (sx1, sy1, _, _), res in zip(slices, tile_results):
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.int().cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for b, c in zip(xyxy, confs):
                raw_detections.append((int(b[0]) + sx1, int(b[1]) + sy1, int(b[2]) + sx1, int(b[3]) + sy1, float(c)))

    # Global pass results if included
    if include_full_frame and len(batch_results) > len(slices):
        global_res = batch_results[-1]
        if global_res.boxes is not None and len(global_res.boxes) > 0:
            xyxy = global_res.boxes.xyxy.int().cpu().numpy()
            confs = global_res.boxes.conf.cpu().numpy()
            for b, c in zip(xyxy, confs):
                raw_detections.append((int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(c)))

    # 4. Fast C++ Non-Maximum Suppression
    return nms_fast(raw_detections, iou_threshold=iou)


def run_aerial_image(
    model: YOLO,
    image_path: Path,
    conf: float = CONFIDENCE_THRESHOLD,
    iou: float = IOU_THRESHOLD,
    device: str = "cpu",
    tile_size: int = 640,
    overlap_ratio: float = 0.25,
    show_window: bool = True,
) -> List[Tuple[int, int, int, int, float, int]]:
    """Execute batched tiled aerial inference on a still photo."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Could not load image: {image_path}")

    start_t = time.perf_counter()
    detections = predict_tiled(
        model,
        frame,
        conf=conf,
        iou=iou,
        device=device,
        tile_size=tile_size,
        overlap_ratio=overlap_ratio,
        include_full_frame=True,
    )
    latency_ms = (time.perf_counter() - start_t) * 1000.0

    tracked = [(d[0], d[1], d[2], d[3], d[4], idx + 1) for idx, d in enumerate(detections)]

    tracker = SurvivorTracker(draw_trails=False)
    tracker.update(tracked)
    tracker.draw(frame, tracked)

    # Draw HUD Banner
    h, w = frame.shape[:2]
    hud_h = 58
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    hud_text = (
        f"AERIAL TILED SAR   |   Survivors: {len(tracked)}   |   "
        f"Latency: {latency_ms:.1f} ms   |   Res: {w}x{h} (Tiles: {tile_size}px)"
    )
    cv2.circle(frame, (18, hud_h // 2), 7, (0, 200, 255), -1)
    cv2.putText(
        frame,
        hud_text,
        (36, int(hud_h * 0.66)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    print(
        f"[AERIAL INFERENCE] Image: {image_path.name} | Res: {w}x{h} | "
        f"Survivors Detected: {len(tracked)} | Latency: {latency_ms:.1f}ms"
    )
    for t in tracked:
        box_area = (t[2] - t[0]) * (t[3] - t[1])
        print(f"  Survivor #{t[5]:03d} conf={t[4]:.3f} box=({t[0]},{t[1]},{t[2]},{t[3]}) area={box_area}px^2")

    if show_window:
        cv2.imshow("SIH SAR — Aerial Tiled Inference", frame)
        print("Press any key to close the window.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return tracked


def run_aerial_stream(
    model: YOLO,
    source: int | str,
    conf: float = CONFIDENCE_THRESHOLD,
    iou: float = IOU_THRESHOLD,
    device: str = "cpu",
    tile_size: int = 640,
    overlap_ratio: float = 0.15,
    stride: int = 1,
) -> None:
    """Execute high-speed batched tiled aerial inference on video streams."""
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    # Set buffer size to minimize video latency
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    window_name = "SIH SAR — Aerial Tiled Stream"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    tracker = SurvivorTracker(draw_trails=False)
    last_tick = time.perf_counter()
    fps = 0.0
    frame_id = 0
    cached_slices: Optional[List[Tuple[int, int, int, int]]] = None
    latest_tracked: List[Tuple[int, int, int, int, float, int]] = []
    latency_ms = 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            h, w = frame.shape[:2]

            # Cache slice coordinates once
            if cached_slices is None:
                cached_slices = calculate_slice_regions(w, h, tile_size, tile_size, overlap_ratio)
                print(f"[AERIAL STREAM] Video Resolution: {w}x{h} | Slices per pass: {len(cached_slices)} | Stride: {stride}")

            # Run inference on keyframes according to stride
            if frame_id % stride == 0:
                infer_start = time.perf_counter()
                detections = predict_tiled(
                    model,
                    frame,
                    conf=conf,
                    iou=iou,
                    device=device,
                    tile_size=tile_size,
                    overlap_ratio=overlap_ratio,
                    slices=cached_slices,
                    include_full_frame=False,
                )
                latency_ms = (time.perf_counter() - infer_start) * 1000.0
                latest_tracked = [(d[0], d[1], d[2], d[3], d[4], idx + 1) for idx, d in enumerate(detections)]
                tracker.update(latest_tracked)

            # Render tracked boxes onto the frame
            tracker.draw(frame, latest_tracked)

            # Timing & Display FPS
            now = time.perf_counter()
            dt = now - last_tick
            last_tick = now
            if dt > 0:
                fps = 1.0 / dt

            # Draw HUD
            hud_h = 42
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, hud_h), (20, 20, 20), cv2.FILLED)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

            hud_text = (
                f"AERIAL TILED SAR   |   Survivors: {len(latest_tracked)} in view   |   "
                f"FPS: {fps:.1f}   |   Infer: {latency_ms:.1f}ms   |   Slices: {len(cached_slices)}"
            )
            cv2.circle(frame, (16, hud_h // 2), 6, (0, 255, 128), -1)
            cv2.putText(
                frame,
                hud_text,
                (30, int(hud_h * 0.65)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, fit_frame_to_display(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_id += 1
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="High-Speed Tiled Aerial Inference for Drone SAR.")
    parser.add_argument("--source", default=None, help="Video file path or webcam index.")
    parser.add_argument("--image", type=Path, default=None, help="High-resolution aerial image path.")
    parser.add_argument("--model", default=MODEL_NAME, help="YOLO weights file.")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD, help="NMS IoU threshold.")
    parser.add_argument("--device", default=DEVICE, help="cpu or cuda.")
    parser.add_argument("--tile-size", type=int, default=640, help="Tile resolution (default 640).")
    parser.add_argument("--overlap", type=float, default=0.15, help="Tile overlap ratio (default 0.15).")
    parser.add_argument("--stride", type=int, default=2, help="Frame stride for video (1=all frames, 2=double FPS, 3=triple FPS).")
    parser.add_argument("--no-display", action="store_true", help="Run headlessly (image mode).")
    args = parser.parse_args()

    if args.source is None and args.image is None:
        print("Error: Specify either --source <video> or --image <image_path>")
        return 1

    model = YOLO(args.model)
    resolved_device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    if args.image is not None:
        run_aerial_image(
            model,
            args.image,
            conf=args.conf,
            iou=args.iou,
            device=resolved_device,
            tile_size=args.tile_size,
            overlap_ratio=args.overlap,
            show_window=not args.no_display,
        )
    else:
        source_val = int(args.source) if isinstance(args.source, str) and args.source.isdigit() else args.source
        run_aerial_stream(
            model,
            source_val,
            conf=args.conf,
            iou=args.iou,
            device=resolved_device,
            tile_size=args.tile_size,
            overlap_ratio=args.overlap,
            stride=args.stride,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
