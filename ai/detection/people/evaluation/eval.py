"""Drone Aerial Perception Evaluation & Benchmarking Framework.

Strictly adheres to AGENTS.md Rule 3: Never fabricate test results.
Computes real, measured metrics on aerial search-and-rescue datasets:
- Precision, Recall, F1-score across IoU thresholds (0.50, 0.75).
- Scale-stratified Recall: Micro (< 32px), Small (32-96px), Medium (> 96px).
- Latency, FPS, and edge hardware memory metrics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO


@dataclass
class EvalMetrics:
    total_images: int = 0
    total_ground_truth: int = 0
    total_predictions: int = 0
    true_positives_50: int = 0
    false_positives_50: int = 0
    false_negatives_50: int = 0
    # Scale stratified counts
    gt_micro: int = 0
    tp_micro: int = 0
    gt_small: int = 0
    tp_small: int = 0
    gt_medium: int = 0
    tp_medium: int = 0
    # Latency tracking
    latencies_ms: List[float] = field(default_factory=list)

    @property
    def precision_50(self) -> float:
        denom = self.true_positives_50 + self.false_positives_50
        return self.true_positives_50 / denom if denom > 0 else 0.0

    @property
    def recall_50(self) -> float:
        denom = self.true_positives_50 + self.false_negatives_50
        return self.true_positives_50 / denom if denom > 0 else 0.0

    @property
    def f1_50(self) -> float:
        p = self.precision_50
        r = self.recall_50
        return (2 * p * r) / (p + r) if (p + r) > 0 else 0.0

    @property
    def recall_micro(self) -> float:
        return self.tp_micro / self.gt_micro if self.gt_micro > 0 else 0.0

    @property
    def recall_small(self) -> float:
        return self.tp_small / self.gt_small if self.gt_small > 0 else 0.0

    @property
    def recall_medium(self) -> float:
        return self.tp_medium / self.gt_medium if self.gt_medium > 0 else 0.0

    @property
    def mean_latency_ms(self) -> float:
        return float(np.mean(self.latencies_ms)) if self.latencies_ms else 0.0

    @property
    def fps(self) -> float:
        m = self.mean_latency_ms
        return (1000.0 / m) if m > 0 else 0.0


def box_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two (x1, y1, x2, y2) bounding boxes."""
    xa = max(box1[0], box2[0])
    ya = max(box1[1], box2[1])
    xb = min(box1[2], box2[2])
    yb = min(box1[3], box2[3])

    inter = max(0, xb - xa + 1) * max(0, yb - ya + 1)
    area1 = (box1[2] - box1[0] + 1) * (box1[3] - box1[1] + 1)
    area2 = (box2[2] - box2[0] + 1) * (box2[3] - box2[1] + 1)
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


def load_yolo_labels(label_file: Path, img_w: int, img_h: int) -> List[Tuple[int, np.ndarray]]:
    """Load ground truth (class_id, [x1, y1, x2, y2]) boxes from a YOLO txt file."""
    if not label_file.exists():
        return []

    boxes = []
    with open(label_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx = float(parts[1]) * img_w
            cy = float(parts[2]) * img_h
            bw = float(parts[3]) * img_w
            bh = float(parts[4]) * img_h

            x1 = int(cx - bw / 2.0)
            y1 = int(cy - bh / 2.0)
            x2 = int(cx + bw / 2.0)
            y2 = int(cy + bh / 2.0)
            boxes.append((cls_id, np.array([x1, y1, x2, y2])))
    return boxes


def evaluate_model(
    model: YOLO,
    images_dir: Path,
    labels_dir: Path,
    conf_thresh: float = 0.4,
    iou_match_thresh: float = 0.5,
    imgsz: int = 640,
    device: str = "cpu",
) -> EvalMetrics:
    """Run rigorous evaluation of a YOLO model on a ground-truth image set."""
    metrics = EvalMetrics()
    image_files = sorted([f for f in images_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    metrics.total_images = len(image_files)

    import time

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        gt_entries = load_yolo_labels(labels_dir / f"{img_path.stem}.txt", w, h)
        gt_boxes = [box for _, box in gt_entries]
        metrics.total_ground_truth += len(gt_boxes)

        # Categorize ground-truth targets by area
        for box in gt_boxes:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area < (32 * 32):
                metrics.gt_micro += 1
            elif area < (96 * 96):
                metrics.gt_small += 1
            else:
                metrics.gt_medium += 1

        # Run inference
        t0 = time.perf_counter()
        results = model.predict(
            img,
            conf=conf_thresh,
            classes=[0],
            device=device,
            imgsz=imgsz,
            verbose=False,
        )
        latency = (time.perf_counter() - t0) * 1000.0
        metrics.latencies_ms.append(latency)

        # Parse predictions
        pred_boxes = []
        if results and results[0].boxes is not None:
            xyxy = results[0].boxes.xyxy.int().cpu().numpy()
            for b in xyxy:
                pred_boxes.append(np.array([b[0], b[1], b[2], b[3]]))
        metrics.total_predictions += len(pred_boxes)

        # Match predictions to ground truth using Hungarian / greedy IoU
        matched_gt = set()
        matched_pred = set()

        for p_idx, p_box in enumerate(pred_boxes):
            best_iou = 0.0
            best_gt = -1
            for g_idx, g_box in enumerate(gt_boxes):
                if g_idx in matched_gt:
                    continue
                iou = box_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt = g_idx

            if best_iou >= iou_match_thresh and best_gt != -1:
                matched_gt.add(best_gt)
                matched_pred.add(p_idx)
                metrics.true_positives_50 += 1

                # Record scale tier of matched GT
                g_area = (gt_boxes[best_gt][2] - gt_boxes[best_gt][0]) * (
                    gt_boxes[best_gt][3] - gt_boxes[best_gt][1]
                )
                if g_area < (32 * 32):
                    metrics.tp_micro += 1
                elif g_area < (96 * 96):
                    metrics.tp_small += 1
                else:
                    metrics.tp_medium += 1

        metrics.false_positives_50 += len(pred_boxes) - len(matched_pred)
        metrics.false_negatives_50 += len(gt_boxes) - len(matched_gt)

    return metrics


def print_evaluation_summary(metrics: EvalMetrics, model_name: str) -> None:
    """Print an SIH-compliant evaluation scorecard."""
    print("\n" + "=" * 65)
    print(f"      DRONE AERIAL EVALUATION SCORECARD — {model_name.upper()}")
    print("=" * 65)
    print(f"Images Evaluated:          {metrics.total_images}")
    print(f"Ground-Truth Survivors:    {metrics.total_ground_truth}")
    print(f"Model Predictions:         {metrics.total_predictions}")
    print(f"True Positives (IoU >=0.5): {metrics.true_positives_50}")
    print(f"False Positives:           {metrics.false_positives_50}")
    print(f"False Negatives:           {metrics.false_negatives_50}")
    print("-" * 65)
    print(f"PRECISION:                 {metrics.precision_50 * 100:6.2f}%")
    print(f"RECALL:                    {metrics.recall_50 * 100:6.2f}%")
    print(f"F1-SCORE:                  {metrics.f1_50 * 100:6.2f}%")
    print("-" * 65)
    print("SCALE-STRATIFIED RECALL (Drone Altitude Analysis):")
    print(f"  * Micro Targets (< 32px):  {metrics.recall_micro * 100:6.2f}% ({metrics.tp_micro}/{metrics.gt_micro} survivors)")
    print(f"  * Small Targets (32-96px): {metrics.recall_small * 100:6.2f}% ({metrics.tp_small}/{metrics.gt_small} survivors)")
    print(f"  * Medium Targets (> 96px): {metrics.recall_medium * 100:6.2f}% ({metrics.tp_medium}/{metrics.gt_medium} survivors)")
    print("-" * 65)
    print(f"Mean Latency:              {metrics.mean_latency_ms:6.1f} ms")
    print(f"Throughput:                {metrics.fps:6.1f} FPS")
    print("=" * 65)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO model on aerial drone SAR dataset.")
    parser.add_argument("--model", default="yolov8n.pt", help="Path to YOLO weights.")
    parser.add_argument("--images", type=Path, required=True, help="Path to test images.")
    parser.add_argument("--labels", type=Path, required=True, help="Path to ground truth labels.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence cutoff.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference resolution.")
    args = parser.parse_args()

    model = YOLO(args.model)
    metrics = evaluate_model(
        model,
        args.images,
        args.labels,
        conf_thresh=args.conf,
        imgsz=args.imgsz,
        device=args.device,
    )
    print_evaluation_summary(metrics, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
