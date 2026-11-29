"""Dataset Annotation Validator & Scale Distribution Analyzer.

Validates YOLO-format annotations for drone aerial datasets:
- Checks coordinate normalization (0 <= x, y, w, h <= 1).
- Detects inverted/degenerate boxes and missing image-label pairs.
- Computes drone altitude scale distribution (Micro < 32px, Small 32-96px, Medium > 96px).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ValidationReport:
    total_images: int = 0
    total_labels: int = 0
    valid_boxes: int = 0
    corrupt_images: int = 0
    missing_labels: int = 0
    invalid_boxes: int = 0
    # Scale categories based on COCO / aerial drone definitions (in pixels relative to 640x640 baseline)
    micro_boxes: int = 0   # < 32px (< 1024 px^2)
    small_boxes: int = 0   # 32 - 96px (1024 - 9216 px^2)
    medium_boxes: int = 0  # > 96px (> 9216 px^2)
    class_counts: Dict[int, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.corrupt_images == 0 and self.invalid_boxes == 0


def validate_yolo_dataset(
    images_dir: Path,
    labels_dir: Path,
    expected_classes: Optional[List[int]] = None,
    image_exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
) -> ValidationReport:
    """Validate a folder of images and YOLO-formatted labels.

    Args:
        images_dir: Directory containing images.
        labels_dir: Directory containing .txt annotation files.
        expected_classes: List of allowed class integers (default: [0] for person).
        image_exts: Tuple of valid image file extensions.

    Returns:
        ValidationReport dataclass containing statistics and error logs.
    """
    if expected_classes is None:
        expected_classes = [0]

    report = ValidationReport()
    image_files = [f for f in images_dir.iterdir() if f.is_file() and f.suffix.lower() in image_exts]
    report.total_images = len(image_files)

    for img_path in image_files:
        # 1. Verify image can be decoded
        img = cv2.imread(str(img_path))
        if img is None:
            report.corrupt_images += 1
            report.errors.append(f"Corrupt image file: {img_path.name}")
            continue

        h_px, w_px = img.shape[:2]

        # 2. Check for label file
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            report.missing_labels += 1
            continue

        report.total_labels += 1

        # 3. Inspect label annotations
        with open(label_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]

        for line_num, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                report.invalid_boxes += 1
                report.errors.append(
                    f"{label_path.name}:{line_num} Invalid field count ({len(parts)} expected 5)"
                )
                continue

            try:
                cls_id = int(parts[0])
                cx = float(parts[1])
                cy = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
            except ValueError:
                report.invalid_boxes += 1
                report.errors.append(f"{label_path.name}:{line_num} Non-numeric coordinates")
                continue

            # Check class ID
            if cls_id not in expected_classes:
                report.invalid_boxes += 1
                report.errors.append(
                    f"{label_path.name}:{line_num} Unexpected class {cls_id} (expected {expected_classes})"
                )
                continue

            report.class_counts[cls_id] = report.class_counts.get(cls_id, 0) + 1

            # Check bounds: 0 <= cx, cy, bw, bh <= 1 and positive width/height
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                report.invalid_boxes += 1
                report.errors.append(
                    f"{label_path.name}:{line_num} Out of bounds box: ({cx:.3f}, {cy:.3f}, {bw:.3f}, {bh:.3f})"
                )
                continue

            report.valid_boxes += 1

            # Scale categorization in pixel dimension relative to actual image
            box_w_px = bw * w_px
            box_h_px = bh * h_px
            box_area = box_w_px * box_h_px

            if box_area < (32 * 32):
                report.micro_boxes += 1
            elif box_area < (96 * 96):
                report.small_boxes += 1
            else:
                report.medium_boxes += 1

    return report


def print_report(report: ValidationReport) -> None:
    """Print a clean diagnostic summary for SIH inspection."""
    print("=" * 60)
    print("      DRONE AERIAL DATASET VALIDATION REPORT")
    print("=" * 60)
    print(f"Total Images Scanned:     {report.total_images}")
    print(f"Total Label Files Found:  {report.total_labels}")
    print(f"Valid Bounding Boxes:     {report.valid_boxes}")
    print(f"Corrupt Images:           {report.corrupt_images}")
    print(f"Missing Labels:           {report.missing_labels}")
    print(f"Invalid Bounding Boxes:   {report.invalid_boxes}")
    print("-" * 60)
    print("Target Scale Distribution (Critical for Drone Altitude Tuning):")
    total_valid = max(1, report.valid_boxes)
    print(f"  * Micro Targets (< 32px):   {report.micro_boxes:5d} ({report.micro_boxes/total_valid*100:5.1f}%)")
    print(f"  * Small Targets (32-96px):  {report.small_boxes:5d} ({report.small_boxes/total_valid*100:5.1f}%)")
    print(f"  * Medium/Large (> 96px):    {report.medium_boxes:5d} ({report.medium_boxes/total_valid*100:5.1f}%)")
    print("-" * 60)
    print(f"Class Distribution: {report.class_counts}")
    print(f"Validation Status:  {'PASSED' if report.is_valid else 'FAILED'}")
    if report.errors:
        print("\nErrors Found (first 10):")
        for err in report.errors[:10]:
            print(f"  - {err}")
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate YOLO drone aerial dataset annotations.")
    parser.add_argument("--images", type=Path, required=True, help="Path to images folder.")
    parser.add_argument("--labels", type=Path, required=True, help="Path to labels folder.")
    parser.add_argument("--classes", type=int, nargs="+", default=[0], help="Expected class IDs.")
    args = parser.parse_args()

    if not args.images.is_dir() or not args.labels.is_dir():
        print("Error: images and labels paths must be valid directories.")
        return 1

    report = validate_yolo_dataset(args.images, args.labels, expected_classes=args.classes)
    print_report(report)
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
