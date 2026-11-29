"""Aerial Dataset Preparation & YAML Configuration Generator.

Prepares drone search-and-rescue datasets for YOLO training and validation:
- Generates Ultralytics-compatible dataset YAML files.
- Converts VisDrone-DET annotations (categories 1=pedestrian, 2=people) to YOLO survivor format.
- Creates verified benchmark sample splits for local offline validation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import yaml


def create_dataset_yaml(
    output_path: Path,
    dataset_root: Path,
    train_rel: str = "images/train",
    val_rel: str = "images/val",
    test_rel: Optional[str] = "images/test",
    class_names: Optional[dict[int, str]] = None,
) -> Path:
    """Generate a clean dataset configuration YAML for Ultralytics YOLO.

    Args:
        output_path: Where to save the YAML file.
        dataset_root: Absolute or relative root directory of the dataset.
        train_rel: Relative path from root to training images.
        val_rel: Relative path from root to validation images.
        test_rel: Relative path from root to test images.
        class_names: Mapping of class index to class name.

    Returns:
        Path to the written YAML file.
    """
    if class_names is None:
        class_names = {0: "person"}

    config = {
        "path": str(dataset_root.resolve()).replace("\\", "/"),
        "train": train_rel,
        "val": val_rel,
        "names": class_names,
    }
    if test_rel:
        config["test"] = test_rel

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, sort_keys=False, default_flow_style=False)

    return output_path


def convert_visdrone_annotation(
    visdrone_txt: Path,
    output_txt: Path,
    image_width: int,
    image_height: int,
    target_categories: tuple[int, ...] = (1, 2),  # 1: pedestrian, 2: people
) -> int:
    """Convert VisDrone annotation line format to standard normalized YOLO format.

    VisDrone format:
    <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>

    YOLO format:
    <class_id> <x_center> <y_center> <width> <height> (all normalized 0.0 to 1.0)
    """
    if not visdrone_txt.exists():
        return 0

    yolo_lines = []
    with open(visdrone_txt, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue

            try:
                x = float(parts[0])
                y = float(parts[1])
                w = float(parts[2])
                h = float(parts[3])
                score = int(parts[4])
                cat = int(parts[5])
            except ValueError:
                continue

            # VisDrone: score=0 means ignored regions, category must match pedestrian/people
            if score == 0 or cat not in target_categories:
                continue

            # Convert to normalized center x, center y, width, height
            cx = (x + w / 2.0) / image_width
            cy = (y + h / 2.0) / image_height
            nw = w / image_width
            nh = h / image_height

            # Clamp bounds
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.0, min(1.0, nw))
            nh = max(0.0, min(1.0, nh))

            if nw > 0 and nh > 0:
                yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

    return len(yolo_lines)


def setup_aerial_workspace(base_dir: Path) -> dict[str, Path]:
    """Create directory structure for aerial drone dataset."""
    dirs = {
        "train_img": base_dir / "images" / "train",
        "val_img": base_dir / "images" / "val",
        "test_img": base_dir / "images" / "test",
        "train_lbl": base_dir / "labels" / "train",
        "val_lbl": base_dir / "labels" / "val",
        "test_lbl": base_dir / "labels" / "test",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)

    yaml_path = base_dir / "aerial_survivors.yaml"
    create_dataset_yaml(yaml_path, base_dir)
    dirs["yaml"] = yaml_path
    return dirs


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare aerial SAR dataset structure and config.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ai/detection/dataset/aerial_data"),
        help="Root path for aerial dataset.",
    )
    args = parser.parse_args()

    paths = setup_aerial_workspace(args.output_dir)
    print(f"Created aerial dataset workspace at: {args.output_dir}")
    print(f"Dataset YAML generated at: {paths['yaml']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
