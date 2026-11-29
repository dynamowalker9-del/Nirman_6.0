"""Aerial Drone SAR YOLO Training & Fine-Tuning Pipeline.

Configures drone-specific data augmentations:
- 360-degree rotation invariance (nadir drone perspectives have no canonical 'up').
- Scale jittering emphasizing micro and small survivor targets.
- Perspective distortion for oblique gimbal camera angles (30-60 deg).
- HSV lighting jitter simulating smoke, dust, and harsh outdoor shadows.
- Automated ONNX export for edge companion computers (Jetson / Raspberry Pi).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def train_aerial_model(
    data_yaml: Path,
    base_model: str = "yolov8n.pt",
    epochs: int = 50,
    batch_size: int = 16,
    imgsz: int = 640,
    device: str = "auto",
    project_dir: Path = Path("runs/train_aerial"),
    run_name: str = "sar_drone_yolo",
    export_onnx: bool = True,
) -> Path:
    """Train or fine-tune YOLO on an aerial drone dataset.

    Args:
        data_yaml: Path to dataset YAML configuration.
        base_model: Pretrained weights to start from (e.g. yolov8n.pt).
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        imgsz: Training image dimension.
        device: 'cpu', 'cuda', '0', or 'auto'.
        project_dir: Save directory for checkpoints and metrics.
        run_name: Experiment identifier.
        export_onnx: Whether to export best weights to ONNX format.

    Returns:
        Path to best saved weights.
    """
    if device == "auto":
        resolved_device = "0" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device

    print("=" * 60)
    print("      INITIALIZING DRONE SAR MODEL TRAINING")
    print("=" * 60)
    print(f"Base Weights:      {base_model}")
    print(f"Dataset YAML:      {data_yaml}")
    print(f"Device:            {resolved_device}")
    print(f"Epochs:            {epochs}  |  Batch: {batch_size}  |  Resolution: {imgsz}")
    print("Augmentations:     Drone-specific (Rotations=180 deg, Scale=0.5, Perspective)")
    print("=" * 60)

    model = YOLO(base_model)

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=resolved_device,
        project=str(project_dir),
        name=run_name,
        # Drone-specific augmentations
        degrees=180.0,      # Full rotation invariance for top-down drone view
        scale=0.5,          # Strong scale jitter to learn tiny/distant victims
        perspective=0.0005, # Simulates oblique drone gimbal viewing angles
        flipud=0.5,         # Vertical flips valid for top-down nadir aerial views
        fliplr=0.5,         # Horizontal flips
        mosaic=1.0,         # Multi-image context mosaic
        mixup=0.1,          # Survivor occlusion blending
        hsv_h=0.015,        # Hue jitter (smoke/dust)
        hsv_s=0.7,          # Saturation jitter (sun glare)
        hsv_v=0.4,          # Value jitter (shadows and night transitions)
        save=True,
        save_period=10,
        exist_ok=True,
        verbose=True,
    )

    best_weights = project_dir / run_name / "weights" / "best.pt"
    print(f"\nTraining completed! Best weights saved to: {best_weights}")

    if export_onnx and best_weights.exists():
        print("Exporting best model to ONNX format for on-device edge deployment...")
        best_model = YOLO(best_weights)
        onnx_path = best_model.export(format="onnx", opset=12, dynamic=False)
        print(f"ONNX model ready for edge companion computer: {onnx_path}")

    return best_weights


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/Fine-Tune YOLO on Drone SAR Dataset.")
    parser.add_argument("--data", type=Path, required=True, help="Path to aerial dataset YAML.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model weights.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, 0.")
    parser.add_argument("--no-onnx", action="store_true", help="Skip ONNX export.")
    args = parser.parse_args()

    train_aerial_model(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        export_onnx=not args.no_onnx,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
