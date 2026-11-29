# Phase 1 — People Detection

## Purpose

Detect **people** in RGB camera or video frames using local YOLO inference.
Draw bounding boxes, confidence scores, and live FPS / inference latency.

This is Phase 1 only. It does not track identities, fuse thermal, geolocate,
or connect to a flight stack.

## Inputs

- Webcam index (default `0`)
- Video file path (`--source path/to/video.mp4`)
- Still image (`--image path/to/frame.jpg`)

## Outputs

- OpenCV window with:
  - green boxes on the `person` class
  - confidence on each box
  - HUD: person count, FPS, inference time (ms), device
- For `--image`, the same numbers are also printed to the console

## Dependencies

- Python 3.13 (project `.venv`)
- `ultralytics`, `opencv-python`, `numpy`, `torch` (installed locally)
- COCO-pretrained `yolov8n.pt` (downloaded on first run; not committed)

No cloud inference APIs.

## Algorithm

1. Read a frame with OpenCV.
2. Run YOLO `predict` on that frame, restricted to class `person`.
3. Convert boxes to pixel coordinates and confidence.
4. Overlay boxes and timing, then display.

## Configuration

See `config.py`:

- `MODEL_NAME`
- `CONFIDENCE_THRESHOLD`
- `IOU_THRESHOLD`
- `DEVICE` (`auto` / `cpu` / `cuda`)
- `DEFAULT_SOURCE`

CLI flags override config: `--source`, `--image`, `--model`, `--conf`, `--iou`, `--device`.

## Limitations

- Uses a general COCO person detector, not a disaster-scene / aerial-tuned model.
- Small, occluded, lying, or distant people will often be missed.
- Current environment PyTorch may be CPU-only even if a GPU is present.
- FPS here is end-to-end display loop rate, not a published accuracy metric.
- This is **not** survivor confirmation, medical assessment, or tracking.

## Testing method

Normal:

- Webcam, clear lighting, one person in frame.
- Still image that clearly contains a person (`--image`).

Difficult (later, once the basic loop is stable):

- Low light, distance, occlusion, motion blur.

Do not report precision / recall / mAP unless those are measured on a labeled set.

## Run

From the repo root, with the project venv active:

```text
.venv\Scripts\activate
python ai\detection\detect_people.py
```

Quit the live window with `q`.

Headless still-image run (no window):

```text
python ai\detection\detect_people.py --image path\to\photo.jpg --no-display
```
python ai/detection/aerial_inference.py --source 0 --model yolov8n.pt
python ai/detection/aerial_inference.py --source path/to/video.mp4 --model yolov8n.pt