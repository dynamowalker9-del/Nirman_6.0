"""Phase 1 people-detection settings.

Keep machine-specific paths out of this file. Model weights are downloaded
into the working directory by Ultralytics on first run and are gitignored.
"""

from pathlib import Path

# Ultralytics YOLO checkpoint.
MODEL_NAME = "yolo26n.pt"

# Only the COCO "person" class is used in Phase 1 & 2.
TARGET_CLASS_NAME = "person"

# Optimal aerial detection confidence threshold (captures distant/oblique survivors)
CONFIDENCE_THRESHOLD = 0.10
IOU_THRESHOLD = 0.15
LONG_DISTANCE_CONFIDENCE = 0.10

# "cpu", "cuda", or "auto" (CUDA if torch can see a GPU, otherwise CPU).
DEVICE = "cpu"

# Default video source: uses phase-3.mp4 if present in the working directory, else webcam 0
DEFAULT_SOURCE = "phase3.mp4" if Path("phase3.mp4").exists() else 0

WINDOW_NAME = "SIH SAR — Person Detection & Tracking"

# -----------------------------
# Tracking Settings (Phase 2)
# -----------------------------
TRACKER_TYPE = "bytetrack"
TRACK_THRESH = 0.5
MATCH_THRESH = 0.8
TRACK_BUFFER = 30  # Frames to preserve lost tracks through smoke/debris occlusion

# Visuals & Analytics
DRAW_TRAILS = True  # Disabled: keep screen clean with boxes and labels only
MAX_TRAIL_LENGTH = 30  # Number of historical centroid points for movement breadcrumbs
INFERENCE_SIZE = 640

   # Standardized YOLO input dimension for consistent inference
LONG_DISTANCE_INFERENCE_SIZE = 1536  # Better visibility for small, distant people
