from ultralytics import YOLO
import cv2
import time


# -----------------------------
# Configuration
# -----------------------------

MODEL_PATH = "yolo11n.pt"
CONFIDENCE_THRESHOLD = 0.5

# 0 = default webcam
SOURCE = 0


# -----------------------------
# Load YOLO model
# -----------------------------

model = YOLO(MODEL_PATH)


# -----------------------------
# Open video source
# -----------------------------

cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    print("ERROR: Could not open video source.")
    exit()


# -----------------------------
# FPS variables
# -----------------------------

prev_time = 0


# -----------------------------
# Main detection loop
# -----------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read frame.")
        break

    # Run YOLO inference
    results = model(
    frame,
    conf=CONFIDENCE_THRESHOLD,
    device=0,
    verbose=False
)

    # Get the first result
    result = results[0]

    # Process detections
    for box in result.boxes:

        # Class ID
        class_id = int(box.cls[0])

        # Class name
        class_name = model.names[class_id]

        # Confidence
        confidence = float(box.conf[0])

        # Bounding box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # We currently care only about people
        if class_name == "person":

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Label
            label = f"Person {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # -----------------------------
    # Calculate FPS
    # -----------------------------

    current_time = time.time()

    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # -----------------------------
    # Display
    # -----------------------------

    cv2.imshow("SIH SAR - People Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# -----------------------------
# Cleanup
# -----------------------------

cap.release()
cv2.destroyAllWindows()