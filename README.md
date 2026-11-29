# SIH-HACKATHON-2026

Autonomous disaster-response drone perception — **Phase 2: people detection & tracking**.

Read `AGENTS.md` before changing architecture or adding later-phase features.


| Package | Version | Purpose |
|---------|---------|---------|
| ultralytics | 8.4.135 | YOLO model inference + built‑in ByteTrack tracker |
| opencv-python | 5.0.0.93 | Image/video handling |
| numpy | 2.5.2 | Numerical operations |
| torch | 2.13.0 | PyTorch backend for YOLO |
| lap | 0.5.13 | Linear assignment solver used by ByteTrack |

*These exact versions have been tested together; changing them may require re‑validation.*

Python 3.13 is the project interpreter (a `.venv` in this folder).

```text
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run person detection

Webcam:

```text
python ai\detection\detect_people.py
```


Video file:

```text
python ai\detection\detect_people.py --source path\to\video.mp4
```

Still image:

```text
python ai\detection\detect_people.py --image path\to\photo.jpg
```

Press `q` to close the live window.

Details, limits, and test notes: `ai/detection/README.md`.
