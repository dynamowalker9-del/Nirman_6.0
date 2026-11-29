# Vision Integration & UI Revamp

## Overview
This update transforms the DroneGuard command center with:
- Modern, responsive UI for `terminal.html`
- Live camera feed displaying via OpenCV
- Real-time person count badge
- Command box for launching detection scripts
- Integrated backend processing for vision stream

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   # Ensure opencv-python is listed
   ```

2. **Start the backend**:
   ```bash
   python DASHBOARD/server.py
   ```

3. **Open the UI**:
   - Open `terminal.html` in a browser (served via local HTTP if needed)

## Usage

- **Live Feed**: Automatically streams from webcam, shows person detections.
- **Person Count**: Real-time badge updates.
- **Command Box**: Input ID or "run detect people"/"run aerial detection" to trigger scripts.
- **Whitelist**: Predefined command set for security.

## Notes

- Ensure webcam is accessible.
- Vision feature toggled via `VISION_ENABLED` env var (default: enabled).
- For production, consider adding camera permission checks.