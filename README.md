# HeadTrack: Vision-Based Head Tracking System for Games

HeadTrack is a real-time, vision-based head tracking application built with Python, OpenCV, and MediaPipe Face Mesh. It estimates 3D head pose (rotation and translation) in real time from a standard webcam and streams telemetry data over UDP to OpenTrack.

This setup enables seamless head-tracking in simulation games without requiring dedicated IR hardware or track clips. The application has been tested and verified on **F1 2020** and **Assetto Corsa** (compatible with titles supporting OpenTrack / FreeTrack protocols).

---

## Visual Demonstration

Below is the live tracker running side-by-side with OpenTrack, translating facial movements into virtual head pose in real time:

![HeadTrack and OpenTrack Integration](screenshoots/image.png)

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [OpenTrack Setup](#opentrack-setup)
- [F1 2020 Game Configuration](#f1-2020-game-configuration)
- [Usage and Controls](#usage-and-controls)
- [Configuration Parameters and Tuning](#configuration-parameters-and-tuning)
- [Troubleshooting and Common Issues](#troubleshooting-and-common-issues)
- [License](#license)
- [Contact](#contact)

---

## Overview

Traditional head tracking solutions often require specialized infrared sensors, LED clips, or expensive headgear. HeadTrack leverages computer vision and 3D facial landmark estimation to extract 3D head orientation and position from an ordinary RGB webcam feed, formatting and streaming the output directly into OpenTrack via local UDP packets.

---

## Key Features

- **Standard Webcam Compatible**: Runs on standard consumer webcams without proprietary tracking hardware or IR LEDs.
- **Multi-Axis Tracking Support**: Tracks rotational movements (Yaw, Pitch, Roll) and positional shifts (X, Y, Z).
- **Perspective-n-Point (PnP) Pose Estimation**: Accurately computes head rotation vectors and translation vectors using OpenCV's `solvePnP` and 3D face model points.
- **Jitter Filtering and Smoothing**: Integrated exponential moving average (EMA) smoothing algorithm to reduce sensor noise and maintain responsive motion.
- **One-Key Calibration**: Reset and zero the center reference point at any time during operation.
- **Direct OpenTrack UDP Integration**: Streams binary 6-double packets compatible with OpenTrack's UDP input protocol (`127.0.0.1:4242`).
- **Telemetry HUD and 3D Axis Projection**: Real-time display showing tracking metrics, frame rate (FPS), landmark markers, and projected 3D orientation axes.

---

## How It Works

The tracking pipeline processes video frames sequentially through the following stages:

1. **Video Capture and Preprocessing**: Captures camera frames and converts color space from BGR to RGB.
2. **Facial Landmark Extraction**: MediaPipe Face Mesh extracts 468 high-density facial landmark coordinates.
3. **2D-to-3D Correspondence Matching**: Six key facial points are mapped:
   - Nose tip (Landmark 4)
   - Chin (Landmark 152)
   - Left eye outer corner (Landmark 33)
   - Right eye outer corner (Landmark 263)
   - Left mouth corner (Landmark 61)
   - Right mouth corner (Landmark 291)
4. **Pose Computation (PnP)**: `cv2.solvePnP` solves for rotation vector (`rvec`) and translation vector (`tvec`) against a calibrated 3D generic facial model.
5. **Euler Angle Decomposition**: `cv2.Rodrigues` and `cv2.RQDecomp3x3` convert rotation matrices to Yaw, Pitch, and Roll angles.
6. **Exponential Smoothing and Zeroing**: Raw values are filtered with an adjustable smoothing coefficient and adjusted by the stored calibration offset.
7. **UDP Packet Streaming**: Transmits a 48-byte binary packet containing six double-precision floating-point numbers (`struct.pack('dddddd', yaw, pitch, roll, x, y, z)`) to the configured OpenTrack network port.

---

## System Requirements

- **Operating System**: Windows 10/11, Linux, or macOS
- **Python**: Version 3.8 to 3.12
- **Hardware**: Standard USB webcam or integrated laptop camera (720p at 30 FPS or higher recommended)
- **Third-Party Software**: [OpenTrack](https://github.com/opentrack/opentrack/releases) (for routing data into games)

---

## Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/HeadTrack.git
   cd HeadTrack
   ```

2. **Create a Virtual Environment (Recommended)**:
   ```bash
   python -m venv .venv
   
   # On Windows:
   .venv\Scripts\activate
   
   # On Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## OpenTrack Setup

To route tracking data from HeadTrack into games:

1. Download and install [OpenTrack](https://github.com/opentrack/opentrack/releases).
2. Launch OpenTrack and configure the following:
   - **Input**: Select `UDP over network`
   - Click the settings icon (wrench) next to Input and ensure the port is set to `4242`
   - **Output**: Select `freetrack 2.0 Enhanced` (enables TrackIR emulation recognized automatically by simulation games)
   - **Filter**: Set to `Accela`
3. Click **Start** in OpenTrack.
4. Run `main.py` in your terminal. The OpenTrack octopus icon will begin moving in response to your head motion.

---

## F1 2020 Game Configuration

To integrate head tracking and telemetry with **F1 2020** (and other Codemasters F1 titles):

### 1. In-Game Telemetry Configuration

Navigate to the game settings menu:
`Game Options` -> `Settings` -> `Telemetry Settings`

Configure the parameters as follows:

| Setting | Value | Description |
|---|---|---|
| **UDP Telemetry** | `On` | Enables the game to broadcast and process telemetry data over UDP. |
| **UDP Broadcast Mode** | `Off` | Disables network-wide broadcast; sends data directly to the local target address. |
| **UDP IP Address** | `127.0.0.1` | Must match the target IP specified in your script configuration. |
| **UDP Port** | `20777` | The target telemetry port for F1 2020. |
| **UDP Send Rate** | `20Hz` or `60Hz` | Determines packet transmission frequency. |
| **UDP Format** | `2020` | Packet structure version for F1 2020. |
| **Your Telemetry** | `Restricted` or `Public` | Telemetry visibility settings. |

Below is the corresponding in-game configuration screen:

![F1 2020 Telemetry Settings](screenshoots/f1_telemetry_settings.png)

### 2. Camera Configuration

Head tracking in F1 2020 is designed specifically for cockpit view:

1. Go to `Game Options` -> `Settings` -> `Camera Customisation`.
2. Select **Cockpit View**.
3. (Optional) Reduce or disable **Look to Apex** so your physical head rotation fully controls the view without artificial camera offsets.

---

## Usage and Controls

Start the tracking script:

```bash
python main.py
```

### Hotkeys and Controls

| Key | Action | Description |
|---|---|---|
| `C` | Calibrate / Recenter | Sets the current head position as the zero origin point. |
| `Q` or `ESC` | Exit | Closes camera stream, releases UDP socket, and terminates the application. |

---

## Configuration Parameters and Tuning

All operational parameters are located at the beginning of [main.py](main.py). Modifying these variables directly adjusts tracking behavior, responsiveness, and networking.

### Network Settings

- **`OPENTRACK_IP`** (default: `"127.0.0.1"`):
  - **Purpose**: Target IP address where OpenTrack is listening for UDP packets.
  - **Effect of Change**: If OpenTrack runs on the same PC, leave as `"127.0.0.1"`. If streaming across a dual-PC setup, set this to the local network IP of the gaming PC (e.g., `"192.168.1.50"`). Entering an invalid IP prevents OpenTrack from receiving data.

- **`OPENTRACK_PORT`** (default: `4242`):
  - **Purpose**: Network port for UDP packet transmission.
  - **Effect of Change**: Must match the port configured in OpenTrack under `UDP over network` settings. Mismatching ports causes OpenTrack to report zero incoming tracker data.

### Filter and Sensitivity Settings

- **`SMOOTHING`** (default: `0.20`):
  - **Purpose**: Exponential Moving Average (EMA) smoothing factor (`new_value = alpha * current + (1 - alpha) * previous`).
  - **Effect of Change**:
    - **Increasing (0.30 - 0.70)**: Produces lower latency and faster motion response, but increases sensitivity to camera sensor noise and slight micro-jitter.
    - **Decreasing (0.05 - 0.15)**: Delivers exceptionally smooth camera motion, but introduces noticeable input delay during rapid head turns.

- **`MAP_YAW_SENSITIVE`** (default: `True`):
  - **Purpose**: Enables non-linear, clamped threshold mapping for the Yaw rotation axis.
  - **Effect of Change**:
    - When `True`, small physical head turns within `YAW_LIMIT` are smoothly scaled up to `MAX_YAW_ANGLE`, allowing you to keep your eyes on the monitor while checking mirrors.
    - When `False`, head motion is multiplied linearly by `YAW_SENSITIVITY`.

- **`YAW_LIMIT`** (default: `8.0`):
  - **Purpose**: Physical head rotation threshold in degrees for non-linear mapping.
  - **Effect of Change**: Lowering to `5.0` makes the tracker reach maximum in-game rotation with very little physical head movement. Increasing to `15.0` requires turning your head further.

- **`MAX_YAW_ANGLE`** (default: `80.0`):
  - **Purpose**: Maximum virtual output angle (in degrees) sent to OpenTrack when the physical yaw reaches `YAW_LIMIT`.
  - **Effect of Change**: Increasing to `90.0` or `120.0` rotates the in-game driver's view further to the side or rear.

- **`YAW_SENSITIVITY`** (default: `3.5`):
  - **Purpose**: Linear multiplier used only when `MAP_YAW_SENSITIVE = False`.
  - **Effect of Change**: Higher values multiply raw rotation angles into larger in-game camera movements.

### Axis Inversion and Enable Flags

- **`INVERT_YAW`**, **`INVERT_PITCH`**, **`INVERT_ROLL`** (default: `True`, `False`, `False`):
  - **Purpose**: Inverts the rotational direction of individual axes.
  - **Effect of Change**: Setting `INVERT_YAW = True` ensures that turning your head to the left turns the in-game view to the left when using a mirrored webcam feed. Change to `False` if your in-game view rotates in reverse.

- **`INVERT_X`**, **`INVERT_Y`**, **`INVERT_Z`** (default: `True`, `False`, `False`):
  - **Purpose**: Inverts the positional translation directions (horizontal, vertical, depth).

- **`USE_YAW`**, **`USE_PITCH`**, **`USE_ROLL`** (default: `True`, `False`, `False`):
  - **Purpose**: Selective axis output toggles for rotation.
  - **Effect of Change**: By default, only `USE_YAW` is active for clean mirror checking in cockpit sims. Set `USE_PITCH = True` to enable looking up at the roof or down at dashboard telemetry.

- **`USE_X`**, **`USE_Y`**, **`USE_Z`** (default: `False`, `False`, `False`):
  - **Purpose**: Selective axis output toggles for translation.
  - **Effect of Change**: Enable these if you want 6-DOF translation (leaning left/right, leaning closer to windshield). Keep disabled for racing titles where fixed cockpit seating is preferred.

---

## Troubleshooting and Common Issues

### 1. `ZeroDivisionError: float division by zero`
- **Cause**: Frame delta calculation (`curr_time - prev_time`) evaluated to zero on extremely fast loop iterations or during initial startup.
- **Solution**: Ensure you are using the updated `main.py` where delta calculation is guarded with `time_diff > 0` validation.

### 2. Camera Window Does Not Open / `Camera image error`
- **Cause**: Webcam is already in use by another program (Discord, Zoom, OBS, Windows Camera App) or the wrong camera device index is selected.
- **Solution**:
  - Close all background applications accessing the camera.
  - In `main.py`, modify line 72 from `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` or `cv2.VideoCapture(2)` to select external USB webcams.

### 3. OpenTrack Receives No Data / Octopus Does Not Move
- **Cause**: Port mismatch, OpenTrack not running, or firewall blocking UDP packets.
- **Solution**:
  - Verify OpenTrack Input is set to `UDP over network`.
  - Click the wrench icon next to Input and verify the port is set to `4242`.
  - Press the **Start** button in OpenTrack before launching `main.py`.
  - Ensure Windows Defender Firewall allows UDP loopback communication on port `4242`.

### 4. Head Motion is Inverted (Turning Left Looks Right)
- **Cause**: Direction inversion mismatch between camera projection and game mapping.
- **Solution**:
  - In `main.py`, toggle `INVERT_YAW` from `True` to `False` (or vice versa).
  - Alternatively, open OpenTrack -> `Mapping` -> check or uncheck `Invert` for the Yaw axis.

### 5. In-Game View is Off-Center or Crooked on Startup
- **Cause**: The head tracker initialized while looking away from the center of the monitor.
- **Solution**: Look directly at the center of your screen in your normal driving position and press the `C` key on your keyboard to zero the calibration offset.

### 6. Shaky Tracking or High Jitter
- **Cause**: Poor ambient lighting or smoothing parameter set too aggressively.
- **Solution**:
  - Improve lighting in front of your face (avoid strong backlighting behind your head).
  - In `main.py`, lower `SMOOTHING` to `0.10` or `0.15`.
  - In OpenTrack, set Filter to `Accela` with a moderate smoothing curve.

### 7. Game Does Not React to Head Movements
- **Cause**: Incorrect OpenTrack output protocol or incompatible camera perspective.
- **Solution**:
  - In OpenTrack, set Output to `freetrack 2.0 Enhanced`.
  - In F1 2020 / Assetto Corsa, switch to **Cockpit Camera View** (TrackIR is only active in cockpit/driver perspective).

---

## License

This project is licensed under the MIT License. See the LICENSE file for details.

---

## Contact

For inquiries, feedback, or support, contact me:

- **Email**: [sametbilal34@gmail.com](mailto:sametbilal34@gmail.com)


