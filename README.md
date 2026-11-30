

https://github.com/user-attachments/assets/cce9e6d1-c430-49ef-9c5a-1e3ff1aee582

# HeadTrack Studio: Low-Latency Vision-Based 6-DoF Head & Eye Gaze Tracker

HeadTrack Studio is a real-time, vision-based **6-DoF head tracking and hybrid eye-gaze** system built with Python, OpenCV, MediaPipe Face Mesh, and DearPyGui. It estimates 3D head pose (`Yaw, Pitch, Roll, X, Y, Z`) and horizontal eye gaze from a standard webcam, filters motion with an adaptive **One-Euro Filter**, and streams smooth telemetry directly to simulation games via **Direct FreeTrack 2.0 Shared Memory** (no OpenTrack required) or **OpenTrack UDP**.

Tested and verified on **F1 2020** and **Assetto Corsa**.

---

## Visual Demonstration

### In-Game Racing Demo (F1 2020)

<video src="screenshoots/gameplay_video.mp4" controls muted width="100%"></video>

> If the inline player does not render in your browser, [watch `gameplay_video.mp4` directly](screenshoots/gameplay_video.mp4).

### HeadTrack Studio & OpenTrack Integration

![HeadTrack and OpenTrack Integration](screenshoots/image.png)

---

## Table of Contents

- [Key Features](#key-features)
- [Architecture](#architecture)
- [How It Works](#how-it-works)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Usage & Hotkeys](#usage--hotkeys)
- [Game Setup (F1 2020)](#game-setup-f1-2020)
- [Tuning & Configuration](#tuning--configuration)
- [Running Tests](#running-tests)
- [Troubleshooting](#troubleshooting)
- [License](#license)
- [Contact](#contact)

---

## Key Features

- **Multi-Threaded Producer-Consumer Pipeline**: Dedicated camera capture thread (`CameraStream`) with drop-oldest frame semantics eliminates buffer lag, paired with a **120 Hz output interpolator** for silky-smooth motion in 60–144+ Hz games.
- **Adaptive One-Euro Filter**: Speed-based low-pass filtering (`min_cutoff`, `beta`) eliminates micro-jitter when looking straight ahead while preserving near-zero lag on rapid head turns.
- **Non-Linear Response Curve & Deadzone**: Continuous deadzone and configurable power-law curve (`yaw_limit`, `max_yaw_angle`, `curve_exponent`) for fine center stability and fast mirror/apex checks.
- **Hybrid Eye Gaze Assist (Mirror Look)**: Uses MediaPipe Iris landmarks (`468`, `473`) with a gaze deadzone and **EAR Blink Freeze** (locks gaze during blinks) to subtly pan toward mirrors when glancing with your eyes.
- **PnP Outlier & Mirror-Flip Protection**: Uses `useExtrinsicGuess=True`, positive-depth validation, and single-frame spike rejection to prevent `solvePnP` mirror-pose flips.
- **Dual Output Protocols**:
  - **Direct FreeTrack 2.0 Shared Memory (`FT_SharedMem`)**: Streams directly to TrackIR/FreeTrack games without launching OpenTrack (auto-detects `NPClient64.dll`).
  - **OpenTrack UDP (`127.0.0.1:4242`)**: Streams 48-byte little-endian (`<6d`) packets to OpenTrack.
- **GPU-Accelerated DearPyGui Dashboard**: Clean, borderless dark-gray UI with live camera + AR face mesh overlay, a real-time **3D Game Output Avatar**, per-stage **Latency Profiler (ms)**, JSON game profiles (`Default`, `F1 2020`, `Assetto Corsa`, `Flight Sim (6-DoF)`), and global hotkeys (`F9` / `F10`).

---

## Architecture

```text
HeadTrack/
├── main.py                  # Application entrypoint
├── core/
│   ├── tracker.py           # CameraStream, HeadTracker, 120 Hz output loop, LatencyProfiler
│   ├── filters.py           # OneEuroFilter, PoseFilterBank, ResponseCurve
│   ├── gaze.py              # EyeGazeEstimator (MediaPipe Iris + EAR blink freeze)
│   └── profiles.py          # JSON TrackingProfile & ProfileManager
├── network/
│   ├── freetrack.py         # Direct FreeTrack 2.0 Windows Shared Memory (FT_SharedMem)
│   └── opentrack.py         # OpenTrack UDP client (<6d binary packets)
├── ui/
│   ├── dashboard.py         # DearPyGui sidebar dashboard & 3D projected helmet avatar
│   └── hotkey_tray.py       # Global hotkeys (pynput) & system tray integration (pystray)
├── profiles/                # Saved JSON game profiles
└── tests/
    └── test_core.py         # Pytest unit test suite
```

---

## How It Works

1. **Threaded Capture (`CameraStream`)**: Grabs frames in a background thread (`CAP_PROP_BUFFERSIZE = 1`), keeping only the newest frame and its `perf_counter()` capture timestamp.
2. **Facial Landmark & Iris Extraction**: MediaPipe Face Mesh (`refine_landmarks=True`) extracts 478 3D landmarks per frame.
3. **Stabilized 6-DoF Pose (`solvePnP`)**: Maps 6 facial anchor points against a 3D head model using `cv2.SOLVEPNP_ITERATIVE` with `useExtrinsicGuess=True`, depth checks, and spike rejection, then decomposes rotation via `Rodrigues` + `RQDecomp3x3`.
4. **Adaptive Filtering & Mapping**: Applies `OneEuroFilter` per axis, subtracts `F9` calibration offsets, and maps `Yaw` through `ResponseCurve` (deadzone + non-linear power curve).
5. **Hybrid Eye Gaze Fusion**: `EyeGazeEstimator` measures horizontal iris displacement, freezes on blinks (`EAR < 0.12`), smooths via `OneEuroFilter`, and adds a bounded `±15°` gaze assist outside the center deadzone.
6. **High-Frequency Output**: Writes to `FT_SharedMem` at **120 Hz** (with exponential interpolation) or streams UDP packets directly to OpenTrack.

---

## System Requirements

- **OS**: Windows 10 / 11 (Direct FreeTrack Shared Memory & global hotkeys); Linux / macOS supported with OpenTrack UDP mode.
- **Python**: 3.10 – 3.12
- **Hardware**: Standard USB or integrated webcam (720p @ 30+ FPS recommended).
- **Optional**: [OpenTrack](https://github.com/opentrack/opentrack/releases) (provides `NPClient64.dll` for Direct FreeTrack or acts as a UDP bridge).

---

## Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/HeadTrack.git
   cd HeadTrack
   ```

2. **Create a Virtual Environment (Recommended)**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Usage & Hotkeys

Launch the dashboard:

```powershell
python main.py
```

| Hotkey / Control | Action | Works In-Game? |
|---|---|---|
| **`F9`** | **Calibrate / Recenter** (zeroes head pose & eye gaze center) | Yes (Global Hotkey) |
| **`F10`** | **Pause / Resume** output transmission | Yes (Global Hotkey) |
| **`Minimize`** | Minimizes dashboard to Windows taskbar | UI Button |
| **`Save Profile`** | Persists current sliders, axes, and protocol to `profiles/*.json` | UI Button |

---

## Game Setup (F1 2020)

1. Launch **HeadTrack Studio**, select the **`F1 2020`** profile, look straight at your monitor, and press **`F9`**.
2. In **Axes & Output**, choose either:
   - **`Direct FreeTrack (No OpenTrack)`** (uses `NPClient64.dll` directly—no need to open OpenTrack), or
   - **`OpenTrack UDP (127.0.0.1:4242)`** (launch OpenTrack with Input: `UDP over network` on port `4242`, Output: `freetrack 2.0 Enhanced`, Filter: `Accela`, and click **Start**).
3. Launch **F1 2020** *after* tracking is active:
   - Go to **Game Options → Settings** and set your settings level to **Expert**.
   - Open **Graphics / Display Settings** (or **Eye and Head Tracking**) and set **TrackIR / Head Tracking** to **Enabled**.
   - On track, switch to **Cockpit View** (head tracking is disabled in TV Pod / Chase cameras) and optionally set **Look to Apex** to `0`.

---

## Tuning & Configuration

### Response Curve & Sensitivity (`Tuning & Curve`)
- **`Deadzone (deg)`**: Center angle range ignored to keep the camera rock-solid on straights.
- **`Yaw Limit (deg)`**: Physical head angle that reaches `Max Game Angle`. Lower values (`6°–10°`) turn the in-game camera faster with less head movement; higher values (`14°–25°`) give wider, gentler control.
- **`Max Game Angle (deg)`**: Maximum virtual angle sent to the game.
- **`Curve Exponent`**: `1.0` is linear; `> 1.0` (e.g. `1.5`) gives fine precision near center and faster rotation near the edges.

### Adaptive One-Euro Filter (`Tuning & Curve`)
- **`Min Cutoff (Hz)`**: Controls smoothing at rest. Lower (`0.5–0.8`) = less jitter; higher = rawer response.
- **`Beta (Speed)`**: Controls lag reduction during fast head turns. Higher = faster snap on sudden turns.

### Eye Gaze Assist (`Tuning & Curve`)
- **`Enable Eye Gaze Assist`**: Toggles hybrid iris-based mirror glance assist.
- **`Gaze Max Angle (deg)`**: Maximum additional yaw angle added when looking toward the screen edges.
- **`Gaze Deadzone`**: Center screen region where eye gaze has zero effect (prevents unwanted camera movement when glancing at HUD elements).

---

## Running Tests

Run the unit test suite (`OneEuroFilter`, `ResponseCurve`, `EyeGazeEstimator` with blink freeze, `ProfileManager`, `OpenTrackClient`, `FreeTrackClient`, and `LatencyProfiler`):

```powershell
pytest -v
```

---

## Troubleshooting

- **In-game camera does not turn (F1 2020)**: Ensure **TrackIR / Head Tracking** is set to **Enabled** in F1 2020's **Expert** display settings, you are in **Cockpit View**, and tracking was started *before* launching the game. If needed, run OpenTrack as Administrator.
- **Camera error / blank feed**: Close other apps using the webcam (OBS, Discord, Zoom, Windows Camera).
- **Off-center view**: Look straight at the center of your monitor and press **`F9`** at any time—even mid-race.

---

## License

This project is licensed under the MIT License. See the LICENSE file for details.

---

## Contact

- **Email**: [sametbilal34@gmail.com](mailto:sametbilal34@gmail.com)
