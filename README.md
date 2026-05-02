# Real or Fake Person Detection

A real-time **liveness detection** system that uses your laptop webcam to determine whether the face being shown is a **live person** or a **fake** (printed photo, screen replay, or held-up image).

---

## How It Works

The system uses three independent signals to make its decision:

| Signal | Method | Real vs Fake |
|---|---|---|
| **Blink detection** *(primary)* | Eye Aspect Ratio (EAR) computed from 6 eye landmarks via MediaPipe FaceLandmarker | Real eyes blink naturally; photos and screens never drop the EAR |
| **Micro-movement** | Tracks the standard deviation of face-centre position over 40 frames | Live faces drift slightly; still images remain perfectly static |
| **Texture analysis** | Laplacian sharpness + FFT frequency-energy ratio on the face region | Natural skin produces a different spectral signature than printed/lit surfaces |

### Verdict logic

- You must **blink at least 2 times** within a **12-second window** to be classified as **REAL**.
- If the timer expires with fewer than 2 blinks detected → classified as **FAKE**.
- Press `R` at any time to start a fresh challenge.

---

## Project Structure

```
Real_Or_Fake_Person_Detection/
├── venv/                    # Python virtual environment
├── face_landmarker.task     # MediaPipe model (auto-downloaded on first run)
├── main.py                  # Main application
├── requirements.txt         # Python dependencies
└── README.md
```

---

## Requirements

- Python 3.10 – 3.12
- A working webcam

### Python dependencies

```
opencv-python >= 4.9.0
mediapipe     >= 0.10.0
numpy         >= 1.26.0
```

---

## Setup & Run

```powershell
# 1. Clone / navigate to the project folder
cd C:\Projects_Tanoj\Real_Or_Fake_Person_Detection

# 2. Create & activate virtual environment (already done if venv/ exists)
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install opencv-python mediapipe numpy

# 4. Run the app
python .\main.py
```

> **First run:** The app automatically downloads the MediaPipe FaceLandmarker model (~5 MB) and saves it as `face_landmarker.task` in the project folder. Subsequent runs start instantly.

---

## Controls

| Key | Action |
|---|---|
| `Q` | Quit the application |
| `R` | Reset the liveness challenge |

---

## On-Screen HUD

- **Top bar** — current status: `CHECKING…`, `REAL PERSON [LIVE]`, or `FAKE DETECTED`
- **Face box** — cyan while checking, green when real, red when fake
- **EAR value** — live Eye Aspect Ratio displayed next to the face
- **Blink counter** — progress toward the required blink count
- **Texture score** — higher = more natural skin texture detected
- **Movement indicator** — whether natural face micro-movement is present
- **Timer + progress bar** — time remaining in the current challenge

---

## Configuration

Tune these constants at the top of `main.py` if needed:

| Constant | Default | Description |
|---|---|---|
| `EAR_THRESHOLD` | `0.22` | EAR value below which an eye is considered closed |
| `EAR_CONSEC_FRAMES` | `2` | Minimum consecutive closed frames to register a blink |
| `REQUIRED_BLINKS` | `2` | Blinks required to confirm a live person |
| `CHALLENGE_TIMEOUT` | `12.0` s | Time window to complete the challenge |
| `MOVEMENT_THRESHOLD` | `1.2` px | Minimum std-dev of face position to count as natural movement |

---

## Limitations

- Works best in **good lighting** facing the camera directly.
- A very slow blinker may need to reduce `EAR_CONSEC_FRAMES` to `1`.
- High-quality deepfake videos that include synthetic blinking are not in scope for this rule-based approach.
