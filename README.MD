# Driver Drowsiness Detection System

A real-time drowsiness detector written in Python. It watches your eyes through a webcam and sounds an alarm if they stay closed for longer than a set time.

> **Note:** This is a learning project, not a certified safety device. Do not rely on it while driving.

## Features

- Live webcam tracking with MediaPipe Face Landmarker
- Eye Aspect Ratio (EAR) averaged over both eyes
- Green eye contours, live EAR value and ALERT / DROWSY status
- Non-blocking alarm that stops when your eyes open
- No `dlib` or C++ build tools needed
- can change the eye close duration using <CONSEC_FRAMES = 20> inside the code  

## How It Works

Six landmarks (p1 to p6) are taken from each eye:

```
EAR = (|p2 - p6| + |p3 - p5|) / (2 × |p1 - p4|)
```

EAR drops when the eyes close. If it stays below the threshold (default `0.25`) for a set number of consecutive frames (default `20`), the alarm starts.

## Requirements

- Windows (the alarm uses the built-in `winsound` module)
- Python 3.12 recommended
- A webcam
- Internet access on the first run, to download the face model

## Installation

Replace `<your-username>` and `<repo-name>` with your own.

```powershell
git https://github.com/aswinevr-create/Drowsiness-Detection-System.git
cd Drowsiness-Detection-System
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

```powershell
python drowsiness_detector.py
```

Press `q` to quit.

## Tuning

Edit these values at the top of `drowsiness_detector.py`:

| Setting | Default | Effect |
|---|---|---|
| `EAR_THRESHOLD` | `0.25` | Lower it if you get false alarms; raise it if closed eyes are missed |
| `CONSEC_FRAMES` | `20` | Raise it to ignore long blinks; lower it for a faster alarm |
| `CAMERA_INDEX` | `0` | Change it to use another camera |

## Project Structure

```
.
├── drowsiness_detector.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Limitations

- Accuracy can drop in low light, with glare on glasses, or at steep camera angles
- It checks eye closure only, not yawning or head pose
