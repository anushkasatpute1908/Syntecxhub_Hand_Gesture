# Hand Gesture Recognition 🤖✋

Real-time hand gesture recognition using **MediaPipe** + **OpenCV** that detects hand landmarks and maps gestures to system actions.

---

## Features

- 🎯 **Real-time detection** at 30–60 FPS via MediaPipe Hands
- ✋ **7 gesture classes** classified using joint-position rules (no ML training)
- 🎵 **System action mapping** — media keys, volume control
- 🛡 **Gesture stabiliser** — prevents flickering mis-classifications
- 📊 **Live HUD overlay** — gesture name, action, FPS counter, guide panel

---

## Gesture → Action Map

| Gesture       | Label        | Action         |
|---------------|--------------|----------------|
| ✊ All closed  | Fist         | ▶ Play / Pause |
| 🖐 All open    | Open Palm    | 🔇 Mute Toggle |
| 👍 Thumb up   | Thumbs Up    | 🔊 Volume Up   |
| 👎 Thumb down | Thumbs Down  | 🔉 Volume Down |
| ✌ 2 fingers  | Peace        | ⏭ Next Track  |
| ☝ 1 finger   | Pointing     | ⏮ Prev Track  |
| 👌 Circle     | OK           | ✅ Custom       |

---

## Requirements

- Python 3.9+
- Webcam

---

## Installation

```bash
# 1. (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
python hand_gesture_recognition.py
```

### Keyboard Controls

| Key | Action            |
|-----|-------------------|
| `Q` | Quit              |
| `H` | Toggle guide HUD  |
| `R` | Reset state       |

---

## File Structure

```
Hand/
├── hand_gesture_recognition.py   # Main entry point — run this
├── gesture_classifier.py         # Rule-based gesture classification
├── action_mapper.py              # Gesture → system action mapping
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## How It Works

### 1. Hand Detection (MediaPipe)
MediaPipe Hands produces **21 3D landmarks** per hand at real-time speeds.

### 2. Gesture Classification (`gesture_classifier.py`)
Each finger's **tip landmark y-coordinate** is compared to its **PIP joint y-coordinate**.  
Since y increases downward in image coordinates:
- `tip.y < pip.y` → finger is **extended** (pointing up)
- `tip.y > pip.y` → finger is **folded**

This produces a 5-bit state `[thumb, index, middle, ring, pinky]` that maps to gesture labels.

### 3. Stabilisation
A **GestureStabiliser** requires 6 consecutive identical predictions before confirming — eliminating single-frame noise.

### 4. Action Execution (`action_mapper.py`)
Confirmed gestures trigger system actions via:
- **`pycaw`** — precise Windows volume control (8% per step)
- **`pyautogui`** — media keys (`playpause`, `nexttrack`, `prevtrack`)

An **0.8-second cooldown** prevents spamming when holding a gesture.

---

## Configuration

Edit constants at the top of `hand_gesture_recognition.py`:

| Constant         | Default | Description                  |
|------------------|---------|------------------------------|
| `CAM_INDEX`      | `0`     | Webcam index                 |
| `DETECTION_CONF` | `0.75`  | MediaPipe detection threshold|
| `HISTORY_FRAMES` | `6`     | Frames to confirm gesture    |
| `VOLUME_STEP`    | `0.08`  | Volume change per trigger    |

In `action_mapper.py`:

| Constant      | Default | Description              |
|---------------|---------|--------------------------|
| `VOLUME_STEP` | `0.08`  | Volume ± per gesture     |
| `cooldown_sec`| `0.8`   | Seconds between re-fires |
