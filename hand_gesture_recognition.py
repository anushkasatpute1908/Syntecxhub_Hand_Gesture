"""
hand_gesture_recognition.py
-----------------------------
Real-time Hand Gesture Recognition using MediaPipe + OpenCV.

Usage:
    python hand_gesture_recognition.py

Controls:
    Q  -- Quit
    R  -- Reset / clear last action
    H  -- Toggle HUD (show/hide guide panel)

Gestures & Actions:
    Fist        -> Play / Pause
    Open Palm   -> Mute Toggle
    Thumbs Up   -> Volume Up
    Thumbs Down -> Volume Down
    Peace       -> Next Track
    Pointing    -> Prev Track
    OK          -> (Ready / Custom)
"""

import sys
import time
import logging
import urllib.request
import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from gesture_classifier import (
    classify_gesture,
    get_gesture_display,
    GESTURES,
)
from action_mapper import ActionExecutor, ACTION_MAP

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# ─── Constants ────────────────────────────────────────────────────────────────
WINDOW_TITLE        = "Hand Gesture Recognition"
CAM_INDEX           = 0
CAM_WIDTH           = 1280
CAM_HEIGHT          = 720
DETECTION_CONF      = 0.75
TRACKING_CONF       = 0.65
MAX_HANDS           = 1
FPS_SMOOTHING       = 20      # frames to average for FPS display
HISTORY_FRAMES      = 6       # consecutive frames required to confirm gesture

# ─── Colour Palette (BGR) ─────────────────────────────────────────────────────
C_BG_PANEL   = (20, 20, 35)
C_ACCENT     = (0, 200, 255)
C_WHITE      = (255, 255, 255)
C_GREY       = (140, 140, 140)
C_GREEN      = (0, 220, 100)
C_RED        = (60, 60, 220)
C_BLACK      = (0, 0, 0)
C_LANDMARK   = (0, 230, 255)
C_CONNECTION = (80, 80, 200)


# ─── Drawing Helpers ──────────────────────────────────────────────────────────

def draw_rounded_rect(img, x1, y1, x2, y2, radius, color, alpha=0.75):
    """Draw a semi-transparent rounded rectangle overlay."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for cx, cy in [(x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                   (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)]:
        cv2.circle(overlay, (cx, cy), radius, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def draw_text_with_shadow(img, text, pos, font, scale, color, thickness=1):
    """Draw text with a subtle dark shadow for readability."""
    x, y = pos
    cv2.putText(img, text, (x + 1, y + 1), font, scale, C_BLACK, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


# MediaPipe hand connections (21-landmark topology)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),       # Thumb
    (0,5),(5,6),(6,7),(7,8),       # Index
    (0,9),(9,10),(10,11),(11,12),  # Middle
    (0,13),(13,14),(14,15),(15,16),# Ring
    (0,17),(17,18),(18,19),(19,20),# Pinky
    (5,9),(9,13),(13,17),          # Palm
]

def draw_landmarks_custom(img, hand_landmarks_list, w, h):
    """Draw landmarks with a styled look (glowing dots + coloured connections)."""
    lms = hand_landmarks_list  # list of NormalizedLandmark

    # Draw connections
    for a, b in HAND_CONNECTIONS:
        x1 = int(lms[a].x * w); y1 = int(lms[a].y * h)
        x2 = int(lms[b].x * w); y2 = int(lms[b].y * h)
        cv2.line(img, (x1, y1), (x2, y2), C_CONNECTION, 2, cv2.LINE_AA)

    # Draw joints
    for lm in lms:
        cx = int(lm.x * w); cy = int(lm.y * h)
        cv2.circle(img, (cx, cy), 5, C_LANDMARK, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 7, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud_panel(img, gesture_key, gesture_display, action_desc, action_result,
                   fps, confidence, executor, show_guide):
    """Render the full HUD overlay on the frame."""
    h, w = img.shape[:2]
    FONT = cv2.FONT_HERSHEY_SIMPLEX

    # ── Top bar ──────────────────────────────────────────────────────────────
    draw_rounded_rect(img, 0, 0, w, 60, 0, C_BG_PANEL, alpha=0.80)
    draw_text_with_shadow(img, "Hand Gesture Recognition", (18, 38),
                          FONT, 0.80, C_ACCENT, 2)
    fps_txt = f"FPS: {fps:.1f}"
    fps_color = C_GREEN if fps >= 20 else (0, 165, 255)
    draw_text_with_shadow(img, fps_txt, (w - 140, 38), FONT, 0.70, fps_color, 2)

    # ── Gesture panel (bottom left) ───────────────────────────────────────────
    panel_w, panel_h = 380, 130
    px, py = 10, h - panel_h - 10
    g_color = executor.get_color(gesture_key)
    draw_rounded_rect(img, px, py, px + panel_w, py + panel_h, 12, C_BG_PANEL, alpha=0.82)

    # Accent left bar
    cv2.rectangle(img, (px, py + 12), (px + 5, py + panel_h - 12), g_color, -1)

    draw_text_with_shadow(img, "GESTURE", (px + 18, py + 28), FONT, 0.50, C_GREY, 1)
    draw_text_with_shadow(img, gesture_display, (px + 18, py + 60), FONT, 0.80, C_WHITE, 2)

    draw_text_with_shadow(img, "ACTION", (px + 18, py + 82), FONT, 0.45, C_GREY, 1)
    draw_text_with_shadow(img, action_desc, (px + 18, py + 108), FONT, 0.65, g_color, 2)

    # ── Action result bubble (bottom centre) ─────────────────────────────────
    if action_result:
        txt_size = cv2.getTextSize(action_result, FONT, 0.75, 2)[0]
        bx = (w - txt_size[0] - 40) // 2
        by = h - 55
        draw_rounded_rect(img, bx, by, bx + txt_size[0] + 40, by + 44, 10, g_color, alpha=0.88)
        cv2.putText(img, action_result, (bx + 20, by + 30), FONT, 0.75, C_BLACK, 2, cv2.LINE_AA)

    # ── Guide panel (top right) ───────────────────────────────────────────────
    if show_guide:
        gx = w - 260
        guide_items = [
            ("✊", "Fist",       "Play/Pause"),
            ("🖐", "Open Palm",  "Mute"),
            ("👍", "Thumbs Up",  "Vol Up"),
            ("👎", "Thumbs Dn", "Vol Down"),
            ("✌", "Peace",      "Next ⏭"),
            ("☝", "Point",      "Prev ⏮"),
        ]
        guide_h = 20 + len(guide_items) * 24 + 10
        draw_rounded_rect(img, gx - 10, 70, w - 10, 70 + guide_h, 10, C_BG_PANEL, alpha=0.78)
        draw_text_with_shadow(img, "GESTURE GUIDE", (gx, 90), FONT, 0.45, C_ACCENT, 1)
        for i, (_, name, action) in enumerate(guide_items):
            gy = 112 + i * 24
            _, g_col, _ = next(
                ((k, v[2], v[1]) for k, v in ACTION_MAP.items() if v[1] in (action, name)),
                (None, C_GREY, None)
            )
            # Safely get color — ACTION_MAP values are (fn, desc, color)
            color_map = {v[1]: v[2] for v in ACTION_MAP.values()}
            row_color = color_map.get(action, C_GREY)
            draw_text_with_shadow(img, f"{name:<12} {action}", (gx, gy), FONT, 0.40, row_color, 1)

    # ── Press H hint ─────────────────────────────────────────────────────────
    draw_text_with_shadow(img, "H: Guide  |  Q: Quit", (w - 230, h - 12),
                          FONT, 0.40, C_GREY, 1)


# ─── Model path (Tasks API) ───────────────────────────────────────────────────

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


# ─── Gesture Stabiliser ───────────────────────────────────────────────────────

class GestureStabiliser:
    """
    Requires N consecutive identical frames before confirming a gesture.
    Prevents flickering from momentary mis-classifications.
    """

    def __init__(self, required_frames: int = HISTORY_FRAMES):
        self.required = required_frames
        self._buffer  = []
        self._current = "UNKNOWN"

    def update(self, gesture: str) -> str:
        self._buffer.append(gesture)
        if len(self._buffer) > self.required:
            self._buffer.pop(0)
        if len(self._buffer) == self.required and len(set(self._buffer)) == 1:
            self._current = gesture
        return self._current

    def reset(self):
        self._buffer  = []
        self._current = "UNKNOWN"


# ─── FPS Counter ──────────────────────────────────────────────────────────────

class FPSCounter:
    def __init__(self, window: int = FPS_SMOOTHING):
        self._times = []
        self._window = window

    def tick(self) -> float:
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


# ─── Main Loop ────────────────────────────────────────────────────────────────

def ensure_model():
    """Download the hand landmarker model if not already present."""
    if not os.path.exists(MODEL_PATH):
        logging.info("Downloading hand_landmarker.task model (~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        logging.info("Model downloaded.")


def main():
    ensure_model()
    logging.info("Initialising MediaPipe Hand Landmarker...")

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=DETECTION_CONF,
        min_hand_presence_confidence=DETECTION_CONF,
        min_tracking_confidence=TRACKING_CONF,
        running_mode=mp_vision.RunningMode.VIDEO,
    )
    hands_model = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        logging.error("Cannot open camera index %d. Try changing CAM_INDEX.", CAM_INDEX)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 60)

    _start_ts = time.perf_counter()   # monotonic reference for timestamps
    executor   = ActionExecutor(cooldown_sec=0.8)
    stabiliser = GestureStabiliser(required_frames=HISTORY_FRAMES)
    fps_ctr    = FPSCounter()

    gesture_key        = "UNKNOWN"
    action_result      = ""
    result_timer       = 0.0
    RESULT_DISPLAY_SEC = 2.5
    show_guide         = True
    frame_idx          = 0
    logging.info("Camera opened: %dx%d  Press Q to quit | H to toggle guide",
                 int(cap.get(3)), int(cap.get(4)))
    logging.info("Press  Q to quit  |  H to toggle guide")

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, CAM_WIDTH, CAM_HEIGHT)
    cv2.moveWindow(WINDOW_TITLE, 50, 50)   # position top-left so it's always visible

    # Force window to foreground on Windows
    try:
        import ctypes
        hwnd = ctypes.windll.user32.FindWindowW(None, WINDOW_TITLE)
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 9)       # SW_RESTORE
            ctypes.windll.user32.SetForegroundWindow(hwnd)
    except Exception:
        pass

    while True:
        ret, frame = cap.read()
        if not ret:
            logging.warning("Frame grab failed -- retrying...")
            time.sleep(0.05)
            continue

        frame_idx += 1
        # Mirror (selfie) mode
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        # Convert to MediaPipe Image
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms    = int((time.perf_counter() - _start_ts) * 1000)

        results = hands_model.detect_for_video(mp_image, ts_ms)

        raw_gesture = "UNKNOWN"

        if results.hand_landmarks and results.handedness:
            hand_lms_list = results.hand_landmarks[0]          # list of NormalizedLandmark
            handedness    = results.handedness[0][0].display_name  # 'Left' or 'Right'

            # Draw styled landmarks
            draw_landmarks_custom(frame, hand_lms_list, w, h)

            # Classify
            from gesture_classifier import Landmark as GLandmark
            lm_list     = [GLandmark(lm.x, lm.y, lm.z) for lm in hand_lms_list]
            raw_gesture = classify_gesture(lm_list, handedness)

        # Stabilise
        gesture_key = stabiliser.update(raw_gesture)

        # Execute action
        result = executor.execute(gesture_key)
        if result:
            action_result  = result
            result_timer   = time.time()

        # Clear result after display window
        if action_result and (time.time() - result_timer) > RESULT_DISPLAY_SEC:
            action_result = ""

        fps = fps_ctr.tick()

        gesture_display = get_gesture_display(gesture_key)
        action_desc     = executor.get_description(gesture_key)

        # Draw HUD
        draw_hud_panel(
            frame, gesture_key, gesture_display, action_desc,
            action_result, fps, 0, executor, show_guide,
        )

        cv2.imshow(WINDOW_TITLE, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("Q"):
            logging.info("Quit key pressed. Exiting …")
            break
        elif key == ord("h") or key == ord("H"):
            show_guide = not show_guide
        elif key == ord("r") or key == ord("R"):
            action_result = ""
            stabiliser.reset()

    cap.release()
    cv2.destroyAllWindows()
    hands_model.close()
    logging.info("Shutdown complete.")



if __name__ == "__main__":
    main()
