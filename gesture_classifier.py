"""
gesture_classifier.py
─────────────────────
Pure rule-based hand gesture classifier using MediaPipe 21-landmark output.

Landmark indices (MediaPipe Hand):
    WRIST        = 0
    THUMB        = 1-4   (CMC, MCP, IP, TIP)
    INDEX        = 5-8   (MCP, PIP, DIP, TIP)
    MIDDLE       = 9-12  (MCP, PIP, DIP, TIP)
    RING         = 13-16 (MCP, PIP, DIP, TIP)
    PINKY        = 17-20 (MCP, PIP, DIP, TIP)

Finger state encoding (1 = extended, 0 = folded):
    [Thumb, Index, Middle, Ring, Pinky]
"""

import math
from dataclasses import dataclass
from typing import List, Optional


# ─── Data Types ──────────────────────────────────────────────────────────────

@dataclass
class Landmark:
    x: float
    y: float
    z: float


GestureName = str

# Supported gesture labels
GESTURES = {
    "FIST":        "✊ Fist",
    "OPEN_PALM":   "🖐 Open Palm",
    "THUMBS_UP":   "👍 Thumbs Up",
    "THUMBS_DOWN": "👎 Thumbs Down",
    "PEACE":       "✌ Peace",
    "POINTING":    "☝ Pointing",
    "OK":          "👌 OK",
    "UNKNOWN":     "❓ Unknown",
}


# ─── Finger State Detection ───────────────────────────────────────────────────

def _is_finger_extended(landmarks: List[Landmark], tip_idx: int, pip_idx: int) -> bool:
    """
    For fingers 2-5: finger is extended if TIP y < PIP y
    (image coordinates — y increases downward, so smaller y = higher up = extended).
    """
    return landmarks[tip_idx].y < landmarks[pip_idx].y


def _is_thumb_extended(landmarks: List[Landmark], handedness: str = "Right") -> bool:
    """
    Thumb is assessed horizontally.
    For right hand: extended if TIP x < IP x (tip is more to the left = outward).
    For left  hand: extended if TIP x > IP x.
    """
    tip = landmarks[4]
    ip  = landmarks[3]
    mcp = landmarks[2]
    if handedness == "Right":
        return tip.x < ip.x
    else:
        return tip.x > ip.x


def get_finger_states(landmarks: List[Landmark], handedness: str = "Right") -> List[int]:
    """
    Returns a 5-element list: [thumb, index, middle, ring, pinky]
    Each element is 1 (extended) or 0 (folded).
    """
    thumb  = int(_is_thumb_extended(landmarks, handedness))
    index  = int(_is_finger_extended(landmarks, tip_idx=8,  pip_idx=6))
    middle = int(_is_finger_extended(landmarks, tip_idx=12, pip_idx=10))
    ring   = int(_is_finger_extended(landmarks, tip_idx=16, pip_idx=14))
    pinky  = int(_is_finger_extended(landmarks, tip_idx=20, pip_idx=18))
    return [thumb, index, middle, ring, pinky]


# ─── Geometry Helpers ─────────────────────────────────────────────────────────

def _distance(a: Landmark, b: Landmark) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def _is_ok_gesture(landmarks: List[Landmark]) -> bool:
    """
    OK gesture: thumb tip and index tip are close together,
    while middle, ring, pinky are extended.
    """
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    dist = _distance(thumb_tip, index_tip)
    # Normalise by palm size (wrist to middle MCP)
    palm_size = _distance(landmarks[0], landmarks[9])
    if palm_size == 0:
        return False
    normalised_dist = dist / palm_size
    # Also require middle/ring/pinky extended
    middle_ext = _is_finger_extended(landmarks, 12, 10)
    ring_ext   = _is_finger_extended(landmarks, 16, 14)
    pinky_ext  = _is_finger_extended(landmarks, 20, 18)
    return normalised_dist < 0.35 and middle_ext and ring_ext and pinky_ext


def _is_thumbs_up(landmarks: List[Landmark], handedness: str = "Right") -> bool:
    """
    Thumbs up: thumb extended upward, all fingers folded,
    wrist is below thumb tip.
    """
    states = get_finger_states(landmarks, handedness)
    fingers_folded = states[1] == 0 and states[2] == 0 and states[3] == 0 and states[4] == 0
    thumb_up = landmarks[4].y < landmarks[0].y  # tip above wrist
    return fingers_folded and thumb_up


def _is_thumbs_down(landmarks: List[Landmark], handedness: str = "Right") -> bool:
    """
    Thumbs down: thumb extended downward, all fingers folded,
    thumb tip is below wrist.
    """
    states = get_finger_states(landmarks, handedness)
    fingers_folded = states[1] == 0 and states[2] == 0 and states[3] == 0 and states[4] == 0
    thumb_down = landmarks[4].y > landmarks[0].y  # tip below wrist
    return fingers_folded and thumb_down


# ─── Main Classifier ──────────────────────────────────────────────────────────

def classify_gesture(
    landmarks: List[Landmark],
    handedness: str = "Right",
) -> GestureName:
    """
    Classifies a hand gesture from 21 MediaPipe landmarks.

    Args:
        landmarks:   List of 21 Landmark objects (normalised coordinates).
        handedness:  'Right' or 'Left' (as reported by MediaPipe).

    Returns:
        A gesture key string (e.g. 'THUMBS_UP', 'FIST', …).
    """
    if not landmarks or len(landmarks) < 21:
        return "UNKNOWN"

    states = get_finger_states(landmarks, handedness)
    thumb, index, middle, ring, pinky = states
    extended_count = sum(states)

    # ── Priority order matters ──

    # OK gesture (thumb+index pinch, rest open) — check before OPEN_PALM
    if _is_ok_gesture(landmarks):
        return "OK"

    # Thumbs Up / Down (only thumb visible, rest folded)
    if _is_thumbs_up(landmarks, handedness):
        return "THUMBS_UP"

    if _is_thumbs_down(landmarks, handedness):
        return "THUMBS_DOWN"

    # Fist — all fingers folded
    if extended_count == 0:
        return "FIST"

    # Open Palm — all 5 extended
    if extended_count == 5:
        return "OPEN_PALM"

    # Peace/Victory — index + middle only
    if index == 1 and middle == 1 and ring == 0 and pinky == 0 and thumb == 0:
        return "PEACE"

    # Pointing — index only
    if index == 1 and middle == 0 and ring == 0 and pinky == 0:
        return "POINTING"

    return "UNKNOWN"


# ─── Utilities ────────────────────────────────────────────────────────────────

def landmarks_from_mediapipe(mp_landmarks) -> List[Landmark]:
    """Convert MediaPipe NormalizedLandmarkList to a plain list of Landmark objects."""
    return [Landmark(lm.x, lm.y, lm.z) for lm in mp_landmarks.landmark]


def get_gesture_display(gesture_key: str) -> str:
    """Returns the human-readable label for a gesture key."""
    return GESTURES.get(gesture_key, GESTURES["UNKNOWN"])
