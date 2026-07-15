"""
action_mapper.py
────────────────
Maps classified gesture labels → system actions (media keys, volume).

Actions use pyautogui for media keys and pycaw (Windows) for volume control.
Falls back gracefully to pyautogui volume keys if pycaw is unavailable.
"""

import time
import logging
from typing import Callable, Dict, Optional

import pyautogui

# ─── Optional Windows Volume Control ─────────────────────────────────────────

try:
    from pycaw.pycaw import AudioUtilities

    _device      = AudioUtilities.GetSpeakers()
    _volume_ctrl = _device.EndpointVolume   # new pycaw API (AudioDevice object)
    PYCAW_AVAILABLE = True
    logging.info("[ActionMapper] pycaw volume control initialised.")
except Exception as e:
    PYCAW_AVAILABLE = False
    _volume_ctrl = None
    logging.warning(f"[ActionMapper] pycaw not available ({e}). Using pyautogui fallback.")

pyautogui.FAILSAFE = False   # Disable corner-fail-safe for uninterrupted use


# ─── Volume Helpers ───────────────────────────────────────────────────────────

VOLUME_STEP = 0.08   # 8% per gesture trigger


def _get_volume() -> float:
    """Returns current master volume 0.0–1.0."""
    if PYCAW_AVAILABLE and _volume_ctrl:
        return _volume_ctrl.GetMasterVolumeLevelScalar()
    return 0.5  # unknown


def _set_volume(level: float) -> None:
    """Sets master volume (0.0–1.0), clamped."""
    level = max(0.0, min(1.0, level))
    if PYCAW_AVAILABLE and _volume_ctrl:
        _volume_ctrl.SetMasterVolumeLevelScalar(level, None)
    else:
        # Fallback: use media keys (coarse, but universal)
        pyautogui.press("volumeup")


def volume_up() -> str:
    if PYCAW_AVAILABLE:
        current = _get_volume()
        _set_volume(current + VOLUME_STEP)
        new_vol = int(min(current + VOLUME_STEP, 1.0) * 100)
        return f"Volume → {new_vol}%"
    else:
        pyautogui.press("volumeup")
        return "Volume ↑"


def volume_down() -> str:
    if PYCAW_AVAILABLE:
        current = _get_volume()
        _set_volume(current - VOLUME_STEP)
        new_vol = int(max(current - VOLUME_STEP, 0.0) * 100)
        return f"Volume → {new_vol}%"
    else:
        pyautogui.press("volumedown")
        return "Volume ↓"


def toggle_mute() -> str:
    if PYCAW_AVAILABLE and _volume_ctrl:
        is_muted = _volume_ctrl.GetMute()
        _volume_ctrl.SetMute(not is_muted, None)
        return "Muted 🔇" if not is_muted else "Unmuted 🔊"
    else:
        pyautogui.press("volumemute")
        return "Mute toggled"


# ─── Media Actions ────────────────────────────────────────────────────────────

def play_pause() -> str:
    pyautogui.press("playpause")
    return "Play / Pause ⏯"


def next_track() -> str:
    pyautogui.press("nexttrack")
    return "Next Track ⏭"


def prev_track() -> str:
    pyautogui.press("prevtrack")
    return "Prev Track ⏮"


def no_action() -> str:
    return ""


# ─── Gesture → Action Map ─────────────────────────────────────────────────────

# Maps gesture key → (action_function, action_description, emoji_color)
ACTION_MAP: Dict[str, tuple] = {
    "FIST":        (play_pause,   "Play / Pause",  (0, 200, 255)),   # cyan
    "OPEN_PALM":   (toggle_mute,  "Mute Toggle",   (255, 100, 0)),   # orange
    "THUMBS_UP":   (volume_up,    "Volume Up",     (0, 255, 100)),   # green
    "THUMBS_DOWN": (volume_down,  "Volume Down",   (0, 100, 255)),   # blue
    "PEACE":       (next_track,   "Next Track",    (180, 0, 255)),   # purple
    "POINTING":    (prev_track,   "Prev Track",    (255, 0, 180)),   # pink
    "OK":          (no_action,    "OK / Ready",    (255, 220, 0)),   # yellow
    "UNKNOWN":     (no_action,    "—",             (120, 120, 120)), # grey
}


# ─── Action Executor with Cooldown ────────────────────────────────────────────

class ActionExecutor:
    """
    Executes gesture actions with a cooldown to prevent repeated triggers.
    """

    def __init__(self, cooldown_sec: float = 0.8):
        self.cooldown_sec    = cooldown_sec
        self._last_gesture   = ""
        self._last_exec_time = 0.0
        self._last_result    = ""

    def execute(self, gesture_key: str) -> Optional[str]:
        """
        Triggers the action for the given gesture (if not in cooldown).

        Returns the action result string (or None if cooldown active / no action).
        """
        now = time.time()
        elapsed = now - self._last_exec_time
        same_gesture = gesture_key == self._last_gesture

        # Skip if same gesture held continuously (prevents spam)
        if same_gesture and elapsed < self.cooldown_sec:
            return self._last_result  # show previous result without re-firing

        # Skip unknown / no-op gestures
        if gesture_key in ("UNKNOWN",):
            self._last_gesture = gesture_key
            self._last_result  = ""
            return ""

        fn, description, _ = ACTION_MAP.get(gesture_key, (no_action, "—", (120, 120, 120)))

        # Only fire action on new gesture or after cooldown
        if not same_gesture or elapsed >= self.cooldown_sec:
            result = fn()
            self._last_exec_time = now
            self._last_gesture   = gesture_key
            self._last_result    = result
            logging.info(f"[ActionMapper] Gesture={gesture_key!r}  Action={result!r}")
            return result

        return self._last_result

    def get_color(self, gesture_key: str):
        """Returns BGR color tuple for a gesture."""
        _, _, color = ACTION_MAP.get(gesture_key, (None, None, (120, 120, 120)))
        return color

    def get_description(self, gesture_key: str) -> str:
        _, desc, _ = ACTION_MAP.get(gesture_key, (None, "—", None))
        return desc
