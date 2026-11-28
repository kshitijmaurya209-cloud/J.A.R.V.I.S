"""Pure geometric hand-landmark gesture recognizer and smooth screen-coordinate mapper."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import Sequence


# MediaPipe 21 Hand Landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class TrackingMode(str, Enum):
    WINDOW_MOVE = "window"
    AIR_MOUSE = "mouse"


class GestureKind(str, Enum):
    NONE = "none"
    IDLE_PAUSE = "idle_pause"
    AIM = "aim"
    PINCH_PRIMARY = "pinch_primary"
    PINCH_SECONDARY = "pinch_secondary"
    SCROLL = "scroll"
    MODE_SWITCH_HOLD = "mode_switch_hold"
    TWO_HAND_RESIZE = "two_hand_resize"


@dataclass(frozen=True)
class LandmarkPoint:
    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class FingerStates:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool
    palm_size: float
    thumb_index_ratio: float
    thumb_middle_ratio: float
    index_pinch_reachable: bool
    middle_pinch_reachable: bool


@dataclass(frozen=True)
class GestureFrame:
    gesture: GestureKind
    mode: TrackingMode
    fingers: FingerStates
    pointer_norm: tuple[float, float]
    scroll_delta: int = 0
    mode_switch_progress: float = 0.0
    mode_switched_to: TrackingMode | None = None


def _dist2d(a: LandmarkPoint, b: LandmarkPoint) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def normalize_landmarks(raw_landmarks: Sequence[object]) -> list[LandmarkPoint]:
    """Convert MediaPipe NormalizedLandmark sequence or dicts/tuples into LandmarkPoint list."""
    pts: list[LandmarkPoint] = []
    for lm in raw_landmarks:
        if isinstance(lm, LandmarkPoint):
            pts.append(lm)
        elif hasattr(lm, "x") and hasattr(lm, "y"):
            pts.append(LandmarkPoint(float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0))))  # type: ignore[arg-type]
        elif isinstance(lm, dict):
            pts.append(LandmarkPoint(float(lm["x"]), float(lm["y"]), float(lm.get("z", 0.0))))
        else:
            x, y = lm[0], lm[1]  # type: ignore[index]
            z = lm[2] if len(lm) > 2 else 0.0  # type: ignore[arg-type]
            pts.append(LandmarkPoint(float(x), float(y), float(z)))
    return pts


def analyze_fingers(landmarks: Sequence[LandmarkPoint]) -> FingerStates:
    """Compute rotation-robust extension flags and scale-invariant pinch ratios."""
    if len(landmarks) < 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")

    wrist = landmarks[WRIST]
    palm_size = max(1e-4, _dist2d(wrist, landmarks[MIDDLE_MCP]))

    def _is_finger_extended(mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
        wrist_to_tip = _dist2d(wrist, landmarks[tip_idx])
        wrist_to_pip = _dist2d(wrist, landmarks[pip_idx])
        mcp_to_tip = _dist2d(landmarks[mcp_idx], landmarks[tip_idx])
        mcp_to_pip = _dist2d(landmarks[mcp_idx], landmarks[pip_idx])
        return (wrist_to_tip > wrist_to_pip * 1.10) and (mcp_to_tip > mcp_to_pip * 1.15)

    # Thumb extension measured outward relative to index MCP & pinky MCP
    thumb_spread = _dist2d(landmarks[THUMB_TIP], landmarks[PINKY_MCP]) / palm_size
    thumb_ip_spread = _dist2d(landmarks[THUMB_IP], landmarks[PINKY_MCP]) / palm_size
    thumb_ext = thumb_spread > thumb_ip_spread * 1.08 and thumb_spread > 0.72

    index_ext = _is_finger_extended(INDEX_MCP, INDEX_PIP, INDEX_TIP)
    middle_ext = _is_finger_extended(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP)
    ring_ext = _is_finger_extended(RING_MCP, RING_PIP, RING_TIP)
    pinky_ext = _is_finger_extended(PINKY_MCP, PINKY_PIP, PINKY_TIP)

    thumb_index_ratio = _dist2d(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / palm_size
    thumb_middle_ratio = _dist2d(landmarks[THUMB_TIP], landmarks[MIDDLE_TIP]) / palm_size

    # A fingertip can only form an intentional pinch when it is in front of its knuckle,
    # preventing curled fingers during pointing or a closed fist from triggering pinches.
    index_pinch_reachable = (
        _dist2d(wrist, landmarks[INDEX_TIP]) > _dist2d(wrist, landmarks[INDEX_MCP]) * 1.02
        and _dist2d(wrist, landmarks[INDEX_TIP]) > palm_size * 0.95
    )
    middle_pinch_reachable = (
        _dist2d(wrist, landmarks[MIDDLE_TIP]) > _dist2d(wrist, landmarks[MIDDLE_MCP]) * 1.02
        and _dist2d(wrist, landmarks[MIDDLE_TIP]) > palm_size * 0.95
    )

    return FingerStates(
        thumb=thumb_ext,
        index=index_ext,
        middle=middle_ext,
        ring=ring_ext,
        pinky=pinky_ext,
        palm_size=palm_size,
        thumb_index_ratio=thumb_index_ratio,
        thumb_middle_ratio=thumb_middle_ratio,
        index_pinch_reachable=index_pinch_reachable,
        middle_pinch_reachable=middle_pinch_reachable,
    )


class SmoothCursorMapper:
    """Maps normalized camera coordinates inside an ergonomic sub-box to virtual screen pixels."""

    def __init__(
        self,
        margin_x: float = 0.14,
        margin_top: float = 0.12,
        margin_bottom: float = 0.22,
        smoothing: float = 0.35,
        deadzone_px: float = 3.5,
    ) -> None:
        self.margin_x = margin_x
        self.margin_top = margin_top
        self.margin_bottom = margin_bottom
        self.smoothing = max(0.05, min(1.0, smoothing))
        self.deadzone_px = max(0.0, deadzone_px)
        self._curr_x: float | None = None
        self._curr_y: float | None = None

    def reset(self) -> None:
        self._curr_x = None
        self._curr_y = None

    def map_to_screen(
        self,
        norm_x: float,
        norm_y: float,
        screen_bounds: tuple[int, int, int, int],
    ) -> tuple[int, int]:
        """Map [0, 1] camera coordinates to smoothed screen pixel coordinates."""
        left, top, width, height = screen_bounds
        span_x = max(0.1, 1.0 - 2.0 * self.margin_x)
        span_y = max(0.1, 1.0 - self.margin_top - self.margin_bottom)

        rel_x = max(0.0, min(1.0, (norm_x - self.margin_x) / span_x))
        rel_y = max(0.0, min(1.0, (norm_y - self.margin_top) / span_y))

        target_x = left + rel_x * max(1, width - 1)
        target_y = top + rel_y * max(1, height - 1)

        if self._curr_x is None or self._curr_y is None:
            self._curr_x = target_x
            self._curr_y = target_y
            return int(round(self._curr_x)), int(round(self._curr_y))

        dx = target_x - self._curr_x
        dy = target_y - self._curr_y
        dist = math.hypot(dx, dy)
        if dist < self.deadzone_px:
            return int(round(self._curr_x)), int(round(self._curr_y))

        # Adaptive gain: fast responsive tracking on sweeps, steady when aiming carefully
        adaptive_alpha = min(0.92, self.smoothing + min(0.38, dist / 300.0))
        self._curr_x += dx * adaptive_alpha
        self._curr_y += dy * adaptive_alpha
        return int(round(self._curr_x)), int(round(self._curr_y))


class GestureRecognizer:
    """Stateful gesture classifier with pinch hysteresis, scroll delta, and safe mode switching."""

    def __init__(
        self,
        initial_mode: TrackingMode = TrackingMode.WINDOW_MOVE,
        pinch_ratio_threshold: float = 0.46,
        pinch_release_ratio: float = 0.58,
        scroll_sensitivity: int = 45,
        mode_switch_hold_sec: float = 0.75,
        mode_switch_cooldown_sec: float = 1.5,
    ) -> None:
        self.mode = initial_mode
        self.pinch_ratio_threshold = pinch_ratio_threshold
        self.pinch_release_ratio = max(pinch_ratio_threshold + 0.04, pinch_release_ratio)
        self.scroll_sensitivity = scroll_sensitivity
        self.mode_switch_hold_sec = mode_switch_hold_sec
        self.mode_switch_cooldown_sec = mode_switch_cooldown_sec

        self._primary_pinched = False
        self._secondary_pinched = False
        self._prev_scroll_y: float | None = None
        self._mode_hold_start: float | None = None
        self._last_mode_switch_time: float = -999.0

    def set_mode(self, mode: TrackingMode) -> None:
        self.mode = mode
        self._primary_pinched = False
        self._secondary_pinched = False
        self._prev_scroll_y = None
        self._mode_hold_start = None

    def toggle_mode(self) -> TrackingMode:
        new_mode = (
            TrackingMode.AIR_MOUSE
            if self.mode == TrackingMode.WINDOW_MOVE
            else TrackingMode.WINDOW_MOVE
        )
        self.set_mode(new_mode)
        return new_mode

    def update(self, landmarks: Sequence[LandmarkPoint], now: float | None = None) -> GestureFrame:
        """Classify current hand frame into a clean, jitter-free GestureFrame."""
        ts = time.monotonic() if now is None else now
        fingers = analyze_fingers(landmarks)

        # Open palm (all 4 fingers extended and unpinched) is always a safe neutral/release state
        is_unpinched = (
            fingers.thumb_index_ratio >= self.pinch_release_ratio
            and fingers.thumb_middle_ratio >= self.pinch_release_ratio
        )
        if fingers.index and fingers.middle and fingers.ring and fingers.pinky and is_unpinched:
            self._primary_pinched = False
            self._secondary_pinched = False
            self._prev_scroll_y = None
            self._mode_hold_start = None
            return GestureFrame(
                gesture=GestureKind.IDLE_PAUSE,
                mode=self.mode,
                fingers=fingers,
                pointer_norm=(landmarks[INDEX_TIP].x, landmarks[INDEX_TIP].y),
            )

        # 3-finger pose (index + middle + ring up, pinky down, unpinched) -> hold to switch mode
        if fingers.index and fingers.middle and fingers.ring and not fingers.pinky and is_unpinched:
            self._primary_pinched = False
            self._secondary_pinched = False
            self._prev_scroll_y = None
            if ts - self._last_mode_switch_time >= self.mode_switch_cooldown_sec:
                if self._mode_hold_start is None:
                    self._mode_hold_start = ts
                elapsed = ts - self._mode_hold_start
                progress = min(1.0, elapsed / max(0.1, self.mode_switch_hold_sec))
                if elapsed >= self.mode_switch_hold_sec:
                    switched = self.toggle_mode()
                    self._last_mode_switch_time = ts
                    return GestureFrame(
                        gesture=GestureKind.MODE_SWITCH_HOLD,
                        mode=self.mode,
                        fingers=fingers,
                        pointer_norm=(landmarks[INDEX_TIP].x, landmarks[INDEX_TIP].y),
                        mode_switch_progress=1.0,
                        mode_switched_to=switched,
                    )
                return GestureFrame(
                    gesture=GestureKind.MODE_SWITCH_HOLD,
                    mode=self.mode,
                    fingers=fingers,
                    pointer_norm=(landmarks[INDEX_TIP].x, landmarks[INDEX_TIP].y),
                    mode_switch_progress=progress,
                )

        self._mode_hold_start = None

        # Pinch detection with hysteresis (supports both curled-hand pinch and open 'OK' pinch)
        if not fingers.index_pinch_reachable:
            self._primary_pinched = False
        elif self._primary_pinched:
            # Stay latched cleanly while thumb+index remain within release threshold
            self._primary_pinched = fingers.thumb_index_ratio < self.pinch_release_ratio
        else:
            self._primary_pinched = (
                fingers.thumb_index_ratio < self.pinch_ratio_threshold
                and fingers.thumb_index_ratio <= fingers.thumb_middle_ratio + 0.04
            )

        if self._primary_pinched or not fingers.middle_pinch_reachable:
            self._secondary_pinched = False
        elif self._secondary_pinched:
            self._secondary_pinched = fingers.thumb_middle_ratio < self.pinch_release_ratio
        else:
            self._secondary_pinched = fingers.thumb_middle_ratio < self.pinch_ratio_threshold

        if self._primary_pinched:
            self._prev_scroll_y = None
            return GestureFrame(
                gesture=GestureKind.PINCH_PRIMARY,
                mode=self.mode,
                fingers=fingers,
                pointer_norm=(landmarks[INDEX_TIP].x, landmarks[INDEX_TIP].y),
            )

        if self._secondary_pinched:
            self._prev_scroll_y = None
            return GestureFrame(
                gesture=GestureKind.PINCH_SECONDARY,
                mode=self.mode,
                fingers=fingers,
                pointer_norm=(landmarks[INDEX_TIP].x, landmarks[INDEX_TIP].y),
            )

        # 2 fingers up (index + middle, ring & pinky down) -> smooth vertical scroll
        if fingers.index and fingers.middle and not fingers.ring and not fingers.pinky:
            mid_y = (landmarks[INDEX_TIP].y + landmarks[MIDDLE_TIP].y) * 0.5
            scroll_delta = 0
            if self._prev_scroll_y is not None:
                dy = self._prev_scroll_y - mid_y
                if abs(dy) > 0.008:
                    scroll_delta = int(round(dy * self.scroll_sensitivity * 25))
            self._prev_scroll_y = mid_y
            return GestureFrame(
                gesture=GestureKind.SCROLL,
                mode=self.mode,
                fingers=fingers,
                pointer_norm=(landmarks[INDEX_TIP].x, landmarks[INDEX_TIP].y),
                scroll_delta=scroll_delta,
            )

        self._prev_scroll_y = None

        # Index finger pointing -> cursor aim & hovered application preview
        if fingers.index and not fingers.middle and not fingers.ring and not fingers.pinky:
            return GestureFrame(
                gesture=GestureKind.AIM,
                mode=self.mode,
                fingers=fingers,
                pointer_norm=(landmarks[INDEX_TIP].x, landmarks[INDEX_TIP].y),
            )

        # Closed fist or relaxed non-aim posture -> safe idle
        return GestureFrame(
            gesture=GestureKind.IDLE_PAUSE,
            mode=self.mode,
            fingers=fingers,
            pointer_norm=(landmarks[INDEX_TIP].x, landmarks[INDEX_TIP].y),
        )


class LandmarkSmoother:
    """Applies light exponential smoothing across consecutive live frames to reduce jitter."""

    def __init__(self, alpha: float = 0.65) -> None:
        self.alpha = max(0.1, min(1.0, alpha))
        self._prev: list[LandmarkPoint] | None = None

    def reset(self) -> None:
        self._prev = None

    def smooth(self, landmarks: Sequence[LandmarkPoint]) -> list[LandmarkPoint]:
        if self._prev is None or len(self._prev) != len(landmarks):
            self._prev = list(landmarks)
            return list(landmarks)
        a = self.alpha
        b = 1.0 - a
        out = [
            LandmarkPoint(
                x=a * cur.x + b * prev.x,
                y=a * cur.y + b * prev.y,
                z=a * cur.z + b * prev.z,
            )
            for cur, prev in zip(landmarks, self._prev)
        ]
        self._prev = out
        return out


class TwoHandResizeTracker:
    """Detects simultaneous two-hand pinches and outputs a smooth zoom/resize scale."""

    def __init__(
        self,
        pinch_ratio_threshold: float = 0.46,
        pinch_release_ratio: float = 0.58,
    ) -> None:
        self.pinch_ratio_threshold = pinch_ratio_threshold
        self.pinch_release_ratio = pinch_release_ratio
        self._active = False
        self._anchor_dist: Optional[float] = None
        self._smoothed_scale: float = 1.0

    @property
    def is_active(self) -> bool:
        return self._active

    def reset(self) -> None:
        self._active = False
        self._anchor_dist = None
        self._smoothed_scale = 1.0

    def _is_pinched(self, landmarks: Sequence[LandmarkPoint], already_active: bool) -> bool:
        fingers = analyze_fingers(landmarks)
        if not fingers.index_pinch_reachable:
            return False
        thresh = self.pinch_release_ratio if already_active else self.pinch_ratio_threshold
        return fingers.thumb_index_ratio < thresh

    @staticmethod
    def pinch_midpoint(landmarks: Sequence[LandmarkPoint]) -> tuple[float, float]:
        return (
            (landmarks[THUMB_TIP].x + landmarks[INDEX_TIP].x) * 0.5,
            (landmarks[THUMB_TIP].y + landmarks[INDEX_TIP].y) * 0.5,
        )

    def update(
        self,
        hand_a: Sequence[LandmarkPoint],
        hand_b: Sequence[LandmarkPoint],
    ) -> Optional[float]:
        """Return scale multiplier (>1 expand, <1 shrink) when both hands pinch, else None."""
        pinch_a = self._is_pinched(hand_a, self._active)
        pinch_b = self._is_pinched(hand_b, self._active)
        if not (pinch_a and pinch_b):
            self.reset()
            return None

        ax, ay = self.pinch_midpoint(hand_a)
        bx, by = self.pinch_midpoint(hand_b)
        dist = max(0.04, math.hypot(ax - bx, ay - by))

        if not self._active or self._anchor_dist is None:
            self._active = True
            self._anchor_dist = dist
            self._smoothed_scale = 1.0
            return 1.0

        raw_scale = max(0.5, min(2.2, dist / max(0.04, self._anchor_dist)))
        self._smoothed_scale = self._smoothed_scale * 0.65 + raw_scale * 0.35
        return self._smoothed_scale
        self._prev = out
        return out
