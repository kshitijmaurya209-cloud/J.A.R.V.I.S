"""Unified OpenCV camera HUD, photo/video capture, face detection, and MediaPipe hand tracking."""

from __future__ import annotations

import datetime
import math
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from jarvis.config import (
    CAPTURES_DIR,
    HAND_LANDMARKER_MODEL_PATH,
    HAND_LANDMARKER_MODEL_URL,
    JarvisConfig,
)
from jarvis.hand_gestures import (
    HAND_CONNECTIONS,
    GestureFrame,
    GestureKind,
    GestureRecognizer,
    LandmarkPoint,
    LandmarkSmoother,
    SmoothCursorMapper,
    TrackingMode,
    TwoHandResizeTracker,
    analyze_fingers,
    normalize_landmarks,
)
from jarvis import window_manager

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except Exception:  # pragma: no cover
    mp = None  # type: ignore[assignment]
    MEDIAPIPE_AVAILABLE = False


HUD_WINDOW_TITLE = "Jarvis Vision HUD"

# Win32 mouse_event flags
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800


@dataclass
class VisionStatus:
    camera_running: bool
    preview_visible: bool
    hand_tracking_enabled: bool
    face_overlay_enabled: bool
    recording: bool
    mode: TrackingMode
    gesture: GestureKind
    target_window: str
    last_face_count: int


def ensure_hand_landmarker_model(model_path: Path = HAND_LANDMARKER_MODEL_PATH) -> Path:
    """Ensure the MediaPipe hand_landmarker.task model exists locally."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path
    urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, str(model_path))
    return model_path


class CameraVisionEngine:
    """Single-capture vision thread powering camera preview, capture, and finger-tracking window control."""

    def __init__(
        self,
        config: JarvisConfig,
        on_announce: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self.on_announce = on_announce

        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._started_event = threading.Event()
        self._start_error: Optional[str] = None

        self._camera_index = config.camera_index
        self._mirror = config.mirror_camera
        self._show_preview = False
        self._hand_tracking = False
        self._face_overlay = False
        self._recording = False
        self._video_writer: Optional[cv2.VideoWriter] = None
        self._recording_path: Optional[Path] = None

        self._latest_clean_frame: Optional[np.ndarray] = None
        self._hud_message: str = "Ready"
        self._hud_message_until: float = 0.0
        self._last_face_count: int = 0
        self._last_gesture: GestureKind = GestureKind.NONE
        self._target_window_label: str = ""
        self._last_pointer_norm: Optional[tuple[float, float]] = None

        self.landmark_smoother = LandmarkSmoother(alpha=0.78)
        self.secondary_landmark_smoother = LandmarkSmoother(alpha=0.78)
        self.two_hand_resizer = TwoHandResizeTracker(
            pinch_ratio_threshold=config.pinch_ratio_threshold,
            pinch_release_ratio=config.pinch_release_ratio,
        )
        self._resize_window_hwnd: Optional[int] = None
        self._resize_base_rect: Optional[tuple[int, int, int, int]] = None
        self.recognizer = GestureRecognizer(
            initial_mode=TrackingMode.WINDOW_MOVE,
            pinch_ratio_threshold=config.pinch_ratio_threshold,
            pinch_release_ratio=config.pinch_release_ratio,
            scroll_sensitivity=config.scroll_sensitivity,
            mode_switch_hold_sec=config.mode_switch_hold_sec,
            mode_switch_cooldown_sec=config.mode_switch_cooldown_sec,
        )
        self.cursor_mapper = SmoothCursorMapper(
            margin_x=config.tracking_margin_x,
            margin_top=config.tracking_margin_top,
            margin_bottom=config.tracking_margin_bottom,
            smoothing=config.cursor_smoothing,
            deadzone_px=config.cursor_deadzone_px,
        )
        self.drag_session = window_manager.WindowDragSession(
            edge_snap_px=config.aero_edge_snap_px
        )

        self._mouse_left_down = False
        self._prev_secondary_pinch = False
        self._pinch_active_started_at: Optional[float] = None
        self._pinch_start_pos: Optional[tuple[int, int]] = None
        self._pinch_drag_engaged: bool = False
        self._last_click_time: float = -999.0
        self._face_cascade = self._load_face_cascade()

    @staticmethod
    def _load_face_cascade() -> Optional[cv2.CascadeClassifier]:
        try:
            cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            cascade = cv2.CascadeClassifier(cascade_path)
            if not cascade.empty():
                return cascade
        except Exception:
            pass
        return None

    def set_hud_status(self, message: str, ttl_sec: float = 4.0) -> None:
        with self._lock:
            self._hud_message = message[:90]
            self._hud_message_until = time.monotonic() + ttl_sec

    def get_status(self) -> VisionStatus:
        with self._lock:
            return VisionStatus(
                camera_running=bool(self._thread and self._thread.is_alive()),
                preview_visible=self._show_preview,
                hand_tracking_enabled=self._hand_tracking,
                face_overlay_enabled=self._face_overlay,
                recording=self._recording,
                mode=self.recognizer.mode,
                gesture=self._last_gesture,
                target_window=self._target_window_label,
                last_face_count=self._last_face_count,
            )

    def _ensure_loop_running(self) -> tuple[bool, str]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return True, ""
            self._stop_event.clear()
            self._started_event.clear()
            self._start_error = None
            self._thread = threading.Thread(
                target=self._vision_loop,
                daemon=True,
                name="JarvisVisionHUD",
            )
            self._thread.start()

        if not self._started_event.wait(timeout=6.0):
            return False, "Camera timed out while starting."
        if self._start_error:
            return False, self._start_error
        return True, ""

    def open_camera(self, face_overlay: bool = False) -> str:
        with self._lock:
            self._show_preview = True
            if face_overlay:
                self._face_overlay = True
        ok, err = self._ensure_loop_running()
        if not ok:
            return err
        self.set_hud_status("Camera feed opened")
        return "Camera is now open."

    def close_camera(self) -> str:
        self._release_all_interactions()
        with self._lock:
            self._hand_tracking = False
            self._show_preview = False
            self._face_overlay = False
            self._stop_recording_locked()
            thread = self._thread
        self._stop_event.set()
        if thread and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            self._thread = None
            self._latest_clean_frame = None
        return "Camera closed."

    def shutdown(self) -> None:
        self.close_camera()

    def start_hand_tracking(self, mode: TrackingMode = TrackingMode.WINDOW_MOVE) -> str:
        if not MEDIAPIPE_AVAILABLE:
            return "MediaPipe is not installed, so hand tracking cannot start."
        try:
            ensure_hand_landmarker_model()
        except Exception as exc:
            return f"Could not load hand landmarker model: {exc}"

        with self._lock:
            self.recognizer.set_mode(mode)
            self.cursor_mapper.reset()
            self._show_preview = True
            self._hand_tracking = True

        ok, err = self._ensure_loop_running()
        if not ok:
            with self._lock:
                self._hand_tracking = False
            return err

        mode_label = "Window Move mode" if mode == TrackingMode.WINDOW_MOVE else "Air Mouse mode"
        self.set_hud_status(f"Finger tracking active ({mode_label})")
        return (
            f"Finger tracking started in {mode_label}. "
            "Point index finger to aim, quick-pinch thumb and index to left-click, "
            "hold or drag pinch to move any app window, and pinch thumb and middle to right-click."
        )

    def stop_hand_tracking(self) -> str:
        self._release_all_interactions()
        with self._lock:
            self._hand_tracking = False
            self._last_gesture = GestureKind.NONE
            self._target_window_label = ""
        self.set_hud_status("Finger tracking paused")
        return "Finger tracking stopped."

    def set_tracking_mode(self, mode: TrackingMode) -> str:
        self._release_all_interactions()
        with self._lock:
            self.recognizer.set_mode(mode)
        label = "Window Move mode" if mode == TrackingMode.WINDOW_MOVE else "Air Mouse mode"
        self.set_hud_status(f"Switched to {label}")
        return f"Switched finger tracking to {label}."

    def toggle_mirror(self) -> str:
        with self._lock:
            self._mirror = not self._mirror
            state = "enabled" if self._mirror else "disabled"
        self.set_hud_status(f"Camera mirror {state}")
        return f"Camera mirror {state}."

    def switch_camera(self) -> str:
        was_running = self.get_status().camera_running
        was_tracking = self.get_status().hand_tracking_enabled
        was_preview = self.get_status().preview_visible
        mode = self.recognizer.mode
        if was_running:
            self.close_camera()
        with self._lock:
            self._camera_index = (self._camera_index + 1) % 3
            new_idx = self._camera_index
        if was_tracking:
            return self.start_hand_tracking(mode=mode)
        if was_preview:
            return self.open_camera()
        return f"Switched active camera index to {new_idx}."

    def set_face_overlay(self, enabled: bool) -> str:
        with self._lock:
            self._face_overlay = enabled
            if enabled:
                self._show_preview = True
        if enabled:
            ok, err = self._ensure_loop_running()
            if not ok:
                return err
        return "Face detection overlay enabled." if enabled else "Face detection overlay disabled."

    def _grab_single_frame_transient(self) -> Optional[np.ndarray]:
        cap = self._open_capture(self._camera_index)
        if cap is None:
            return None
        try:
            frame = None
            for _ in range(6):
                ok, frm = cap.read()
                if ok and frm is not None:
                    frame = frm
            if frame is not None and self._mirror:
                frame = cv2.flip(frame, 1)
            return frame
        finally:
            cap.release()

    def capture_photo(self) -> tuple[Optional[Path], str]:
        """Save a PNG photo from the active camera or a quick transient capture."""
        CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
        with self._lock:
            frame = None if self._latest_clean_frame is None else self._latest_clean_frame.copy()
        if frame is None:
            frame = self._grab_single_frame_transient()
        if frame is None:
            return None, "Could not access the webcam to take a photo."

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = CAPTURES_DIR / f"photo_{ts}.png"
        cv2.imwrite(str(out_path), frame)
        self.set_hud_status(f"Photo saved: {out_path.name}")
        return out_path, f"Photo captured and saved as {out_path.name}."

    def get_current_frame_jpeg(self) -> Optional[bytes]:
        """Return JPEG bytes of current or transient camera frame for vision analysis."""
        with self._lock:
            frame = None if self._latest_clean_frame is None else self._latest_clean_frame.copy()
        if frame is None:
            frame = self._grab_single_frame_transient()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame)
        return buf.tobytes() if ok else None

    def count_faces_now(self) -> tuple[int, str]:
        """Count faces visible in the camera right now."""
        with self._lock:
            frame = None if self._latest_clean_frame is None else self._latest_clean_frame.copy()
        if frame is None:
            frame = self._grab_single_frame_transient()
        if frame is None:
            return 0, "Could not access the webcam."

        faces = self._detect_faces(frame)
        count = len(faces)
        with self._lock:
            self._last_face_count = count
        if count == 0:
            return 0, "I do not see any faces in front of the camera right now."
        if count == 1:
            return 1, "I see 1 face in front of the camera."
        return count, f"I see {count} faces in front of the camera."

    def start_recording(self) -> str:
        CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if self._recording:
                return "Video recording is already running."
            self._show_preview = True
        ok, err = self._ensure_loop_running()
        if not ok:
            return err

        with self._lock:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = CAPTURES_DIR / f"video_{ts}.mp4"
            frame = self._latest_clean_frame
            h, w = (frame.shape[0], frame.shape[1]) if frame is not None else (
                self.config.camera_height,
                self.config.camera_width,
            )
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, 20.0, (w, h))
            if not writer.isOpened():
                return "Could not initialize video writer."
            self._video_writer = writer
            self._recording_path = out_path
            self._recording = True
        self.set_hud_status(f"Recording: {out_path.name}")
        return f"Started recording video to {out_path.name}."

    def _stop_recording_locked(self) -> Optional[Path]:
        path = self._recording_path
        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception:
                pass
        self._video_writer = None
        self._recording = False
        self._recording_path = None
        return path

    def stop_recording(self) -> str:
        with self._lock:
            if not self._recording:
                return "No video recording is currently active."
            path = self._stop_recording_locked()
        name = path.name if path else "captures"
        self.set_hud_status(f"Saved video: {name}")
        return f"Video recording stopped and saved as {name}."

    def _open_capture(self, index: int) -> Optional[cv2.VideoCapture]:
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera_height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            # Verify the backend actually delivers a valid frame
            for _ in range(3):
                ok, frm = cap.read()
                if ok and frm is not None and frm.size > 0:
                    return cap
            cap.release()
        return None

    def _detect_faces(self, bgr_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self._face_cascade is None:
            return []
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        rects = self._face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60))
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in rects]

    def _release_all_interactions(self) -> None:
        if self.drag_session.is_dragging:
            cx, cy = window_manager.get_cursor_pos()
            self.drag_session.end_drag(cx, cy)
        if self._mouse_left_down:
            window_manager.send_mouse_event(MOUSEEVENTF_LEFTUP)
            self._mouse_left_down = False
        self._prev_secondary_pinch = False
        self._pinch_active_started_at = None
        self._pinch_start_pos = None
        self._pinch_drag_engaged = False

    def _clear_two_hand_resize(self) -> None:
        self.two_hand_resizer.reset()
        self._resize_window_hwnd = None
        self._resize_base_rect = None

    def _trigger_left_click(self, x: int, y: int, now: float) -> None:
        window_manager.set_cursor_pos(x, y)
        window_manager.send_mouse_event(MOUSEEVENTF_LEFTDOWN)
        window_manager.send_mouse_event(MOUSEEVENTF_LEFTUP)
        if now - self._last_click_time < 0.45:
            self.set_hud_status("DOUBLE CLICK", ttl_sec=1.2)
        else:
            self.set_hud_status("LEFT CLICK", ttl_sec=1.0)
        self._last_click_time = now

    def _apply_gesture_actions(self, frame_data: GestureFrame) -> tuple[str, Optional[str]]:
        """Execute cursor movement, finger click (tap/right-click), window grab/move, and scroll."""
        now = time.monotonic()
        self._last_pointer_norm = frame_data.pointer_norm
        screen_bounds = window_manager.get_virtual_screen_bounds()
        mapped_cx, mapped_cy = self.cursor_mapper.map_to_screen(
            frame_data.pointer_norm[0],
            frame_data.pointer_norm[1],
            screen_bounds,
        )

        if frame_data.mode_switched_to is not None:
            self._release_all_interactions()
            mode_label = (
                "Window Move Mode"
                if frame_data.mode_switched_to == TrackingMode.WINDOW_MOVE
                else "Air Mouse Mode"
            )
            self.set_hud_status(f"Mode switched -> {mode_label}")
            if self.on_announce:
                self.on_announce(f"Switched to {mode_label}")
            return "", None

        # Secondary pinch (Thumb + Middle): Right Click on rising edge in any mode
        if frame_data.gesture == GestureKind.PINCH_SECONDARY:
            if not self._prev_secondary_pinch:
                window_manager.set_cursor_pos(mapped_cx, mapped_cy)
                window_manager.send_mouse_event(MOUSEEVENTF_RIGHTDOWN)
                window_manager.send_mouse_event(MOUSEEVENTF_RIGHTUP)
                self.set_hud_status("RIGHT CLICK", ttl_sec=1.0)
                self._prev_secondary_pinch = True
            return self._target_window_label, None
        self._prev_secondary_pinch = False

        # Scroll gesture (Index + Middle V-sign)
        if frame_data.gesture == GestureKind.SCROLL:
            self._release_all_interactions()
            if frame_data.scroll_delta != 0:
                window_manager.send_mouse_event(MOUSEEVENTF_WHEEL, frame_data.scroll_delta)
            return self._target_window_label, None

        # Primary pinch (Thumb + Index):
        #   - Quick tap (< 0.24s & < 14px movement) => LEFT CLICK (2 fast taps => DOUBLE CLICK)
        #   - Hold >= 0.24s OR move >= 14px => Grab & Move Window (or Left Drag in Air Mouse mode)
        if frame_data.gesture == GestureKind.PINCH_PRIMARY:
            if self._pinch_active_started_at is None:
                self._pinch_active_started_at = now
                self._pinch_start_pos = (mapped_cx, mapped_cy)
                self._pinch_drag_engaged = False
                window_manager.set_cursor_pos(mapped_cx, mapped_cy)
                return self._target_window_label, None

            start_x, start_y = self._pinch_start_pos or (mapped_cx, mapped_cy)
            move_dist = math.hypot(mapped_cx - start_x, mapped_cy - start_y)
            hold_dur = now - self._pinch_active_started_at

            if not self._pinch_drag_engaged:
                if move_dist >= 14.0 or hold_dur >= 0.24:
                    self._pinch_drag_engaged = True
                    if frame_data.mode == TrackingMode.WINDOW_MOVE:
                        grabbed = self.drag_session.begin_drag(start_x, start_y)
                        if grabbed:
                            self._target_window_label = grabbed.short_label
                    else:
                        window_manager.set_cursor_pos(start_x, start_y)
                        window_manager.send_mouse_event(MOUSEEVENTF_LEFTDOWN)
                        self._mouse_left_down = True
                else:
                    # Keep cursor steady at tap spot until tap vs drag resolves
                    return self._target_window_label, None

            window_manager.set_cursor_pos(mapped_cx, mapped_cy)
            if frame_data.mode == TrackingMode.WINDOW_MOVE:
                if self.drag_session.is_dragging:
                    snap_hint = self.drag_session.update_drag(mapped_cx, mapped_cy)
                    label = self.drag_session.active_window.short_label if self.drag_session.active_window else ""
                    self._target_window_label = label
                    return label, snap_hint
                return "No movable app under finger", None
            return self._target_window_label, None

        # Primary pinch released -> execute click if it was a quick tap, else finish drag
        if self._pinch_active_started_at is not None:
            if not self._pinch_drag_engaged and self._pinch_start_pos is not None:
                tx, ty = self._pinch_start_pos
                self._trigger_left_click(tx, ty, now)
            self._pinch_active_started_at = None
            self._pinch_start_pos = None
            self._pinch_drag_engaged = False

        if self.drag_session.is_dragging:
            applied = self.drag_session.end_drag(mapped_cx, mapped_cy)
            if applied:
                self.set_hud_status(f"Snapped window: {applied.upper()}")
        if self._mouse_left_down:
            window_manager.send_mouse_event(MOUSEEVENTF_LEFTUP)
            self._mouse_left_down = False

        if frame_data.gesture == GestureKind.AIM:
            window_manager.set_cursor_pos(mapped_cx, mapped_cy)
            hovered = window_manager.get_window_at_point(mapped_cx, mapped_cy)
            self._target_window_label = hovered.short_label if hovered else "Desktop"
            return self._target_window_label, None

        return self._target_window_label, None

    def _draw_hand_skeleton(
        self,
        canvas: np.ndarray,
        landmarks: list[LandmarkPoint],
        gesture: GestureKind,
    ) -> None:
        h, w = canvas.shape[:2]
        if gesture == GestureKind.PINCH_PRIMARY:
            color = (0, 220, 120)  # Emerald green when grabbing/moving
        elif gesture == GestureKind.SCROLL:
            color = (0, 200, 255)  # Gold
        elif gesture == GestureKind.IDLE_PAUSE:
            color = (160, 160, 160)
        else:
            color = (255, 210, 40)  # Cyan-blue

        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for idx, (px, py) in enumerate(pts):
            radius = 6 if idx in (4, 8, 12) else 4
            dot_color = (255, 255, 255) if idx in (4, 8) else color
            cv2.circle(canvas, (px, py), radius, dot_color, -1, cv2.LINE_AA)

    def _draw_hud(
        self,
        canvas: np.ndarray,
        fps: float,
        gesture_frame: Optional[GestureFrame],
        target_label: str,
        snap_hint: Optional[str],
        faces: list[tuple[int, int, int, int]],
    ) -> None:
        h, w = canvas.shape[:2]

        # Face rectangles
        for (fx, fy, fw, fh) in faces:
            cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), (0, 220, 255), 2)
            cv2.putText(
                canvas,
                "FACE",
                (fx, max(20, fy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )

        # Active tracking zone box & pointer crosshair
        if self._hand_tracking:
            x1 = int(w * self.config.tracking_margin_x)
            x2 = int(w * (1.0 - self.config.tracking_margin_x))
            y1 = int(h * self.config.tracking_margin_top)
            y2 = int(h * (1.0 - self.config.tracking_margin_bottom))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 180, 70), 1, cv2.LINE_AA)
            if self._last_pointer_norm is not None:
                px = int(self._last_pointer_norm[0] * w)
                py = int(self._last_pointer_norm[1] * h)
                cv2.circle(canvas, (px, py), 10, (0, 255, 180), 2, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)

        # Top translucent HUD bar
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 68), (18, 22, 30), -1)
        cv2.rectangle(overlay, (0, h - 38), (w, h), (18, 22, 30), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

        mode_str = "WINDOW MOVE" if self.recognizer.mode == TrackingMode.WINDOW_MOVE else "AIR MOUSE"
        rec_tag = " | REC" if self._recording else ""
        header = f"JARVIS VISION HUD  |  {fps:.0f} FPS{rec_tag}"
        cv2.putText(canvas, header, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 80), 2, cv2.LINE_AA)

        if self._hand_tracking:
            g_name = gesture_frame.gesture.value.upper() if gesture_frame else "SEARCHING HAND"
            drag_prefix = "MOVING: " if self.drag_session.is_dragging else "APP: "
            app_info = f" | {drag_prefix}{target_label}" if target_label else ""
            snap_info = f" [SNAP {snap_hint.upper()}]" if snap_hint else ""
            sub = f"MODE: {mode_str}  |  GESTURE: {g_name}{app_info}{snap_info}"
            cv2.putText(canvas, sub[:95], (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 255, 190), 1, cv2.LINE_AA)

            if gesture_frame and gesture_frame.gesture == GestureKind.MODE_SWITCH_HOLD and gesture_frame.mode_switch_progress > 0:
                bar_w = int(220 * gesture_frame.mode_switch_progress)
                cv2.rectangle(canvas, (w - 240, 18), (w - 20, 34), (70, 70, 70), -1)
                cv2.rectangle(canvas, (w - 240, 18), (w - 240 + bar_w, 34), (0, 230, 255), -1)
                cv2.putText(canvas, "SWITCHING MODE", (w - 240, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 230, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "Camera Active  |  Say 'start finger tracking' to move apps", (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 220, 235), 1, cv2.LINE_AA)

        # Bottom shortcut & status bar
        with self._lock:
            msg = self._hud_message if time.monotonic() < self._hud_message_until else ""
        footer = msg if msg else "[M] Mode  [F] Faces  [P] Photo  [R] Record  [Q/ESC] Close"
        cv2.putText(canvas, footer[:96], (14, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (215, 225, 235), 1, cv2.LINE_AA)

    def _create_landmarker(self):
        if not MEDIAPIPE_AVAILABLE:
            return None
        model_path = ensure_hand_landmarker_model()
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        return HandLandmarker.create_from_options(options)

    def _vision_loop(self) -> None:
        window_manager.enable_dpi_awareness()
        cap = self._open_capture(self._camera_index)
        if cap is None:
            self._start_error = f"Could not open webcam (camera index {self._camera_index})."
            self._started_event.set()
            return

        landmarker = None
        last_ts_ms = 0
        prev_time = time.perf_counter()
        fps = 30.0
        window_created = False
        failed_reads = 0
        last_hand_seen_time = 0.0

        self._started_event.set()
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    failed_reads += 1
                    if failed_reads >= 25:
                        cap.release()
                        cap = self._open_capture(self._camera_index)
                        failed_reads = 0
                        if cap is None:
                            self.set_hud_status("Webcam disconnected")
                            if self.on_announce:
                                self.on_announce("Webcam stream disconnected.")
                            break
                    time.sleep(0.015)
                    continue
                failed_reads = 0

                with self._lock:
                    mirror = self._mirror
                    show_preview = self._show_preview
                    hand_enabled = self._hand_tracking
                    face_enabled = self._face_overlay
                    writer = self._video_writer if self._recording else None

                if mirror:
                    frame = cv2.flip(frame, 1)

                with self._lock:
                    self._latest_clean_frame = frame.copy()

                if writer is not None:
                    try:
                        writer.write(frame)
                    except Exception:
                        pass

                now_perf = time.perf_counter()
                dt = max(1e-4, now_perf - prev_time)
                prev_time = now_perf
                fps = fps * 0.85 + (1.0 / dt) * 0.15

                gesture_frame: Optional[GestureFrame] = None
                target_label = self._target_window_label
                snap_hint: Optional[str] = None
                detected_landmarks: Optional[list[LandmarkPoint]] = None
                secondary_landmarks: Optional[list[LandmarkPoint]] = None
                two_hand_resize_active = False

                if hand_enabled:
                    if landmarker is None:
                        try:
                            landmarker = self._create_landmarker()
                        except Exception as exc:
                            self.set_hud_status(f"Hand model error: {exc}")
                            with self._lock:
                                self._hand_tracking = False
                            landmarker = None

                    if landmarker is not None:
                        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        last_ts_ms = max(last_ts_ms + 1, int(time.monotonic() * 1000))
                        result = landmarker.detect_for_video(mp_image, last_ts_ms)
                        now_mono = time.monotonic()
                        if result and result.hand_landmarks:
                            raw_lms = normalize_landmarks(result.hand_landmarks[0])
                            detected_landmarks = self.landmark_smoother.smooth(raw_lms)
                            last_hand_seen_time = now_mono

                            resize_scale: Optional[float] = None
                            if len(result.hand_landmarks) >= 2:
                                raw_lms2 = normalize_landmarks(result.hand_landmarks[1])
                                secondary_landmarks = self.secondary_landmark_smoother.smooth(raw_lms2)
                                resize_scale = self.two_hand_resizer.update(detected_landmarks, secondary_landmarks)
                            else:
                                self.secondary_landmark_smoother.reset()
                                self._clear_two_hand_resize()

                            if resize_scale is not None and secondary_landmarks is not None:
                                two_hand_resize_active = True
                                self._release_all_interactions()
                                self._last_gesture = GestureKind.TWO_HAND_RESIZE
                                if self._resize_window_hwnd is None:
                                    win_info = window_manager.get_foreground_eligible_window()
                                    if win_info is None:
                                        mid_x = (detected_landmarks[8].x + secondary_landmarks[8].x) * 0.5
                                        mid_y = (detected_landmarks[8].y + secondary_landmarks[8].y) * 0.5
                                        bounds = window_manager.get_virtual_screen_bounds()
                                        sx, sy = self.cursor_mapper.map_to_screen(mid_x, mid_y, bounds)
                                        win_info = window_manager.get_window_at_point(sx, sy)
                                    if win_info is not None:
                                        self._resize_window_hwnd = win_info.hwnd
                                        self._resize_base_rect = win_info.rect
                                        target_label = win_info.short_label
                                        self._target_window_label = target_label
                                if self._resize_window_hwnd and self._resize_base_rect:
                                    window_manager.resize_window_by_scale(
                                        self._resize_window_hwnd,
                                        resize_scale,
                                        self._resize_base_rect,
                                    )
                                self.set_hud_status(f"2-HAND RESIZE {int(round(resize_scale * 100))}%", ttl_sec=0.6)
                                gesture_frame = GestureFrame(
                                    gesture=GestureKind.TWO_HAND_RESIZE,
                                    mode=self.recognizer.mode,
                                    fingers=analyze_fingers(detected_landmarks),
                                    pointer_norm=(detected_landmarks[8].x, detected_landmarks[8].y),
                                )
                            else:
                                self._resize_window_hwnd = None
                                self._resize_base_rect = None
                                gesture_frame = self.recognizer.update(detected_landmarks, now=now_mono)
                                self._last_gesture = gesture_frame.gesture
                                target_label, snap_hint = self._apply_gesture_actions(gesture_frame)
                        else:
                            # 250ms grace window avoids dropping an app during quick hand blur
                            if now_mono - last_hand_seen_time >= 0.25:
                                self._last_gesture = GestureKind.NONE
                                self._last_pointer_norm = None
                                self.landmark_smoother.reset()
                                self.secondary_landmark_smoother.reset()
                                self._clear_two_hand_resize()
                                self._release_all_interactions()
                else:
                    if self.drag_session.is_dragging or self._mouse_left_down or self._resize_window_hwnd:
                        self._clear_two_hand_resize()
                        self._release_all_interactions()

                faces: list[tuple[int, int, int, int]] = []
                if face_enabled:
                    faces = self._detect_faces(frame)
                    with self._lock:
                        self._last_face_count = len(faces)

                if show_preview:
                    display = frame.copy()
                    if detected_landmarks is not None and gesture_frame is not None:
                        self._draw_hand_skeleton(display, detected_landmarks, gesture_frame.gesture)
                    if secondary_landmarks is not None:
                        sec_gesture = GestureKind.TWO_HAND_RESIZE if two_hand_resize_active else GestureKind.IDLE_PAUSE
                        self._draw_hand_skeleton(display, secondary_landmarks, sec_gesture)
                        if two_hand_resize_active and detected_landmarks is not None:
                            fh_d, fw_d = display.shape[:2]
                            ax, ay = TwoHandResizeTracker.pinch_midpoint(detected_landmarks)
                            bx, by = TwoHandResizeTracker.pinch_midpoint(secondary_landmarks)
                            cv2.line(
                                display,
                                (int(ax * fw_d), int(ay * fh_d)),
                                (int(bx * fw_d), int(by * fh_d)),
                                (0, 235, 255),
                                3,
                                cv2.LINE_AA,
                            )
                    self._draw_hud(display, fps, gesture_frame, target_label, snap_hint, faces)

                    if not window_created:
                        fh, fw = frame.shape[:2]
                        hud_w = 460
                        hud_h = max(230, int(round(hud_w * fh / max(1, fw))))
                        sw, sh = window_manager.get_primary_screen_size()
                        hud_x = max(20, sw - hud_w - 24)
                        hud_y = max(20, sh - hud_h - 68)
                        cv2.namedWindow(HUD_WINDOW_TITLE, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(HUD_WINDOW_TITLE, hud_w, hud_h)
                        cv2.moveWindow(HUD_WINDOW_TITLE, hud_x, hud_y)
                        try:
                            cv2.setWindowProperty(HUD_WINDOW_TITLE, cv2.WND_PROP_TOPMOST, 1)
                        except Exception:
                            pass
                        window_created = True
                    cv2.imshow(HUD_WINDOW_TITLE, display)
                    key = cv2.waitKey(1) & 0xFF
                    try:
                        win_closed_x = cv2.getWindowProperty(HUD_WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1
                    except Exception:
                        win_closed_x = False

                    if key in (ord("q"), 27) or win_closed_x:
                        self._release_all_interactions()
                        with self._lock:
                            self._hand_tracking = False
                            self._show_preview = False
                            self._stop_recording_locked()
                        break
                    elif key == ord("m"):
                        new_mode = self.recognizer.toggle_mode()
                        self.set_hud_status(f"Mode: {new_mode.value}")
                    elif key == ord("f"):
                        with self._lock:
                            self._face_overlay = not self._face_overlay
                    elif key == ord("p"):
                        self.capture_photo()
                    elif key == ord("r"):
                        if self.get_status().recording:
                            self.stop_recording()
                        else:
                            self.start_recording()
                else:
                    if window_created:
                        cv2.destroyWindow(HUD_WINDOW_TITLE)
                        window_created = False
                    time.sleep(0.015)
        finally:
            self._release_all_interactions()
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
            with self._lock:
                self._stop_recording_locked()
            cap.release()
            if window_created:
                try:
                    cv2.destroyWindow(HUD_WINDOW_TITLE)
                except Exception:
                    pass
