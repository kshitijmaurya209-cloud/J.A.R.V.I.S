"""Unit tests for MediaPipe hand-gesture recognition and smooth coordinate mapping."""

from __future__ import annotations

from jarvis.hand_gestures import (
    GestureKind,
    GestureRecognizer,
    LandmarkPoint,
    LandmarkSmoother,
    SmoothCursorMapper,
    TrackingMode,
    TwoHandResizeTracker,
    analyze_fingers,
)


def make_hand(
    index_up: bool = False,
    middle_up: bool = False,
    ring_up: bool = False,
    pinky_up: bool = False,
    thumb_out: bool = False,
    pinch_index: bool = False,
    pinch_middle: bool = False,
) -> list[LandmarkPoint]:
    """Construct a geometrically consistent 21-landmark synthetic hand pose."""
    pts = [LandmarkPoint(0.5, 0.8) for _ in range(21)]
    pts[0] = LandmarkPoint(0.50, 0.80)   # WRIST

    # Knuckles (MCPs) forming palm_size ~= 0.20
    pts[5] = LandmarkPoint(0.42, 0.62)   # INDEX_MCP
    pts[9] = LandmarkPoint(0.50, 0.60)   # MIDDLE_MCP
    pts[13] = LandmarkPoint(0.57, 0.62)  # RING_MCP
    pts[17] = LandmarkPoint(0.64, 0.65)  # PINKY_MCP

    def set_finger(mcp_i: int, pip_i: int, dip_i: int, tip_i: int, up: bool) -> None:
        mx, my = pts[mcp_i].x, pts[mcp_i].y
        if up:
            pts[pip_i] = LandmarkPoint(mx, my - 0.10)
            pts[dip_i] = LandmarkPoint(mx, my - 0.18)
            pts[tip_i] = LandmarkPoint(mx, my - 0.25)
        else:
            pts[pip_i] = LandmarkPoint(mx, my - 0.06)
            pts[dip_i] = LandmarkPoint(mx, my + 0.01)
            pts[tip_i] = LandmarkPoint(mx, my + 0.06)

    set_finger(5, 6, 7, 8, index_up)
    set_finger(9, 10, 11, 12, middle_up)
    set_finger(13, 14, 15, 16, ring_up)
    set_finger(17, 18, 19, 20, pinky_up)

    # Thumb landmarks
    pts[1] = LandmarkPoint(0.40, 0.75)
    pts[2] = LandmarkPoint(0.36, 0.68)
    pts[3] = LandmarkPoint(0.34, 0.62)
    if pinch_index:
        pts[8] = LandmarkPoint(0.42, 0.44)
        pts[7] = LandmarkPoint(0.42, 0.48)
        pts[6] = LandmarkPoint(0.42, 0.54)
        pts[4] = LandmarkPoint(0.43, 0.45)  # Very close to INDEX_TIP
    elif pinch_middle:
        pts[12] = LandmarkPoint(0.48, 0.44)
        pts[11] = LandmarkPoint(0.49, 0.48)
        pts[10] = LandmarkPoint(0.50, 0.53)
        pts[4] = LandmarkPoint(0.47, 0.45)  # Very close to MIDDLE_TIP
    elif thumb_out:
        pts[4] = LandmarkPoint(0.24, 0.58)
    else:
        pts[4] = LandmarkPoint(0.44, 0.63)

    return pts


def test_analyze_fingers_poses() -> None:
    open_palm = make_hand(index_up=True, middle_up=True, ring_up=True, pinky_up=True, thumb_out=True)
    fs = analyze_fingers(open_palm)
    assert fs.index and fs.middle and fs.ring and fs.pinky and fs.thumb

    pointer = make_hand(index_up=True)
    fs_ptr = analyze_fingers(pointer)
    assert fs_ptr.index and not fs_ptr.middle and not fs_ptr.ring and not fs_ptr.pinky


def test_gesture_recognizer_aim_and_open_palm_pause() -> None:
    rec = GestureRecognizer(initial_mode=TrackingMode.WINDOW_MOVE)
    aim_frame = rec.update(make_hand(index_up=True), now=1.0)
    assert aim_frame.gesture == GestureKind.AIM

    fist_frame = rec.update(make_hand(), now=1.05)
    assert fist_frame.gesture == GestureKind.IDLE_PAUSE

    palm_frame = rec.update(make_hand(index_up=True, middle_up=True, ring_up=True, pinky_up=True), now=1.1)
    assert palm_frame.gesture == GestureKind.IDLE_PAUSE


def test_pinch_primary_hysteresis() -> None:
    rec = GestureRecognizer(pinch_ratio_threshold=0.38, pinch_release_ratio=0.48)
    pinch_pose = make_hand(pinch_index=True)
    frame1 = rec.update(pinch_pose, now=1.0)
    assert frame1.gesture == GestureKind.PINCH_PRIMARY

    # Mid-hysteresis (ratio ~ 0.42): stays pinched!
    mid_pose = list(pinch_pose)
    palm = analyze_fingers(pinch_pose).palm_size
    mid_pose[4] = LandmarkPoint(mid_pose[8].x + palm * 0.42, mid_pose[8].y)
    frame2 = rec.update(mid_pose, now=1.05)
    assert frame2.gesture == GestureKind.PINCH_PRIMARY

    # Past release ratio (0.60): drops pinch cleanly
    rel_pose = list(pinch_pose)
    rel_pose[4] = LandmarkPoint(rel_pose[8].x + palm * 0.60, rel_pose[8].y)
    frame3 = rec.update(rel_pose, now=1.10)
    assert frame3.gesture != GestureKind.PINCH_PRIMARY


def test_secondary_pinch_and_scroll() -> None:
    rec = GestureRecognizer()
    sec = rec.update(make_hand(pinch_middle=True), now=1.0)
    assert sec.gesture == GestureKind.PINCH_SECONDARY

    # 2 fingers moving upward generates positive scroll delta
    pose1 = make_hand(index_up=True, middle_up=True)
    s1 = rec.update(pose1, now=2.0)
    assert s1.gesture == GestureKind.SCROLL
    assert s1.scroll_delta == 0

    pose2 = list(pose1)
    pose2[8] = LandmarkPoint(pose1[8].x, pose1[8].y - 0.06)
    pose2[12] = LandmarkPoint(pose1[12].x, pose1[12].y - 0.06)
    s2 = rec.update(pose2, now=2.1)
    assert s2.gesture == GestureKind.SCROLL
    assert s2.scroll_delta > 0


def test_mode_switch_hold_and_cooldown() -> None:
    rec = GestureRecognizer(
        initial_mode=TrackingMode.WINDOW_MOVE,
        mode_switch_hold_sec=0.5,
        mode_switch_cooldown_sec=1.5,
    )
    three_up = make_hand(index_up=True, middle_up=True, ring_up=True)
    f1 = rec.update(three_up, now=10.0)
    assert f1.gesture == GestureKind.MODE_SWITCH_HOLD
    assert f1.mode_switched_to is None

    f2 = rec.update(three_up, now=10.55)
    assert f2.mode_switched_to == TrackingMode.AIR_MOUSE
    assert rec.mode == TrackingMode.AIR_MOUSE

    # Immediately holding within cooldown must not flip back
    f3 = rec.update(three_up, now=11.0)
    assert f3.mode_switched_to is None
    assert rec.mode == TrackingMode.AIR_MOUSE


def test_smooth_cursor_mapper_bounds_and_smoothing() -> None:
    mapper = SmoothCursorMapper(margin_x=0.1, margin_top=0.1, margin_bottom=0.1, smoothing=0.5, deadzone_px=2.0)
    bounds = (0, 0, 1920, 1080)
    x0, y0 = mapper.map_to_screen(0.0, 0.0, bounds)
    assert (x0, y0) == (0, 0)

    mapper.reset()
    x1, y1 = mapper.map_to_screen(1.0, 1.0, bounds)
    assert (x1, y1) == (1919, 1079)

    # Deadzone holds steady on tiny sub-pixel tremor
    x2, y2 = mapper.map_to_screen(0.9999, 0.9999, bounds)
    assert (x2, y2) == (x1, y1)


def test_landmark_smoother_dampens_jitter() -> None:
    smoother = LandmarkSmoother(alpha=0.5)
    p1 = make_hand(index_up=True)
    out1 = smoother.smooth(p1)
    assert out1[8].x == p1[8].x

    p2 = list(p1)
    p2[8] = LandmarkPoint(p1[8].x + 0.10, p1[8].y)
    out2 = smoother.smooth(p2)
    assert abs(out2[8].x - (p1[8].x + 0.05)) < 1e-6


def test_ok_pinch_works_with_extended_fingers() -> None:
    rec = GestureRecognizer(initial_mode=TrackingMode.WINDOW_MOVE)
    ok_pinch = make_hand(middle_up=True, ring_up=True, pinky_up=True, pinch_index=True)
    frame = rec.update(ok_pinch, now=1.0)
    assert frame.gesture == GestureKind.PINCH_PRIMARY


def test_finger_click_tap_vs_window_drag(monkeypatch) -> None:
    from unittest.mock import MagicMock
    from jarvis.camera_vision import (
        CameraVisionEngine,
        MOUSEEVENTF_LEFTDOWN,
        MOUSEEVENTF_LEFTUP,
        MOUSEEVENTF_RIGHTDOWN,
        MOUSEEVENTF_RIGHTUP,
    )
    from jarvis.config import JarvisConfig
    from jarvis.hand_gestures import GestureFrame

    cfg = JarvisConfig()
    eng = CameraVisionEngine(cfg)
    mouse_events: list[int] = []

    monkeypatch.setattr("jarvis.camera_vision.window_manager.get_virtual_screen_bounds", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr("jarvis.camera_vision.window_manager.set_cursor_pos", lambda x, y: None)
    monkeypatch.setattr("jarvis.camera_vision.window_manager.send_mouse_event", lambda flags, data=0: mouse_events.append(flags))
    monkeypatch.setattr("jarvis.camera_vision.window_manager.get_window_at_point", lambda x, y: None)

    eng.drag_session = MagicMock()
    eng.drag_session.is_dragging = False

    fake_clock = [10.0]
    monkeypatch.setattr("jarvis.camera_vision.time.monotonic", lambda: fake_clock[0])

    fs = analyze_fingers(make_hand(pinch_index=True))

    # 1. Quick pinch tap (< 0.24s, < 14px) -> Left Click (NO drag!)
    eng._apply_gesture_actions(GestureFrame(GestureKind.PINCH_PRIMARY, TrackingMode.WINDOW_MOVE, fs, (0.5, 0.5)))
    fake_clock[0] = 10.10
    eng._apply_gesture_actions(GestureFrame(GestureKind.AIM, TrackingMode.WINDOW_MOVE, fs, (0.5, 0.5)))
    assert mouse_events == [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP]
    eng.drag_session.begin_drag.assert_not_called()

    # 2. Secondary pinch -> Right Click
    mouse_events.clear()
    eng._apply_gesture_actions(GestureFrame(GestureKind.PINCH_SECONDARY, TrackingMode.WINDOW_MOVE, fs, (0.5, 0.5)))
    assert mouse_events == [MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP]

    # 3. Pinch & move (>= 14px) -> Engages Window Drag
    mouse_events.clear()
    eng.drag_session.is_dragging = False
    fake_clock[0] = 20.0
    eng._apply_gesture_actions(GestureFrame(GestureKind.PINCH_PRIMARY, TrackingMode.WINDOW_MOVE, fs, (0.4, 0.4)))
    fake_clock[0] = 20.08
    eng.drag_session.is_dragging = True
    eng._apply_gesture_actions(GestureFrame(GestureKind.PINCH_PRIMARY, TrackingMode.WINDOW_MOVE, fs, (0.5, 0.5)))
    eng.drag_session.begin_drag.assert_called_once()
    eng.drag_session.update_drag.assert_called()
    assert mouse_events == []


def test_two_hand_resize_tracker() -> None:
    def shift_hand(pts: list[LandmarkPoint], dx: float) -> list[LandmarkPoint]:
        return [LandmarkPoint(p.x + dx, p.y, p.z) for p in pts]

    tracker = TwoHandResizeTracker()
    pinch = make_hand(pinch_index=True)
    open_hand = make_hand(index_up=True)

    # Single pinched hand -> must not trigger two-hand resize
    assert tracker.update(shift_hand(pinch, -0.15), shift_hand(open_hand, 0.15)) is None
    assert tracker.is_active is False

    # Both hands pinch -> anchors at scale 1.0
    scale0 = tracker.update(shift_hand(pinch, -0.15), shift_hand(pinch, 0.15))
    assert scale0 == 1.0
    assert tracker.is_active is True

    # Spread hands apart (2x distance) -> scale moves noticeably > 1.0
    scale1 = tracker.update(shift_hand(pinch, -0.30), shift_hand(pinch, 0.30))
    assert scale1 is not None and scale1 > 1.2

    # Release one hand -> cleanly resets
    assert tracker.update(shift_hand(open_hand, -0.30), shift_hand(pinch, 0.30)) is None
    assert tracker.is_active is False
