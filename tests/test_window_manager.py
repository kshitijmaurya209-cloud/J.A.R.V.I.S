"""Unit tests for DPI-aware Windows window manager and WindowDragSession."""

from __future__ import annotations

from unittest.mock import MagicMock

from jarvis import window_manager
from jarvis.window_manager import WindowDragSession, WindowInfo


def test_virtual_screen_bounds_positive() -> None:
    window_manager.enable_dpi_awareness()
    _vx, _vy, vw, vh = window_manager.get_virtual_screen_bounds()
    assert vw > 0
    assert vh > 0


def test_window_drag_session_move_and_edge_snap(monkeypatch) -> None:
    fake_win = WindowInfo(
        hwnd=999,
        title="Notepad",
        class_name="Notepad",
        process_name="notepad.exe",
        rect=(200, 150, 800, 650),
    )

    monkeypatch.setattr(window_manager, "WIN32_AVAILABLE", True)
    monkeypatch.setattr(window_manager, "get_window_at_point", lambda x, y: fake_win)
    monkeypatch.setattr(window_manager, "bring_window_to_front", lambda hwnd: None)
    monkeypatch.setattr(window_manager, "get_virtual_screen_bounds", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(window_manager, "get_monitor_work_area", lambda x, y: (0, 0, 1920, 1040))

    fake_win32gui = MagicMock()
    fake_win32gui.IsZoomed.return_value = False
    fake_win32gui.IsWindow.return_value = True
    fake_win32gui.GetWindowRect.return_value = (200, 150, 800, 650)
    monkeypatch.setattr(window_manager, "win32gui", fake_win32gui)

    snap_mock = MagicMock(return_value=True)
    monkeypatch.setattr(window_manager, "snap_window", snap_mock)

    session = WindowDragSession(edge_snap_px=20)
    grabbed = session.begin_drag(350, 250)
    assert grabbed is not None
    assert session.is_dragging
    assert session.grab_offset_x == 150
    assert session.grab_offset_y == 100

    # Drag to center of screen -> no snap
    hint_mid = session.update_drag(650, 450)
    assert hint_mid is None
    fake_win32gui.SetWindowPos.assert_called()

    # Drag near left edge -> triggers left snap preview and applies on release
    hint_left = session.update_drag(10, 450)
    assert hint_left == "left"
    applied = session.end_drag(10, 450)
    assert applied == "left"
    assert not session.is_dragging
    snap_mock.assert_called_once_with(999, "left", cursor_x=10, cursor_y=450)


def test_maximized_window_restore_and_dedup_move(monkeypatch) -> None:
    fake_win = WindowInfo(
        hwnd=555,
        title="Chrome",
        class_name="Chrome_WidgetWin_1",
        process_name="chrome.exe",
        rect=(0, 0, 1920, 1040),
    )

    monkeypatch.setattr(window_manager, "WIN32_AVAILABLE", True)
    monkeypatch.setattr(window_manager, "get_window_at_point", lambda x, y: fake_win)
    monkeypatch.setattr(window_manager, "bring_window_to_front", lambda hwnd: None)
    monkeypatch.setattr(window_manager, "get_virtual_screen_bounds", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(window_manager, "get_monitor_work_area", lambda x, y: (0, 0, 1920, 1040))

    fake_win32gui = MagicMock()
    fake_win32gui.IsZoomed.return_value = True
    fake_win32gui.IsWindow.return_value = True
    fake_win32gui.GetWindowPlacement.return_value = (0, 3, (0, 0), (0, 0), (100, 100, 900, 700))
    monkeypatch.setattr(window_manager, "win32gui", fake_win32gui)

    session = WindowDragSession(edge_snap_px=20)
    grabbed = session.begin_drag(800, 300)
    assert grabbed is not None
    assert session.window_width == 800
    assert session.window_height == 600
    assert fake_win32gui.SetWindowPos.call_count == 1

    # Duplicate move at exact starting cursor skips redundant SetWindowPos
    session.update_drag(800, 300)
    assert fake_win32gui.SetWindowPos.call_count == 1

    # Moving cursor invokes async SetWindowPos
    session.update_drag(860, 340)
    assert fake_win32gui.SetWindowPos.call_count == 2
