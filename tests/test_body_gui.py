"""Unit tests for Jarvis holographic talking body GUI and Voice Studio controls."""

from __future__ import annotations

import time
import tkinter as tk

import pytest

from jarvis.body_gui import JarvisBodyWindow


def test_jarvis_body_window_renders_and_updates() -> None:
    try:
        probe = tk.Tk()
        probe.destroy()
    except tk.TclError:
        pytest.skip("No GUI display available for Tkinter test")

    submitted: list[str] = []
    win = JarvisBodyWindow(
        on_submit_command=submitted.append,
        on_voice_profile=lambda _p: None,
        on_rate_change=lambda _r: None,
        on_pitch_change=lambda _p: None,
        on_volume_change=lambda _v: None,
        on_tts_toggle=lambda _e: None,
        on_test_voice=lambda: None,
        on_ai_provider_change=lambda _a: None,
        on_permission_mode_change=lambda _m: None,
        on_toggle_mic=lambda _m: None,
        on_close=lambda: None,
        on_dashboard_refresh=lambda: {
            "facts": ["User prefers dark mode"],
            "tasks": [{"text": "Verify build", "done": False}],
            "notes": ["Test note"],
            "routines": {"morning": ["daily briefing"]},
            "timers": [{"id": 1, "label": "Tea", "remaining_sec": 45}],
            "schedules": [{"id": 1, "kind": "interval", "interval_sec": 3600, "message": "Break"}],
            "processes": ["python.exe PID 123 RAM 1.2%"],
            "permission_mode": "high_risk_only",
            "proactive_enabled": True,
        },
    )
    try:
        win.root.update()
        win.set_state("speaking_start", "Testing lip sync animation")
        win.set_audio_level(0.75)
        win.set_agent_progress("Step 1/4: list_tasks")
        win.append_chat("jarvis", "All systems operational.")
        win.set_status_badges("CAM: ON | TRACK: ON", 2)
        win._process_events()
        win._draw_body_frame(time.monotonic())
        assert win._state == "speaking"
        assert win._audio_level == 0.75
        assert "Step 1/4" in win._agent_progress_text

        win._refresh_dashboard_data(force=True)
        assert "Verify build" in win.memory_text.get("1.0", tk.END)
        assert "Break" in win.schedules_text.get("1.0", tk.END)

        assert win.toggle_mini_mode(True) is True
        assert win.is_mini_mode is True
        win._draw_body_frame(time.monotonic())
        assert win.toggle_mini_mode(False) is False

        win.cmd_entry.insert(0, "daily briefing")
        win._send_entry()
        assert submitted == ["daily briefing"]
    finally:
        win._handle_close()


def test_controller_gui_mode_initializes_badges_and_exits_cleanly() -> None:
    try:
        probe = tk.Tk()
        probe.destroy()
    except tk.TclError:
        pytest.skip("No GUI display available for Tkinter test")

    from jarvis.config import JarvisConfig
    from jarvis.controller import JarvisApp

    app = JarvisApp(JarvisConfig(show_body_gui=True))
    app.speech.enabled = False
    app._gui_cmd_queue.put("list mics")
    app._gui_cmd_queue.put("mini mode")
    app._gui_cmd_queue.put("full mode")
    app._gui_cmd_queue.put("quit")
    app.run(text_mode=True, skip_greeting=True, show_gui=True)
