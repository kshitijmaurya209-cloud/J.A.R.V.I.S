"""Unit tests for CommandRouter covering permission gating, TTS, CodeWithHarry, camera, system, and finger tracking."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from jarvis.assistant_features import AssistantMemory
from jarvis.commands import CommandRouter
from jarvis.config import JarvisConfig
from jarvis.hand_gestures import TrackingMode
from jarvis.window_manager import WindowInfo


def make_router(reply_sequence=None, permission_mode="high_risk_only", tmp_path=None):
    config = JarvisConfig(permission_mode=permission_mode)
    vision = MagicMock()
    vision.start_hand_tracking.return_value = "Finger tracking started."
    vision.stop_hand_tracking.return_value = "Finger tracking stopped."
    vision.set_tracking_mode.return_value = "Mode updated."
    vision.open_camera.return_value = "Camera is now open."
    vision.close_camera.return_value = "Camera closed."
    vision.capture_photo.return_value = (Path("photo.png"), "Photo captured.")
    vision.start_recording.return_value = "Started recording."
    vision.stop_recording.return_value = "Stopped recording."
    vision.count_faces_now.return_value = (1, "I see 1 face.")
    vision.toggle_mirror.return_value = "Camera mirror disabled."
    vision.switch_camera.return_value = "Switched camera."

    spoken: list[str] = []
    toggle_voice = MagicMock()
    set_voice = MagicMock()
    speech_engine = MagicMock()
    speech_engine.rate = 185
    speech_engine.pitch = 0
    speech_engine.set_rate.return_value = 210
    speech_engine.set_pitch.return_value = -2
    speech_engine.set_voice_profile.return_value = (True, "Voice changed to Jarvis Deep (Offline Male).")

    if reply_sequence is None:
        listen_fn = lambda: "yes"
    else:
        it = iter(reply_sequence)
        listen_fn = lambda: next(it, "no")

    mem = AssistantMemory(data_dir=tmp_path) if tmp_path is not None else None
    router = CommandRouter(
        config=config,
        vision=vision,
        speak_fn=spoken.append,
        listen_fn=listen_fn,
        toggle_voice_fn=toggle_voice,
        set_voice_fn=set_voice,
        speech_engine=speech_engine,
        memory=mem,
    )
    return router, vision, spoken, toggle_voice, set_voice, speech_engine


def test_normal_commands_run_immediately_and_high_risk_asks(monkeypatch) -> None:
    router, vision, _spoken, _tv, _sv, _se = make_router(reply_sequence=["no"])
    opened_urls: list[str] = []
    monkeypatch.setattr("jarvis.commands.webbrowser.open", opened_urls.append)
    power_mock = MagicMock(return_value="Shutting down.")
    monkeypatch.setattr("jarvis.commands.system_control.execute_power_action", power_mock)

    # Normal everyday commands run immediately with zero permission prompts
    router.handle("open youtube")
    assert opened_urls == ["https://www.youtube.com"]
    router.handle("start finger tracking")
    vision.start_hand_tracking.assert_called_once()

    # Destructive high-risk commands ask and cancel on 'no'
    assert router.handle("shutdown computer") == "Action cancelled."
    power_mock.assert_not_called()

    # Strict always_ask mode blocks everything when denied
    strict_router, strict_vision, _s2, _tv2, _sv2, _se2 = make_router(
        reply_sequence=["no"], permission_mode="always_ask"
    )
    assert strict_router.handle("start finger tracking") == "Action cancelled."
    strict_vision.start_hand_tracking.assert_not_called()


def test_classic_codewithharry_and_tts_commands(monkeypatch) -> None:
    router, _vision, spoken, _tv, _sv, speech_engine = make_router()

    opened_urls: list[str] = []
    monkeypatch.setattr("jarvis.commands.webbrowser.open", opened_urls.append)
    monkeypatch.setattr("jarvis.commands.wikipedia.summary", lambda topic, sentences=2: f"Summary for {topic}.")
    monkeypatch.setattr("jarvis.commands.system_control.open_application", lambda name: (True, f"Opening {name}."))

    res_say = router.handle("say Hello world")
    assert res_say == "Hello world"
    assert "Hello world" in spoken

    assert "Speech rate increased" in router.handle("speak faster")
    speech_engine.set_rate.assert_called_with(210)

    res_wiki = router.handle("wikipedia Python")
    assert "summary for python" in res_wiki.lower()

    router.handle("open youtube")
    router.handle("open google")
    assert "https://www.youtube.com" in opened_urls
    assert "https://www.google.com" in opened_urls

    time_reply = router.handle("what is the time")
    assert "the time is" in time_reply.lower()

    code_reply = router.handle("open vs code")
    assert "opening vs code" in code_reply.lower()

    quit_reply = router.handle("quit")
    assert router.should_exit is True
    assert "goodbye" in quit_reply.lower()


def test_camera_and_finger_tracking_commands(monkeypatch) -> None:
    router, vision, _spoken, _tv, _sv, _se = make_router()

    router.handle("open camera")
    vision.open_camera.assert_called_once()

    router.handle("take a photo")
    vision.capture_photo.assert_called_once()

    router.handle("how many faces")
    vision.count_faces_now.assert_called_once()

    router.handle("start finger tracking")
    vision.start_hand_tracking.assert_called_with(mode=TrackingMode.WINDOW_MOVE)

    router.handle("air mouse mode")
    vision.set_tracking_mode.assert_called_with(TrackingMode.AIR_MOUSE)

    router.handle("window move mode")
    vision.set_tracking_mode.assert_called_with(TrackingMode.WINDOW_MOVE)

    router.handle("stop finger tracking")
    vision.stop_hand_tracking.assert_called_once()

    fake_win = WindowInfo(101, "Google Chrome", "Chrome_WidgetWin_1", "chrome.exe", (0, 0, 800, 600))
    monkeypatch.setattr("jarvis.commands.window_manager.list_open_windows", lambda: [fake_win])
    monkeypatch.setattr("jarvis.commands.window_manager.find_window_by_query", lambda q: fake_win if "chrome" in q else None)
    monkeypatch.setattr("jarvis.commands.window_manager.snap_window", lambda hwnd, side: True)
    monkeypatch.setattr("jarvis.commands.window_manager.bring_window_to_front", lambda hwnd: None)

    assert "Google Chrome" in router.handle("list open windows")
    assert "Moved Google Chrome to left" in router.handle("move chrome to left")


def test_full_system_control_and_power_permission(monkeypatch) -> None:
    router, _vision, _spoken, toggle_voice, set_voice, _se = make_router(
        reply_sequence=["no", "yes"]
    )

    monkeypatch.setattr("jarvis.commands.system_control.set_volume_percent", lambda p: f"Volume set to {p} percent.")
    monkeypatch.setattr("jarvis.commands.system_control.set_brightness", lambda p: f"Brightness set to {p} percent.")
    monkeypatch.setattr("jarvis.commands.system_control.take_screenshot", lambda: Path("shot.png"))
    monkeypatch.setattr("jarvis.commands.system_control.get_system_status_summary", lambda: "CPU usage is 12 percent.")
    monkeypatch.setattr("jarvis.commands.system_control.type_text", lambda t: f"Typed {t}")
    monkeypatch.setattr("jarvis.commands.system_control.press_hotkey", lambda c: f"Pressed {c}")
    power_mock = MagicMock(return_value="Shutting down.")
    monkeypatch.setattr("jarvis.commands.system_control.execute_power_action", power_mock)

    assert router.handle("set volume to 65") == "Volume set to 65 percent."
    assert router.handle("set brightness to 80") == "Brightness set to 80 percent."
    assert "shot.png" in router.handle("take a screenshot")
    assert "CPU usage" in router.handle("system status")
    assert router.handle("type hello") == "Typed hello"
    assert router.handle("press hotkey ctrl+s") == "Pressed ctrl+s"

    # Shutdown gated by permission
    cancel = router.handle("shutdown computer")
    assert cancel == "Action cancelled."
    power_mock.assert_not_called()

    router.handle("shutdown computer")
    power_mock.assert_called_once_with("shutdown")

    router.handle("female voice")
    set_voice.assert_called_with(1)
    router.handle("change voice")
    toggle_voice.assert_called_once()


def test_voice_studio_high_grade_and_deep_system_commands(monkeypatch, tmp_path: Path) -> None:
    router, _vision, _spoken, _tv, _sv, speech_engine = make_router(tmp_path=tmp_path)
    try:
        assert "Available voice options" in router.handle("list voices")
        assert "Jarvis Deep" in router.handle("use voice jarvis_deep")
        speech_engine.set_voice_profile.assert_called_with("jarvis_deep")
        assert "pitch lowered" in router.handle("deeper voice").lower()

        # Memory, notes, tasks, timers, math
        assert "my name is Kshitij" in router.handle("remember that my name is Kshitij")
        assert "Kshitij" in router.handle("what do you remember")
        assert "Saved note" in router.handle("add note check camera")
        assert "Added to-do task" in router.handle("add task build UI")
        assert "5 minutes" in router.handle("set timer for 5 minutes to stretch")
        assert "The answer is 25" in router.handle("calculate 5 * 5")

        # Deep system controls & screen vision
        monkeypatch.setattr("jarvis.commands.system_control.set_app_volume", lambda app, pct: f"Set {app} volume to {pct} percent.")
        monkeypatch.setattr("jarvis.commands.system_control.set_dark_mode", lambda en: "Switched Windows to dark mode.")
        monkeypatch.setattr("jarvis.commands.system_control.capture_screen_jpeg_bytes", lambda: b"jpeg_bytes")
        monkeypatch.setattr(router.ai, "describe_image", lambda img, prompt="": "You have VS Code open.")

        assert router.handle("set chrome volume to 40") == "Set chrome volume to 40 percent."
        assert router.handle("dark mode on") == "Switched Windows to dark mode."
        assert router.handle("look at my screen") == "You have VS Code open."
    finally:
        router.timers.shutdown()
