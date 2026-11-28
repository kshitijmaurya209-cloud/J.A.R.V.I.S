"""Permission-gated command router for CodeWithHarry Jarvis, AI, camera, full system control, and finger tracking."""

from __future__ import annotations

import datetime
import os
import random
import re
import smtplib
import webbrowser
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote_plus

import wikipedia

from jarvis.ai_brain import (
    PROVIDER_ALIASES,
    PROVIDER_REGISTRY,
    AIBrain,
    canonicalize_provider,
    run_interactive_ai_setup,
)
from jarvis.assistant_features import (
    AssistantMemory,
    TimerScheduler,
    build_daily_briefing,
    generate_password,
    get_live_weather,
    parse_duration_seconds,
    safe_calculate,
)
from jarvis.camera_vision import CameraVisionEngine
from jarvis.config import JarvisConfig
from jarvis.hand_gestures import TrackingMode
from jarvis.permissions import PermissionManager
from jarvis.speech import VOICE_PROFILES
from jarvis import system_control, window_manager


MUSIC_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"}

JOKES = [
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "I told my computer I needed a break, and now it won't stop sending me Kit-Kat ads.",
    "There are 10 types of people in the world: those who understand binary and those who don't.",
]


class CommandRouter:
    """Dispatches voice/text commands with explicit user permission gating before system actions."""

    def __init__(
        self,
        config: JarvisConfig,
        vision: CameraVisionEngine,
        speak_fn: Callable[[str], None],
        listen_fn: Callable[[], str],
        toggle_voice_fn=None,
        set_voice_fn=None,
        ai_brain: Optional[AIBrain] = None,
        permissions: Optional[PermissionManager] = None,
        speech_engine: Any = None,
        memory: Optional[AssistantMemory] = None,
        timers: Optional[TimerScheduler] = None,
    ) -> None:
        self.config = config
        self.vision = vision
        self.speak = speak_fn
        self.listen = listen_fn
        self.toggle_voice = toggle_voice_fn
        self.set_voice = set_voice_fn
        self.speech_engine = speech_engine
        self.ai = ai_brain or AIBrain(config)
        self.memory = memory or AssistantMemory()
        self.timers = timers or TimerScheduler(on_trigger=lambda msg: speak_fn(msg))
        self.permissions = permissions or PermissionManager(
            speak_fn=speak_fn,
            listen_fn=listen_fn,
            mode=config.permission_mode,
        )
        self.should_exit: bool = False

    def _run_with_permission(
        self,
        action_key: str,
        description: str,
        risk: str,
        fn: Callable[[], str],
    ) -> str:
        """Gate any PC/external action behind explicit user permission."""
        if not self.permissions.request_permission(action_key, description, risk=risk):
            return "Action cancelled."
        msg = fn()
        if msg:
            self.speak(msg)
        return msg

    def handle(self, raw_query: str) -> str:
        """Process a single recognized query and return the spoken response text."""
        query = (raw_query or "").strip().lower()
        if not query or query == "none":
            return ""

        # 1. Exit / Quit
        if any(phrase in query for phrase in ("quit", "exit", "goodbye", "bye jarvis", "go to sleep jarvis")):
            self.vision.close_camera()
            msg = f"Goodbye {self.config.user_title}, have a great day!"
            self.speak(msg)
            self.should_exit = True
            return msg

        # 2. Permission settings & audit log
        if any(phrase in query for phrase in ("permission status", "permission log", "permissions status")):
            msg = self.permissions.get_summary()
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("always ask permission", "ask permission for everything", "strict permissions")):
            msg = self.permissions.set_mode("always_ask")
            self.speak(msg)
            return msg

        if "permission mode high risk" in query or "normal permissions" in query:
            msg = self.permissions.set_mode("high_risk_only")
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("stop asking permission", "no permissions", "disable permissions", "trust everything")):
            msg = self.permissions.set_mode("trusted")
            self.speak(msg)
            return msg

        if "reset permissions" in query:
            self.permissions.reset_session_grants()
            msg = "Cleared all session permission allowances."
            self.speak(msg)
            return msg

        # 3. Text-to-Speech (TTS) & Voice Settings
        if query in ("test voice", "test tts"):
            msg = f"Text to speech is active and working clearly, {self.config.user_title}."
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("tts on", "enable tts", "enable speech", "voice output on")):
            if self.speech_engine is not None:
                self.speech_engine.enabled = True
            msg = "Text to speech enabled."
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("tts off", "disable tts", "disable speech", "voice output off")):
            msg = "Text to speech disabled."
            self.speak(msg)
            if self.speech_engine is not None:
                self.speech_engine.enabled = False
            return msg

        if "speak faster" in query or "talk faster" in query:
            if self.speech_engine is not None:
                new_rate = self.speech_engine.set_rate(self.speech_engine.rate + 25)
                msg = f"Speech rate increased to {new_rate}."
            else:
                msg = "Speech rate updated."
            self.speak(msg)
            return msg

        if "speak slower" in query or "talk slower" in query:
            if self.speech_engine is not None:
                new_rate = self.speech_engine.set_rate(self.speech_engine.rate - 25)
                msg = f"Speech rate decreased to {new_rate}."
            else:
                msg = "Speech rate updated."
            self.speak(msg)
            return msg

        tts_say = re.match(r"^(?:say|speak|read aloud)\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if tts_say:
            phrase = tts_say.group(1).strip()
            self.speak(phrase)
            return phrase

        if "female voice" in query:
            if self.set_voice:
                self.set_voice(1)
            msg = "Switched to female voice."
            self.speak(msg)
            return msg

        if "male voice" in query:
            if self.set_voice:
                self.set_voice(0)
            msg = "Switched to male voice."
            self.speak(msg)
            return msg

        if "change voice" in query or "switch voice" in query:
            if self.toggle_voice:
                self.toggle_voice()
            msg = "Voice switched."
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("list voices", "voice options", "available voices")):
            names = ", ".join(p.display_name for p in VOICE_PROFILES.values())
            msg = f"Available voice options: {names}."
            self.speak(msg)
            return msg

        vp_m = re.match(r"^(?:use|switch|set)\s+voice\s+(?:to\s+)?(.+)$", query)
        if vp_m:
            wanted = vp_m.group(1).strip()
            if self.speech_engine is not None:
                _ok, msg = self.speech_engine.set_voice_profile(wanted)
            else:
                msg = f"Voice profile set to {wanted}."
            self.speak(msg)
            return msg

        pitch_m = re.search(r"(?:set\s+)?pitch\s+(?:to\s+)?([+-]?\d+)", query)
        if pitch_m:
            val = int(pitch_m.group(1))
            if self.speech_engine is not None:
                new_p = self.speech_engine.set_pitch(val)
                msg = f"Voice pitch set to {new_p:+d}."
            else:
                msg = "Pitch updated."
            self.speak(msg)
            return msg

        if "deeper voice" in query or "lower pitch" in query:
            if self.speech_engine is not None:
                new_p = self.speech_engine.set_pitch(self.speech_engine.pitch - 2)
                msg = f"Voice pitch lowered to {new_p:+d}."
            else:
                msg = "Voice pitch lowered."
            self.speak(msg)
            return msg

        if "higher voice" in query or "higher pitch" in query:
            if self.speech_engine is not None:
                new_p = self.speech_engine.set_pitch(self.speech_engine.pitch + 2)
                msg = f"Voice pitch raised to {new_p:+d}."
            else:
                msg = "Voice pitch raised."
            self.speak(msg)
            return msg

        if "wake word on" in query:
            self.config.wake_word_enabled = True
            msg = "Wake word mode enabled. Say Jarvis before your commands."
            self.speak(msg)
            return msg

        if "wake word off" in query:
            self.config.wake_word_enabled = False
            msg = "Wake word mode disabled. Listening directly."
            self.speak(msg)
            return msg

        # 3b. Next-Gen Features: Routines, Recurring Schedules, Web/File Summarizer, Mini-Orb, Agent
        adv_reply = self._handle_advanced_features(raw_query, query)
        if adv_reply is not None:
            self.speak(adv_reply)
            return adv_reply

        # 4. Universal AI Provider Management
        ai_cmd_reply = self._handle_ai_management(raw_query, query)
        if ai_cmd_reply is not None:
            self.speak(ai_cmd_reply)
            return ai_cmd_reply

        # 5. Finger tracking & application window movement commands (permission-gated)
        if any(
            phrase in query
            for phrase in (
                "start hand tracking",
                "enable hand tracking",
                "start finger tracking",
                "enable finger tracking",
                "move apps with finger",
                "move applications with finger",
                "move apps with hand",
                "move applications with hand",
                "gesture mode",
                "finger tracking",
            )
        ) and "stop" not in query and "disable" not in query:
            mode = TrackingMode.AIR_MOUSE if "mouse" in query else TrackingMode.WINDOW_MOVE
            mode_label = "Air Mouse" if mode == TrackingMode.AIR_MOUSE else "Window Move"
            return self._run_with_permission(
                "start_hand_tracking",
                f"Start webcam and finger tracking in {mode_label} mode",
                "medium",
                lambda: self.vision.start_hand_tracking(mode=mode),
            )

        if any(
            phrase in query
            for phrase in ("stop hand tracking", "disable hand tracking", "stop finger tracking", "disable finger tracking")
        ):
            return self._run_with_permission(
                "stop_hand_tracking",
                "Stop finger tracking",
                "low",
                self.vision.stop_hand_tracking,
            )

        if any(phrase in query for phrase in ("window move mode", "app move mode", "application move mode")):
            return self._run_with_permission(
                "set_tracking_mode",
                "Switch finger tracking to Window Move mode",
                "low",
                lambda: self.vision.set_tracking_mode(TrackingMode.WINDOW_MOVE),
            )

        if any(phrase in query for phrase in ("air mouse mode", "mouse mode", "cursor mode")):
            return self._run_with_permission(
                "set_tracking_mode",
                "Switch finger tracking to Air Mouse mode",
                "low",
                lambda: self.vision.set_tracking_mode(TrackingMode.AIR_MOUSE),
            )

        # 6. Camera commands (permission-gated)
        if any(phrase in query for phrase in ("open camera", "start camera", "show camera")):
            face_on = "face" in query
            return self._run_with_permission(
                "open_camera",
                "Open webcam preview",
                "medium",
                lambda: self.vision.open_camera(face_overlay=face_on),
            )

        if any(phrase in query for phrase in ("close camera", "stop camera")):
            return self._run_with_permission(
                "close_camera",
                "Close webcam preview",
                "low",
                self.vision.close_camera,
            )

        if any(phrase in query for phrase in ("take a photo", "take photo", "click a picture", "take selfie", "capture photo")):
            return self._run_with_permission(
                "take_photo",
                "Capture a photo with your webcam",
                "medium",
                lambda: self.vision.capture_photo()[1],
            )

        if any(phrase in query for phrase in ("start recording", "record video")):
            return self._run_with_permission(
                "start_recording",
                "Start recording video from your webcam",
                "medium",
                self.vision.start_recording,
            )

        if "stop recording" in query:
            return self._run_with_permission(
                "stop_recording",
                "Stop webcam video recording",
                "low",
                self.vision.stop_recording,
            )

        if any(phrase in query for phrase in ("how many faces", "who do you see", "count faces")):
            return self._run_with_permission(
                "count_faces",
                "Use webcam to count faces",
                "medium",
                lambda: self.vision.count_faces_now()[1],
            )

        if any(phrase in query for phrase in ("enable face detection", "face detection on")):
            return self._run_with_permission(
                "face_overlay",
                "Enable face detection overlay on camera",
                "low",
                lambda: self.vision.set_face_overlay(True),
            )

        if any(phrase in query for phrase in ("disable face detection", "face detection off")):
            return self._run_with_permission(
                "face_overlay",
                "Disable face detection overlay on camera",
                "low",
                lambda: self.vision.set_face_overlay(False),
            )

        if any(phrase in query for phrase in ("flip camera", "mirror camera")):
            return self._run_with_permission(
                "flip_camera",
                "Mirror the camera feed",
                "low",
                self.vision.toggle_mirror,
            )

        if "switch camera" in query:
            return self._run_with_permission(
                "switch_camera",
                "Switch to another webcam device",
                "low",
                self.vision.switch_camera,
            )

        if any(phrase in query for phrase in ("analyze camera", "what do you see", "describe camera")):
            return self._run_with_permission(
                "analyze_camera",
                "Capture a camera frame and analyze it with AI vision",
                "medium",
                self._analyze_camera,
            )

        # 7. Window management voice commands (permission-gated)
        if any(phrase in query for phrase in ("list open windows", "open windows", "what apps are open")):
            def _list_wins() -> str:
                wins = window_manager.list_open_windows()
                if not wins:
                    return "No visible application windows are currently open."
                return "Open applications include: " + ", ".join(w.short_label for w in wins[:6]) + "."
            return self._run_with_permission("list_windows", "List currently open windows", "low", _list_wins)

        if query.startswith("switch to ") or query.startswith("focus "):
            target = raw_query.strip()[10:].strip() if query.startswith("switch to ") else raw_query.strip()[6:].strip()
            def _focus() -> str:
                win = window_manager.focus_window(target)
                return f"Switched to {win.short_label}." if win else f"Could not find an open window for {target}."
            return self._run_with_permission("focus_window", f"Focus window {target}", "low", _focus)

        move_match = re.match(r"^(?:move|snap)\s+(.+?)\s+(?:to\s+(?:the\s+)?)?(left|right|center|maximize)$", query)
        if move_match:
            app_part, side = move_match.group(1).strip(), move_match.group(2).strip()
            def _move_win() -> str:
                if app_part in ("window", "this window", "active window", "it"):
                    hwnd = window_manager.get_active_window_hwnd()
                    ok = window_manager.snap_window(hwnd, side)
                    return f"Moved active window to {side}." if ok else "No active window found."
                win = window_manager.find_window_by_query(app_part)
                if win and window_manager.snap_window(win.hwnd, side):
                    window_manager.bring_window_to_front(win.hwnd)
                    return f"Moved {win.short_label} to {side}."
                return f"Could not find an open window matching {app_part}."
            return self._run_with_permission("move_window", f"Move {app_part} to {side}", "low", _move_win)

        if "snap left" in query:
            return self._run_with_permission(
                "move_window",
                "Snap active window to the left half",
                "low",
                lambda: "Snapped active window to the left." if window_manager.snap_window(window_manager.get_active_window_hwnd(), "left") else "No active window.",
            )

        if "snap right" in query:
            return self._run_with_permission(
                "move_window",
                "Snap active window to the right half",
                "low",
                lambda: "Snapped active window to the right." if window_manager.snap_window(window_manager.get_active_window_hwnd(), "right") else "No active window.",
            )

        if "minimize all" in query or "show desktop" in query:
            return self._run_with_permission("minimize_all", "Minimize all windows", "low", system_control.minimize_all_windows)

        if "minimize window" in query or query == "minimize":
            return self._run_with_permission(
                "minimize_window",
                "Minimize the active window",
                "low",
                lambda: "Minimized window." if window_manager.minimize_active_window() else "No active window to minimize.",
            )

        if "maximize window" in query or query == "maximize":
            return self._run_with_permission(
                "maximize_window",
                "Maximize the active window",
                "low",
                lambda: "Maximized window." if window_manager.maximize_active_window() else "No active window to maximize.",
            )

        if "restore window" in query:
            return self._run_with_permission(
                "restore_window",
                "Restore the active window",
                "low",
                lambda: "Restored window." if window_manager.restore_active_window() else "No active window to restore.",
            )

        if "switch window" in query:
            return self._run_with_permission("switch_window", "Switch window via Alt+Tab", "low", system_control.switch_window_alt_tab)

        # 8. Full System Controls: Keyboard, Mouse, Clipboard, Files, Processes, Network, Settings, Power (ALL permission-gated)
        type_match = re.match(r"^type\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if type_match:
            text_val = type_match.group(1)
            return self._run_with_permission(
                "type_text",
                f"Type text on keyboard: {text_val[:50]}",
                "medium",
                lambda: system_control.type_text(text_val),
            )

        hotkey_match = re.match(r"^(?:press\s+)?hotkey\s+(.+)$", query)
        if hotkey_match:
            combo = hotkey_match.group(1).strip()
            return self._run_with_permission(
                "press_hotkey",
                f"Press keyboard shortcut {combo}",
                "medium",
                lambda: system_control.press_hotkey(combo),
            )

        key_match = re.match(r"^press\s+(?:the\s+)?(\S+?)(?:\s+key)?$", query)
        if key_match:
            key_name = key_match.group(1).strip()
            return self._run_with_permission(
                "press_key",
                f"Press keyboard key {key_name}",
                "medium",
                lambda: system_control.press_key(key_name),
            )

        shortcut_map = {
            "copy that": ("ctrl+c", "Copy selection (Ctrl+C)"),
            "paste": ("ctrl+v", "Paste clipboard (Ctrl+V)"),
            "paste that": ("ctrl+v", "Paste clipboard (Ctrl+V)"),
            "undo": ("ctrl+z", "Undo (Ctrl+Z)"),
            "save file": ("ctrl+s", "Save file (Ctrl+S)"),
            "select all": ("ctrl+a", "Select all (Ctrl+A)"),
        }
        if query in shortcut_map:
            combo, desc = shortcut_map[query]
            return self._run_with_permission("press_hotkey", desc, "medium", lambda: system_control.press_hotkey(combo))

        if query in ("double click", "right click", "left click", "click"):
            clicks = 2 if query == "double click" else 1
            btn = "right" if query == "right click" else "left"
            return self._run_with_permission(
                "mouse_click",
                f"Perform {query}",
                "low",
                lambda: system_control.mouse_click(button=btn, clicks=clicks),
            )

        if query in ("scroll up", "scroll down"):
            direction = "up" if "up" in query else "down"
            return self._run_with_permission(
                "scroll_screen",
                f"Scroll {direction}",
                "low",
                lambda: system_control.scroll_screen(direction),
            )

        if any(phrase in query for phrase in ("read clipboard", "what is in clipboard", "get clipboard")):
            return self._run_with_permission("get_clipboard", "Read Windows clipboard text", "medium", system_control.get_clipboard_text)

        clip_copy = re.match(r"^copy\s+(.+?)\s+to\s+clipboard$", raw_query.strip(), flags=re.IGNORECASE)
        if clip_copy:
            txt = clip_copy.group(1)
            return self._run_with_permission(
                "set_clipboard",
                f"Copy text to clipboard",
                "medium",
                lambda: system_control.set_clipboard_text(txt),
            )

        open_folder_m = re.match(r"^open\s+folder\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if open_folder_m:
            folder = open_folder_m.group(1).strip()
            return self._run_with_permission(
                "open_folder",
                f"Open folder {folder}",
                "low",
                lambda: system_control.open_folder(folder),
            )

        list_files_m = re.match(r"^list\s+files(?:\s+in)?\s*(.*)$", raw_query.strip(), flags=re.IGNORECASE)
        if list_files_m:
            folder = list_files_m.group(1).strip() or "desktop"
            return self._run_with_permission(
                "list_files",
                f"List files in {folder}",
                "low",
                lambda: system_control.list_files(folder),
            )

        mk_dir_m = re.match(r"^create\s+folder\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if mk_dir_m:
            target = mk_dir_m.group(1).strip()
            return self._run_with_permission(
                "create_folder",
                f"Create folder {target}",
                "medium",
                lambda: system_control.create_folder(target),
            )

        mk_file_m = re.match(r"^create\s+file\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if mk_file_m:
            target = mk_file_m.group(1).strip()
            return self._run_with_permission(
                "create_file",
                f"Create file {target}",
                "medium",
                lambda: system_control.create_file(target),
            )

        del_m = re.match(r"^delete\s+(?:file|folder|path)?\s*(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if del_m:
            target = del_m.group(1).strip()
            return self._run_with_permission(
                "delete_path",
                f"Permanently delete {target}",
                "high",
                lambda: system_control.delete_path(target),
            )

        if any(phrase in query for phrase in ("running processes", "top processes", "list processes")):
            return self._run_with_permission("list_processes", "List top running processes", "low", system_control.list_top_processes)

        kill_m = re.match(r"^kill\s+(?:process\s+)?(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if kill_m:
            target = kill_m.group(1).strip()
            return self._run_with_permission(
                "kill_process",
                f"Terminate running process {target}",
                "high",
                lambda: system_control.kill_process(target),
            )

        if any(phrase in query for phrase in ("network status", "ip address", "wifi status")):
            return self._run_with_permission("network_status", "Inspect network and IP status", "low", system_control.get_network_status)

        if any(phrase in query for phrase in ("turn wifi on", "enable wifi", "wifi on")):
            return self._run_with_permission("toggle_wifi", "Turn Wi-Fi on", "high", lambda: system_control.toggle_wifi(True))

        if any(phrase in query for phrase in ("turn wifi off", "disable wifi", "wifi off")):
            return self._run_with_permission("toggle_wifi", "Turn Wi-Fi off", "high", lambda: system_control.toggle_wifi(False))

        settings_m = re.match(r"^open\s+(.+?)\s+settings$", query)
        if settings_m:
            sec = settings_m.group(1).strip()
            return self._run_with_permission(
                "open_settings",
                f"Open Windows {sec} settings",
                "low",
                lambda: system_control.open_windows_setting(sec),
            )

        if "empty recycle bin" in query:
            return self._run_with_permission("empty_recycle_bin", "Empty the Windows Recycle Bin", "high", system_control.empty_recycle_bin)

        run_cmd_m = re.match(r"^(?:run|execute)\s+(?:shell\s+|powershell\s+)?command\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if run_cmd_m:
            cmd_str = run_cmd_m.group(1).strip()
            return self._run_with_permission(
                "run_command",
                f"Run PowerShell command: {cmd_str}",
                "high",
                lambda: system_control.run_shell_command(cmd_str),
            )

        # 8b. High-Grade Assistant Features (Memory, Notes, Tasks, Timers, Weather, Briefing, Screen Vision, Math, Routines)
        if query.startswith("remember that ") or query.startswith("remember "):
            fact = raw_query.strip()[14:].strip() if query.startswith("remember that ") else raw_query.strip()[9:].strip()
            msg = self.memory.remember(fact)
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("what do you remember", "recall memories", "my memory")):
            msg = self.memory.recall_summary()
            self.speak(msg)
            return msg

        if query.startswith("forget "):
            topic = raw_query.strip()[7:].strip()
            msg = self.memory.forget(topic)
            self.speak(msg)
            return msg

        if query.startswith("add note ") or query.startswith("take a note ") or query.startswith("note down "):
            txt = re.sub(r"^(?:add\s+note|take\s+a\s+note|note\s+down)\s+", "", raw_query.strip(), flags=re.IGNORECASE)
            msg = self.memory.add_note(txt)
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("list notes", "read notes", "my notes")):
            msg = self.memory.list_notes()
            self.speak(msg)
            return msg

        if "clear notes" in query:
            msg = self.memory.clear_notes()
            self.speak(msg)
            return msg

        if query.startswith("add task ") or query.startswith("add to do "):
            txt = re.sub(r"^(?:add\s+task|add\s+to\s+do)\s+", "", raw_query.strip(), flags=re.IGNORECASE)
            msg = self.memory.add_task(txt)
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("list tasks", "my tasks", "to do list", "todo list")):
            msg = self.memory.list_tasks()
            self.speak(msg)
            return msg

        done_m = re.match(r"^(?:complete|finish|done)\s+task\s+(\d+)$", query)
        if done_m:
            msg = self.memory.complete_task(int(done_m.group(1)))
            self.speak(msg)
            return msg

        if "clear tasks" in query:
            msg = self.memory.clear_tasks()
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("set timer", "set a timer", "remind me in")):
            secs = parse_duration_seconds(query)
            if secs is None:
                msg = "Tell me the duration, like set a timer for 5 minutes."
            else:
                label = "Timer"
                if " to " in query:
                    label = raw_query.split(" to ", 1)[1].strip()
                elif " for " in query and "remind" in query:
                    label = "Reminder"
                msg = self.timers.add_timer(secs, label=label)
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("list timers", "active timers", "check timer")):
            msg = self.timers.list_timers()
            self.speak(msg)
            return msg

        if "cancel timer" in query or "stop timer" in query:
            msg = self.timers.cancel_all()
            self.speak(msg)
            return msg

        weather_m = re.match(r"^(?:what is the |check |get )?weather(?:\s+(?:in|for)\s+(.+))?$", query)
        if weather_m:
            city = (weather_m.group(1) or "").strip()
            msg = get_live_weather(city)
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("daily briefing", "morning briefing", "brief me")):
            msg = build_daily_briefing(self.memory, self.timers, system_control.get_system_status_summary)
            self.speak(msg)
            return msg

        if any(phrase in query for phrase in ("look at my screen", "what is on my screen", "explain my screen", "read my screen")):
            return self._run_with_permission(
                "look_at_screen",
                "Capture your screen and analyze it with AI vision",
                "medium",
                self._look_at_screen,
            )

        if query.startswith("calculate ") or query.startswith("compute ") or query.startswith("math "):
            expr = re.sub(r"^(?:calculate|compute|math)\s+", "", raw_query.strip(), flags=re.IGNORECASE)
            msg = safe_calculate(expr)
            self.speak(msg)
            return msg

        if "generate password" in query or "strong password" in query:
            pwd = generate_password()
            system_control.set_clipboard_text(pwd)
            msg = f"Generated a 16-character strong password and copied it to your clipboard."
            self.speak(msg)
            return msg

        if "flip a coin" in query or "toss a coin" in query:
            msg = f"It landed on {random.choice(['Heads', 'Tails'])}."
            self.speak(msg)
            return msg

        if "roll a dice" in query or "roll dice" in query:
            msg = f"You rolled a {random.randint(1, 6)}."
            self.speak(msg)
            return msg

        routine_m = re.match(r"^(?:run\s+routine\s+)?(coding|work|focus|chill|relax)\s*(?:mode|routine)?$", query)
        if routine_m:
            rname = routine_m.group(1).strip()
            return self._run_with_permission(
                "run_routine",
                f"Run {rname} routine",
                "medium",
                lambda: self._run_routine(rname),
            )

        # 8c. Extended Whole-System Controls (App Volume Mixer, Theme, Power Plan, Admin Tools, Virtual Desktops, Files)
        app_vol_m = re.match(r"^set\s+(.+?)\s+volume\s+(?:to\s+)?(\d{1,3})(?:\s*percent)?$", query)
        if app_vol_m:
            app_target, val = app_vol_m.group(1).strip(), int(app_vol_m.group(2))
            return self._run_with_permission("set_app_volume", f"Set {app_target} volume to {val} percent", "low", lambda: system_control.set_app_volume(app_target, val))

        if query.startswith("mute ") and query not in ("mute", "mute audio", "mute volume"):
            app_target = raw_query.strip()[5:].strip()
            return self._run_with_permission("mute_app", f"Mute {app_target}", "low", lambda: system_control.mute_app(app_target, True))

        if query.startswith("unmute ") and query != "unmute":
            app_target = raw_query.strip()[7:].strip()
            return self._run_with_permission("mute_app", f"Unmute {app_target}", "low", lambda: system_control.mute_app(app_target, False))

        if any(phrase in query for phrase in ("dark mode on", "enable dark mode", "dark theme")):
            return self._run_with_permission("set_dark_mode", "Enable Windows Dark Mode", "low", lambda: system_control.set_dark_mode(True))

        if any(phrase in query for phrase in ("dark mode off", "light mode", "disable dark mode")):
            return self._run_with_permission("set_dark_mode", "Enable Windows Light Mode", "low", lambda: system_control.set_dark_mode(False))

        if "high performance" in query:
            return self._run_with_permission("set_power_plan", "Switch to High Performance power plan", "low", lambda: system_control.set_power_plan("high_performance"))

        if "balanced power" in query:
            return self._run_with_permission("set_power_plan", "Switch to Balanced power plan", "low", lambda: system_control.set_power_plan("balanced"))

        if "power saver" in query:
            return self._run_with_permission("set_power_plan", "Switch to Power Saver plan", "low", lambda: system_control.set_power_plan("power_saver"))

        if any(phrase in query for phrase in ("turn off screen", "turn off display", "screen off")):
            return self._run_with_permission("turn_off_display", "Turn off monitor display", "medium", system_control.turn_off_display)

        for tool_key in ("device manager", "services", "registry editor", "registry", "disk management", "event viewer", "system information", "resource monitor", "performance monitor"):
            if f"open {tool_key}" in query:
                return self._run_with_permission("open_admin_tool", f"Open {tool_key}", "medium", lambda tk=tool_key: system_control.open_admin_tool(tk))

        if any(phrase in query for phrase in ("hardware info", "pc specs", "system specs", "computer specs")):
            return self._run_with_permission("hardware_report", "Read detailed hardware diagnostics", "low", system_control.get_hardware_report)

        search_file_m = re.match(r"^(?:search|find)\s+file\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if search_file_m:
            q = search_file_m.group(1).strip()
            return self._run_with_permission("search_files", f"Search user folders for {q}", "low", lambda: system_control.search_files(q))

        read_file_m = re.match(r"^read\s+file\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if read_file_m:
            p = read_file_m.group(1).strip()
            return self._run_with_permission("read_file", f"Read text file {p}", "medium", lambda: system_control.read_text_file(p))

        move_file_m = re.match(r"^(?:move\s+file|rename)\s+(.+?)\s+to\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if move_file_m:
            src, dst = move_file_m.group(1).strip(), move_file_m.group(2).strip()
            return self._run_with_permission("move_path", f"Move or rename {src} to {dst}", "medium", lambda: system_control.move_or_rename_path(src, dst))

        zip_m = re.match(r"^zip\s+folder\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if zip_m:
            p = zip_m.group(1).strip()
            return self._run_with_permission("zip_folder", f"Zip folder {p}", "medium", lambda: system_control.zip_folder(p))

        if "clear temp files" in query or "clean temp files" in query:
            return self._run_with_permission("clear_temp", "Delete unlocked temporary files in Windows TEMP", "high", system_control.clear_temp_files)

        if "new desktop" in query or "create virtual desktop" in query:
            return self._run_with_permission("virtual_desktop", "Create a new virtual desktop", "low", lambda: system_control.virtual_desktop("new"))

        if "next desktop" in query:
            return self._run_with_permission("virtual_desktop", "Switch to next virtual desktop", "low", lambda: system_control.virtual_desktop("next"))

        if "previous desktop" in query:
            return self._run_with_permission("virtual_desktop", "Switch to previous virtual desktop", "low", lambda: system_control.virtual_desktop("previous"))

        if "close desktop" in query:
            return self._run_with_permission("virtual_desktop", "Close current virtual desktop", "low", lambda: system_control.virtual_desktop("close"))

        if "pin window" in query:
            return self._run_with_permission("pin_window", "Pin active window always on top", "low", lambda: system_control.pin_active_window(True))

        if "unpin window" in query:
            return self._run_with_permission("pin_window", "Unpin active window", "low", lambda: system_control.pin_active_window(False))

        ping_m = re.match(r"^ping\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if ping_m:
            h = ping_m.group(1).strip()
            return self._run_with_permission("ping_host", f"Ping host {h}", "low", lambda: system_control.ping_host(h))

        if "flush dns" in query:
            return self._run_with_permission("flush_dns", "Flush Windows DNS cache", "medium", system_control.flush_dns)

        if "public ip" in query:
            return self._run_with_permission("public_ip", "Fetch public IP address", "low", system_control.get_public_ip)

        # Volume, Brightness, Screenshot, Status, Media, Power
        vol_set_match = re.search(r"(?:set\s+)?volume\s+(?:to\s+)?(\d{1,3})", query)
        if vol_set_match:
            val = int(vol_set_match.group(1))
            return self._run_with_permission("set_volume", f"Set master volume to {val} percent", "low", lambda: system_control.set_volume_percent(val))

        if any(phrase in query for phrase in ("volume up", "increase volume", "louder")):
            return self._run_with_permission("change_volume", "Increase volume by 10 percent", "low", lambda: system_control.change_volume(10))

        if any(phrase in query for phrase in ("volume down", "decrease volume", "quieter")):
            return self._run_with_permission("change_volume", "Decrease volume by 10 percent", "low", lambda: system_control.change_volume(-10))

        if "unmute" in query:
            return self._run_with_permission("mute", "Unmute system audio", "low", lambda: system_control.set_mute(False))

        if query == "mute" or "mute audio" in query or "mute volume" in query:
            return self._run_with_permission("mute", "Mute system audio", "low", lambda: system_control.set_mute(True))

        bright_set_match = re.search(r"(?:set\s+)?brightness\s+(?:to\s+)?(\d{1,3})", query)
        if bright_set_match:
            val = int(bright_set_match.group(1))
            return self._run_with_permission("set_brightness", f"Set screen brightness to {val} percent", "low", lambda: system_control.set_brightness(val))

        if any(phrase in query for phrase in ("brightness up", "increase brightness")):
            return self._run_with_permission("change_brightness", "Increase screen brightness", "low", lambda: system_control.change_brightness(15))

        if any(phrase in query for phrase in ("brightness down", "decrease brightness")):
            return self._run_with_permission("change_brightness", "Decrease screen brightness", "low", lambda: system_control.change_brightness(-15))

        if "screenshot" in query:
            return self._run_with_permission(
                "screenshot",
                "Capture a screenshot of your screen",
                "medium",
                lambda: f"Screenshot saved as {system_control.take_screenshot().name}.",
            )

        if any(phrase in query for phrase in ("system status", "battery", "cpu usage", "ram usage", "memory usage")):
            return self._run_with_permission("system_status", "Read CPU, RAM, disk, and battery status", "low", system_control.get_system_status_summary)

        if any(phrase in query for phrase in ("pause music", "resume music", "play pause", "pause song")):
            return self._run_with_permission("media_control", "Toggle media play/pause", "low", system_control.media_play_pause)

        if any(phrase in query for phrase in ("next song", "next track")):
            return self._run_with_permission("media_control", "Skip to next media track", "low", system_control.media_next)

        if any(phrase in query for phrase in ("previous song", "previous track")):
            return self._run_with_permission("media_control", "Switch to previous media track", "low", system_control.media_previous)

        if any(phrase in query for phrase in ("lock screen", "lock computer", "lock pc")):
            return self._run_with_permission("lock_computer", "Lock your computer screen", "medium", system_control.lock_computer)

        if any(phrase in query for phrase in ("shutdown", "shut down")):
            return self._run_with_permission("power_action", "Shut down the computer", "high", lambda: system_control.execute_power_action("shutdown"))

        if "restart computer" in query or "restart pc" in query:
            return self._run_with_permission("power_action", "Restart the computer", "high", lambda: system_control.execute_power_action("restart"))

        if "sleep computer" in query or "sleep pc" in query:
            return self._run_with_permission("power_action", "Put the computer to sleep", "high", lambda: system_control.execute_power_action("sleep"))

        if "hibernate" in query:
            return self._run_with_permission("power_action", "Hibernate the computer", "high", lambda: system_control.execute_power_action("hibernate"))

        if "sign out" in query or "log off" in query:
            return self._run_with_permission("power_action", "Sign out of Windows", "high", lambda: system_control.execute_power_action("signout"))

        # 9. CodeWithHarry Classic Tutorial Commands (permission-gated)
        if "wikipedia" in query:
            return self._run_with_permission(
                "wikipedia",
                "Search Wikipedia",
                "low",
                lambda: self._handle_wikipedia(query),
            )

        yt_play = re.match(r"^play\s+(.+?)\s+on\s+youtube$", query)
        if yt_play:
            term = yt_play.group(1).strip()
            return self._run_with_permission(
                "play_youtube",
                f"Play {term} on YouTube",
                "low",
                lambda: self._play_on_youtube(term),
            )

        web_shortcuts = {
            "open youtube": ("https://www.youtube.com", "Opening YouTube.", "Open YouTube in browser"),
            "open google": ("https://www.google.com", "Opening Google.", "Open Google in browser"),
            "open stackoverflow": ("https://stackoverflow.com", "Opening Stack Overflow.", "Open Stack Overflow in browser"),
            "open stack overflow": ("https://stackoverflow.com", "Opening Stack Overflow.", "Open Stack Overflow in browser"),
            "open github": ("https://github.com", "Opening GitHub.", "Open GitHub in browser"),
            "open chatgpt": ("https://chat.openai.com", "Opening ChatGPT.", "Open ChatGPT in browser"),
            "open gmail": ("https://mail.google.com", "Opening Gmail.", "Open Gmail in browser"),
        }
        for phrase, (url, reply_txt, perm_desc) in web_shortcuts.items():
            if phrase in query:
                def _open_site(u=url, r=reply_txt) -> str:
                    webbrowser.open(u)
                    return r
                return self._run_with_permission("open_website", perm_desc, "low", _open_site)

        google_m = re.match(r"^(?:search\s+google\s+for|search\s+for|google)\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if google_m:
            term = google_m.group(1).strip()
            if term:
                return self._run_with_permission(
                    "search_google",
                    f"Search Google in browser for {term}",
                    "low",
                    lambda: (webbrowser.open(f"https://www.google.com/search?q={quote_plus(term)}"), f"Searching Google for {term}.")[1],
                )

        if any(phrase in query for phrase in ("play music", "play song")):
            return self._run_with_permission("play_music", "Play music from your library", "low", self._play_local_music)

        if "the time" in query or "what time" in query or query == "time":
            msg = f"{self.config.user_title}, the time is {datetime.datetime.now().strftime('%I:%M %p')}."
            self.speak(msg)
            return msg

        if "the date" in query or "today's date" in query or query == "date":
            msg = f"Today is {datetime.datetime.now().strftime('%A, %B %d, %Y')}."
            self.speak(msg)
            return msg

        if "send email" in query:
            return self._run_with_permission("send_email", "Compose and send an email via SMTP", "high", self._handle_send_email)

        if query.startswith("close "):
            target = raw_query.strip()[6:].strip()
            return self._run_with_permission(
                "close_app",
                f"Close application {target}",
                "medium",
                lambda: system_control.close_application(target),
            )

        if query.startswith("open "):
            app_name = raw_query.strip()[5:].strip()
            return self._run_with_permission(
                "open_app",
                f"Open application {app_name}",
                "medium",
                lambda: system_control.open_application(app_name)[1],
            )

        # 10. Help & Small Talk & Smart Multi-AI (Chat vs Permission-Gated Action)
        if any(phrase in query for phrase in ("help", "what can you do", "commands")):
            msg = (
                "I have full system control with your permission before every action. "
                "Ask me to open or close apps, type text, press shortcuts, manage files or processes, "
                "adjust volume or brightness, control your webcam, or start finger tracking to move windows."
            )
            self.speak(msg)
            return msg

        if "how are you" in query:
            msg = f"I am operating at full capacity, {self.config.user_title}. How can I help?"
            self.speak(msg)
            return msg

        if "who are you" in query or "what is your name" in query:
            msg = f"I am {self.config.assistant_name}, your AI desktop assistant with permission-protected system control and finger tracking."
            self.speak(msg)
            return msg

        if "joke" in query:
            msg = random.choice(JOKES)
            self.speak(msg)
            return msg

        ai_reply = self._ask_ai_fallback(raw_query)
        if ai_reply:
            self.speak(ai_reply)
            return ai_reply

        msg = "I did not recognize that command. Say help for a list of commands."
        self.speak(msg)
        return msg

    def _handle_ai_management(self, raw_query: str, query: str) -> Optional[str]:
        """Handle inserting API keys, switching providers/models, status, and AI memory."""
        if any(
            phrase in query
            for phrase in ("configure ai", "setup ai", "set up ai", "add api key", "insert api key", "change api key")
        ):
            return run_interactive_ai_setup(self.ai)

        inline_match = re.match(r"^set\s+api\s+key\s+(\S+)\s+(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if inline_match:
            provider_tok = inline_match.group(1).strip()
            rest_parts = inline_match.group(2).strip().split()
            pid = canonicalize_provider(provider_tok)
            if pid == "custom" and len(rest_parts) >= 2:
                base_url, api_key = rest_parts[0], rest_parts[1]
                model = rest_parts[2] if len(rest_parts) >= 3 else ""
                _ok, msg = self.ai.configure_provider_credentials(
                    "custom", api_key=api_key, model=model, base_url=base_url, activate=True, persist=True
                )
                return msg
            if rest_parts:
                api_key = rest_parts[0]
                model = rest_parts[1] if len(rest_parts) >= 2 else ""
                _ok, msg = self.ai.configure_provider_credentials(
                    pid, api_key=api_key, model=model, activate=True, persist=True
                )
                return msg

        if any(phrase in query for phrase in ("list ai providers", "list providers", "ai providers")):
            rows = self.ai.list_configured_summary()
            print("\nSupported AI Providers:")
            for r in rows:
                mark = "*" if r["active"] == "yes" else " "
                print(f" {mark} {r['id']:<12} | {r['name']:<26} | configured={r['configured']:<3} | model={r['model']} | key={r['key']}")
            print()
            return self.ai.get_status_message()

        if any(phrase in query for phrase in ("ai status", "which ai", "current ai")):
            return self.ai.get_status_message()

        if query in ("test ai", "ping ai", "check ai"):
            _ok, msg = self.ai.test_connection()
            return msg

        if any(phrase in query for phrase in ("clear memory", "clear chat", "new chat", "forget conversation")):
            self.ai.clear_history()
            return "Cleared AI conversation history."

        if "enable ai actions" in query:
            self.config.ai_actions_enabled = True
            return "AI smart action routing enabled."

        if "disable ai actions" in query:
            self.config.ai_actions_enabled = False
            return "AI smart action routing disabled; using chat replies only."

        model_match = re.match(r"^(?:set|change)\s+(?:ai\s+)?model\s+(?:to\s+)?(.+)$", raw_query.strip(), flags=re.IGNORECASE)
        if model_match:
            model_name = model_match.group(1).strip()
            _ok, msg = self.ai.set_provider_model(None, model_name, persist=True)
            return msg

        switch_match = re.match(r"^(?:switch\s+ai\s+to|use)\s+(.+?)(?:\s+ai)?$", query)
        if switch_match:
            candidate = switch_match.group(1).strip()
            pid = canonicalize_provider(candidate)
            if pid == "auto" or pid in PROVIDER_REGISTRY or candidate in PROVIDER_ALIASES:
                _ok, msg = self.ai.set_active_provider(pid, persist=True)
                return msg

        return None

    def _handle_wikipedia(self, query: str) -> str:
        topic = (
            query.replace("according to wikipedia", "")
            .replace("search wikipedia for", "")
            .replace("wikipedia", "")
            .strip()
        )
        if not topic:
            return "Please tell me what topic to search on Wikipedia."
        try:
            results = wikipedia.summary(topic, sentences=2)
            return f"According to Wikipedia: {results}"
        except wikipedia.DisambiguationError as exc:
            first_option = exc.options[0] if exc.options else topic
            try:
                results = wikipedia.summary(first_option, sentences=2)
                return f"According to Wikipedia on {first_option}: {results}"
            except Exception:
                return f"Wikipedia found multiple topics for {topic}. Please be more specific."
        except Exception:
            return f"I could not find a Wikipedia article for {topic}."

    def _play_on_youtube(self, term: str) -> str:
        try:
            import pywhatkit
            pywhatkit.playonyt(term)
            return f"Playing {term} on YouTube."
        except Exception:
            webbrowser.open(f"https://www.youtube.com/results?search_query={quote_plus(term)}")
            return f"Searching YouTube for {term}."

    def _play_local_music(self) -> str:
        music_dir = Path(self.config.music_dir)
        songs: list[Path] = []
        if music_dir.is_dir():
            for path in music_dir.rglob("*"):
                if path.is_file() and path.suffix.lower() in MUSIC_EXTENSIONS:
                    songs.append(path)
        if songs:
            chosen = random.choice(songs)
            os.startfile(str(chosen))  # type: ignore[attr-defined]
            return f"Playing {chosen.stem}."
        webbrowser.open("https://music.youtube.com")
        return f"No local audio files found in {music_dir}. Opening YouTube Music instead."

    def _handle_send_email(self) -> str:
        if not self.config.email_sender or not self.config.email_password:
            return (
                "Email credentials are not configured yet. Set JARVIS_EMAIL_SENDER and "
                "JARVIS_EMAIL_PASSWORD in your .env file."
            )
        self.speak("Whom should I send the email to?")
        recipient = self.listen()
        if not recipient or recipient == "None":
            return "Email cancelled because no recipient was heard."
        to_addr = self.config.email_contacts.get(recipient.lower().strip(), recipient.strip())
        if "@" not in to_addr:
            return f"Invalid recipient address: {to_addr}."

        self.speak("What should I say in the email?")
        body = self.listen()
        if not body or body == "None":
            return "Email cancelled because no message content was heard."

        try:
            msg = EmailMessage()
            msg["Subject"] = "Message from Jarvis"
            msg["From"] = self.config.email_sender
            msg["To"] = to_addr
            msg.set_content(body)

            with smtplib.SMTP(self.config.smtp_server, self.config.smtp_port, timeout=15) as server:
                server.starttls()
                server.login(self.config.email_sender, self.config.email_password)
                server.send_message(msg)
            return f"Email has been sent to {to_addr}."
        except Exception as exc:
            return f"Sorry, I could not send the email: {exc}"

    def _look_at_screen(self) -> str:
        jpeg_bytes = system_control.capture_screen_jpeg_bytes()
        if jpeg_bytes is None:
            return "Could not capture the screen."
        reply = self.ai.describe_image(
            jpeg_bytes,
            prompt="Analyze what is shown on this desktop screen and describe or help with it concisely in 2 to 3 spoken sentences.",
        )
        return reply or "I captured your screen, but no vision-capable AI provider is active right now."

    def _run_routine(self, name: str) -> str:
        key = name.strip().lower()
        if key == "coding":
            system_control.open_application("code")
            system_control.open_application("terminal")
            system_control.set_volume_percent(30)
            return "Activated coding mode: opened VS Code, terminal, and set volume to 30 percent."
        if key == "focus":
            system_control.set_mute(True)
            system_control.minimize_all_windows()
            self.timers.add_timer(1500, label="Focus Pomodoro")
            return "Activated focus mode: muted audio, minimized windows, and started a 25-minute timer."
        if key == "work":
            system_control.open_application("chrome")
            brief = build_daily_briefing(self.memory, self.timers, system_control.get_system_status_summary)
            return f"Activated work mode. {brief}"
        if key in ("chill", "relax"):
            system_control.set_volume_percent(45)
            return f"Activated chill mode. {self._play_local_music()}"
        return f"Unknown routine: {name}."

    def _analyze_camera(self) -> str:
        jpeg_bytes = self.vision.get_current_frame_jpeg()
        if jpeg_bytes is None:
            return "Could not capture an image from the webcam."

        vision_reply = self.ai.describe_image(jpeg_bytes)
        if vision_reply:
            return vision_reply

        _count, face_msg = self.vision.count_faces_now()
        return face_msg

    def _ensure_upgrades(self) -> None:
        if not hasattr(self, "routines") or self.routines is None:
            from jarvis.assistant_features import RoutineStore
            self.routines = RoutineStore()
        if not hasattr(self, "schedules"):
            self.schedules = None
        if not hasattr(self, "proactive"):
            self.proactive = None
        if not hasattr(self, "on_agent_progress"):
            self.on_agent_progress = None
        if not hasattr(self, "on_ui_command"):
            self.on_ui_command = None
        if not hasattr(self, "listener"):
            self.listener = None
        if not hasattr(self, "_agent_planner") or self._agent_planner is None:
            from jarvis.agent_planner import AgentPlanner
            self._agent_planner = AgentPlanner(
                ai_brain=self.ai,
                execute_action_fn=self._dispatch_ai_action,
                on_progress=lambda s: self.on_agent_progress(s) if self.on_agent_progress else None,
            )

    def configure_upgrades(
        self,
        routines=None,
        schedules=None,
        proactive=None,
        on_agent_progress=None,
        on_ui_command=None,
        listener=None,
    ) -> None:
        """Attach optional next-gen subsystems (RoutineStore, ScheduleManager, Proactive, UI, Mic hooks)."""
        if routines is not None:
            self.routines = routines
        if schedules is not None:
            self.schedules = schedules
        if proactive is not None:
            self.proactive = proactive
        if on_agent_progress is not None:
            self.on_agent_progress = on_agent_progress
        if on_ui_command is not None:
            self.on_ui_command = on_ui_command
        if listener is not None:
            self.listener = listener
        self._agent_planner = None
        self._ensure_upgrades()

    def _summarize_url_impl(self, url: str) -> str:
        from jarvis.assistant_features import fetch_webpage_text

        ok, title, text_or_err = fetch_webpage_text(url)
        if not ok:
            return text_or_err
        summary = self.ai.summarize_text(title, text_or_err)
        if summary:
            return f"Summary of {title}: {summary}"
        snippet = text_or_err.replace("\n", " ")[:420]
        return f"Fetched {title}: {snippet}"

    def _summarize_file_impl(self, path: str) -> str:
        content = system_control.read_text_file(path, max_chars=7500)
        if content.startswith(("File not found", "Could not read", "Please provide")):
            return content
        summary = self.ai.summarize_text(path, content)
        return summary or content[:420]

    def _run_custom_or_named_routine(self, name: str) -> Optional[str]:
        self._ensure_upgrades()
        steps = self.routines.get_routine(name)
        if not steps:
            return None
        results: list[str] = []
        for step in steps:
            res = self.handle(step)
            if res and res != "exit":
                results.append(res)
        return f"Completed routine '{name}': " + (" | ".join(results[-3:]) if results else "done.")

    def _handle_advanced_features(self, raw_query: str, query: str) -> Optional[str]:
        self._ensure_upgrades()

        # Microphone device switching & diagnostics
        if self.listener is not None:
            if query in ("list mics", "list microphones", "show microphones", "available mics"):
                devs = self.listener.list_input_devices()
                return "Available microphones: " + ", ".join(lbl for _, lbl in devs) + "."

            use_mic_m = re.match(r"^(?:use|switch|select|set)\s+(?:mic|microphone)\s+(?:to\s+)?(.+)$", raw_query.strip(), flags=re.IGNORECASE)
            if use_mic_m:
                target = use_mic_m.group(1).strip()
                self.listener.abort_capture()
                return self.listener.set_input_device(target)

            if query in ("test mic", "test microphone", "check mic", "check microphone"):
                _ok, _rms, msg = self.listener.probe_mic_level()
                return msg

            sens_m = re.match(r"^(?:set\s+)?mic\s+sensitivity\s+(?:to\s+)?([0-9]+(?:\.[0-9]+)?)$", query)
            if sens_m:
                new_s = self.listener.set_sensitivity(float(sens_m.group(1)))
                return f"Microphone sensitivity set to {new_s:.1f}x."

        # Mini Orb / Expand UI controls
        if any(p in query for p in ("mini mode", "mini orb", "compact mode", "orb mode")):
            if self.on_ui_command:
                self.on_ui_command("mini_mode")
                return "Switched to Mini Orb HUD."
            return "Mini Orb mode toggled."

        if any(p in query for p in ("full mode", "expand mode", "expand jarvis", "expand window")):
            if self.on_ui_command:
                self.on_ui_command("full_mode")
                return "Expanded to Full Holographic Command Center."
            return "Expanded window mode."

        # Proactive monitor controls
        if "proactive alerts on" in query or "proactive monitor on" in query:
            if self.proactive is not None:
                self.proactive.set_enabled(True)
            return "Proactive health alerts enabled."

        if "proactive alerts off" in query or "proactive monitor off" in query:
            if self.proactive is not None:
                self.proactive.set_enabled(False)
            return "Proactive health alerts paused."

        # Webpage & document summarization
        sum_url_m = re.match(
            r"^summarize\s+(?:the\s+)?(?:url|web\s*page|website|page|link|article)?\s*(https?://\S+|[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\S*)$",
            raw_query.strip(),
            flags=re.IGNORECASE,
        )
        if sum_url_m:
            url = sum_url_m.group(1).strip()
            return self._summarize_url_impl(url)

        sum_file_m = re.match(
            r"^summarize\s+(?:the\s+)?(?:file|doc|document)\s+(.+)$",
            raw_query.strip(),
            flags=re.IGNORECASE,
        )
        if sum_file_m:
            target_path = sum_file_m.group(1).strip().strip('"').strip("'")
            return self._run_with_permission(
                "read_file",
                f"Read and summarize file {target_path}",
                "medium",
                lambda: self._summarize_file_impl(target_path),
            )

        # Custom saved routines
        save_rt_m = re.match(
            r"^(?:create|save|add)\s+routine\s+(.+?)\s*[:=]\s*(.+)$",
            raw_query.strip(),
            flags=re.IGNORECASE,
        )
        if save_rt_m:
            rname = save_rt_m.group(1).strip()
            steps = [s.strip() for s in re.split(r"[;|]", save_rt_m.group(2)) if s.strip()]
            return self.routines.save_routine(rname, steps)

        del_rt_m = re.match(r"^(?:delete|remove)\s+routine\s+(.+)$", query)
        if del_rt_m:
            return self.routines.delete_routine(del_rt_m.group(1).strip())

        if query in ("list routines", "show routines", "what routines do i have"):
            return self.routines.describe_routines()

        run_rt_m = re.match(r"^(?:run|start|activate)\s+routine\s+(.+)$", query)
        if run_rt_m:
            rname = run_rt_m.group(1).strip()
            res = self._run_custom_or_named_routine(rname)
            return res or f"Could not find routine named {rname}."

        # Recurring schedules
        if self.schedules is not None:
            if query in ("list schedules", "show schedules", "my schedules", "recurring reminders"):
                return self.schedules.list_schedules()

            rem_sched_m = re.match(r"^(?:remove|delete|cancel)\s+schedule\s+#?(\d+)$", query)
            if rem_sched_m:
                return self.schedules.remove_schedule(int(rem_sched_m.group(1)))

            if query in ("clear schedules", "clear all schedules"):
                return self.schedules.clear_schedules()

            every_m = re.match(
                r"^every\s+(\d+)\s+(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs)\s+"
                r"(?:(remind\s+me\s+to|remind\s+me|run|execute)\s+)?(.+)$",
                raw_query.strip(),
                flags=re.IGNORECASE,
            )
            if every_m:
                qty = int(every_m.group(1))
                unit = every_m.group(2).lower()
                verb = (every_m.group(3) or "").lower()
                payload = every_m.group(4).strip()
                mult = 3600 if unit.startswith(("hour", "hr")) else (60 if unit.startswith("min") else 1)
                is_cmd = verb in ("run", "execute")
                return self.schedules.add_interval(qty * mult, payload, is_command=is_cmd)

            daily_m = re.match(
                r"^(?:daily|every\s+day)\s+at\s+(\d{1,2}:\d{2})\s+(?:(remind\s+me\s+to|remind\s+me|run|execute)\s+)?(.+)$",
                raw_query.strip(),
                flags=re.IGNORECASE,
            )
            if daily_m:
                hhmm = daily_m.group(1)
                verb = (daily_m.group(2) or "").lower()
                payload = daily_m.group(3).strip()
                is_cmd = verb in ("run", "execute")
                return self.schedules.add_daily(hhmm, payload, is_command=is_cmd)

        # Direct Agent mode prefix bypasses simple rules and executes multi-step planner
        from jarvis.agent_planner import should_use_agent_planner

        if query.startswith(("agent:", "agent ", "plan:", "plan and execute ")) and self.ai.has_any_provider():
            facts = self.memory.get_facts()
            res = self._agent_planner.run(raw_query, memory_facts=facts)
            if res:
                return res

        return None

    def _dispatch_ai_action(self, action_payload: dict[str, Any]) -> str:
        """Dispatch newly added actions, delegating all core actions to existing permission gate."""
        self._ensure_upgrades()
        act = str(action_payload.get("action", "")).strip()
        args = action_payload.get("args", {}) or {}
        if act == "summarize_url":
            return self._summarize_url_impl(str(args.get("url", "")))
        if act == "summarize_file":
            path = str(args.get("path", "")).strip()
            return self._run_with_permission(
                "read_file",
                f"Read and summarize file {path}",
                "medium",
                lambda: self._summarize_file_impl(path),
            )
        if act == "schedule_interval" and self.schedules is not None:
            mins = max(1, int(args.get("minutes", 30)))
            msg = str(args.get("message", "")).strip()
            is_cmd = bool(args.get("is_command", False))
            return self.schedules.add_interval(mins * 60, msg, is_command=is_cmd)
        if act == "schedule_daily" and self.schedules is not None:
            hhmm = str(args.get("time", "09:00")).strip()
            msg = str(args.get("message", "")).strip()
            is_cmd = bool(args.get("is_command", False))
            return self.schedules.add_daily(hhmm, msg, is_command=is_cmd)
        if act == "list_schedules" and self.schedules is not None:
            return self.schedules.list_schedules()
        return self._execute_ai_action_permission_gated(action_payload)

    def _ask_ai_fallback(self, prompt: str) -> Optional[str]:
        self._ensure_upgrades()
        facts = self.memory.get_facts()
        from jarvis.agent_planner import should_use_agent_planner

        if should_use_agent_planner(prompt) and self.ai.has_any_provider():
            agent_reply = self._agent_planner.run(prompt, memory_facts=facts)
            if self.on_agent_progress:
                self.on_agent_progress("")
            if agent_reply:
                return agent_reply

        if facts:
            action_payload, spoken = self.ai.respond_or_act(prompt, memory_facts=facts)
        else:
            action_payload, spoken = self.ai.respond_or_act(prompt)
        if action_payload is not None:
            return self._dispatch_ai_action(action_payload)
        return spoken or None

    def _execute_ai_action_permission_gated(self, payload: dict[str, Any]) -> str:
        """Gate every AI-proposed desktop/system action behind PermissionManager before running."""
        action = str(payload.get("action", "")).strip()
        args = payload.get("args") or {}
        reply = str(payload.get("reply", "")).strip()

        def _gate(desc: str, risk: str, fn: Callable[[], str]) -> str:
            if not self.permissions.request_permission(action, desc, risk=risk):
                return "Action cancelled."
            return fn()

        if action == "get_time":
            return f"{self.config.user_title}, the time is {datetime.datetime.now().strftime('%I:%M %p')}."
        if action == "get_date":
            return f"Today is {datetime.datetime.now().strftime('%A, %B %d, %Y')}."
        if action == "open_app":
            app = str(args.get("app", "")).strip()
            return _gate(f"Open application {app}", "medium", lambda: system_control.open_application(app)[1])
        if action == "close_app":
            app = str(args.get("app", "active window")).strip()
            return _gate(f"Close application {app}", "medium", lambda: system_control.close_application(app))
        if action == "open_website":
            url = str(args.get("url", "")).strip()
            if url and not url.startswith(("http://", "https://")):
                url = f"https://{url}"
            if not url.startswith(("http://", "https://")):
                return "Invalid website URL."
            return _gate(f"Open website {url}", "low", lambda: (webbrowser.open(url), reply or f"Opening {url}.")[1])
        if action == "search_google":
            term = str(args.get("query", "")).strip()
            if not term:
                return "Please specify what to search on Google."
            return _gate(f"Search Google for {term}", "low", lambda: (webbrowser.open(f"https://www.google.com/search?q={quote_plus(term)}"), reply or f"Searching Google for {term}.")[1])
        if action == "play_youtube":
            term = str(args.get("query", "")).strip()
            return _gate(f"Play {term or 'YouTube'} on YouTube", "low", lambda: self._play_on_youtube(term) if term else (webbrowser.open("https://www.youtube.com"), "Opening YouTube.")[1])
        if action == "wikipedia":
            topic = str(args.get("topic", "")).strip()
            return _gate(f"Search Wikipedia for {topic}", "low", lambda: self._handle_wikipedia(f"wikipedia {topic}"))
        if action == "set_volume":
            val = int(args.get("percent", 50))
            return _gate(f"Set volume to {val} percent", "low", lambda: system_control.set_volume_percent(val))
        if action == "change_volume":
            delta = int(args.get("delta", 10))
            return _gate(f"Adjust volume by {delta} percent", "low", lambda: system_control.change_volume(delta))
        if action == "mute":
            mute_val = bool(args.get("mute", True))
            return _gate("Mute audio" if mute_val else "Unmute audio", "low", lambda: system_control.set_mute(mute_val))
        if action == "set_brightness":
            val = int(args.get("percent", 50))
            return _gate(f"Set brightness to {val} percent", "low", lambda: system_control.set_brightness(val))
        if action == "change_brightness":
            delta = int(args.get("delta", 15))
            return _gate(f"Adjust brightness by {delta} percent", "low", lambda: system_control.change_brightness(delta))
        if action == "open_camera":
            return _gate("Open webcam preview", "medium", self.vision.open_camera)
        if action == "close_camera":
            return _gate("Close webcam preview", "low", self.vision.close_camera)
        if action == "take_photo":
            return _gate("Take a photo with webcam", "medium", lambda: self.vision.capture_photo()[1])
        if action == "start_recording":
            return _gate("Start recording video", "medium", self.vision.start_recording)
        if action == "stop_recording":
            return _gate("Stop recording video", "low", self.vision.stop_recording)
        if action == "count_faces":
            return _gate("Count faces in webcam", "medium", lambda: self.vision.count_faces_now()[1])
        if action == "start_hand_tracking":
            mode = TrackingMode.AIR_MOUSE if str(args.get("mode", "")).lower() == "mouse" else TrackingMode.WINDOW_MOVE
            return _gate(f"Start finger tracking ({mode.value} mode)", "medium", lambda: self.vision.start_hand_tracking(mode=mode))
        if action == "stop_hand_tracking":
            return _gate("Stop finger tracking", "low", self.vision.stop_hand_tracking)
        if action == "list_windows":
            return _gate("List open windows", "low", lambda: "Open applications include: " + ", ".join(w.short_label for w in window_manager.list_open_windows()[:6]) + "." if window_manager.list_open_windows() else "No visible application windows are currently open.")
        if action == "focus_window":
            target = str(args.get("app", "")).strip()
            return _gate(f"Focus window {target}", "low", lambda: (lambda w: f"Switched to {w.short_label}." if w else f"Could not find an open window for {target}.")(window_manager.focus_window(target)))
        if action == "move_window":
            app_part = str(args.get("app", "active")).strip().lower()
            side = str(args.get("side", "left")).strip().lower()
            if side not in ("left", "right", "center", "maximize"):
                side = "left"
            def _mv() -> str:
                if app_part in ("", "active", "window", "this window", "active window"):
                    ok = window_manager.snap_window(window_manager.get_active_window_hwnd(), side)
                    return f"Moved active window to {side}." if ok else "No active window found."
                win = window_manager.find_window_by_query(app_part)
                if win and window_manager.snap_window(win.hwnd, side):
                    window_manager.bring_window_to_front(win.hwnd)
                    return f"Moved {win.short_label} to {side}."
                return f"Could not find an open window matching {app_part}."
            return _gate(f"Move {app_part} window to {side}", "low", _mv)
        if action == "minimize_window":
            return _gate("Minimize active window", "low", lambda: "Minimized window." if window_manager.minimize_active_window() else "No active window to minimize.")
        if action == "maximize_window":
            return _gate("Maximize active window", "low", lambda: "Maximized window." if window_manager.maximize_active_window() else "No active window to maximize.")
        if action == "restore_window":
            return _gate("Restore active window", "low", lambda: "Restored window." if window_manager.restore_active_window() else "No active window to restore.")
        if action == "minimize_all":
            return _gate("Minimize all windows", "low", system_control.minimize_all_windows)
        if action == "screenshot":
            return _gate("Take a screenshot", "medium", lambda: f"Screenshot saved as {system_control.take_screenshot().name}.")
        if action == "system_status":
            return _gate("Read system CPU, RAM, disk, and battery status", "low", system_control.get_system_status_summary)
        if action == "media_control":
            cmd = str(args.get("command", "play_pause")).strip().lower()
            return _gate(f"Media control: {cmd}", "low", lambda: system_control.media_next() if cmd == "next" else (system_control.media_previous() if cmd == "previous" else system_control.media_play_pause()))
        if action == "type_text":
            txt = str(args.get("text", ""))
            return _gate(f"Type text on keyboard: {txt[:50]}", "medium", lambda: system_control.type_text(txt))
        if action == "press_key":
            k = str(args.get("key", ""))
            return _gate(f"Press key {k}", "medium", lambda: system_control.press_key(k))
        if action == "press_hotkey":
            combo = str(args.get("combo", ""))
            return _gate(f"Press keyboard shortcut {combo}", "medium", lambda: system_control.press_hotkey(combo))
        if action == "mouse_click":
            btn = str(args.get("button", "left"))
            clicks = int(args.get("clicks", 1))
            return _gate(f"Perform {btn} mouse click", "low", lambda: system_control.mouse_click(btn, clicks))
        if action == "scroll_screen":
            d = str(args.get("direction", "down"))
            amt = int(args.get("amount", 400))
            return _gate(f"Scroll {d}", "low", lambda: system_control.scroll_screen(d, amt))
        if action == "get_clipboard":
            return _gate("Read clipboard text", "medium", system_control.get_clipboard_text)
        if action == "set_clipboard":
            txt = str(args.get("text", ""))
            return _gate("Copy text to clipboard", "medium", lambda: system_control.set_clipboard_text(txt))
        if action == "open_folder":
            p = str(args.get("path", "desktop"))
            return _gate(f"Open folder {p}", "low", lambda: system_control.open_folder(p))
        if action == "list_files":
            p = str(args.get("path", "desktop"))
            return _gate(f"List files in {p}", "low", lambda: system_control.list_files(p))
        if action == "create_folder":
            p = str(args.get("path", ""))
            return _gate(f"Create folder {p}", "medium", lambda: system_control.create_folder(p))
        if action == "create_file":
            p = str(args.get("path", ""))
            c = str(args.get("content", ""))
            return _gate(f"Create file {p}", "medium", lambda: system_control.create_file(p, c))
        if action == "delete_path":
            p = str(args.get("path", ""))
            return _gate(f"Permanently delete {p}", "high", lambda: system_control.delete_path(p))
        if action == "list_processes":
            return _gate("List top running processes", "low", system_control.list_top_processes)
        if action == "kill_process":
            t = str(args.get("target", ""))
            return _gate(f"Terminate process {t}", "high", lambda: system_control.kill_process(t))
        if action == "network_status":
            return _gate("Inspect network and IP status", "low", system_control.get_network_status)
        if action == "toggle_wifi":
            en = bool(args.get("enable", True))
            return _gate(f"Turn Wi-Fi {'on' if en else 'off'}", "high", lambda: system_control.toggle_wifi(en))
        if action == "open_settings":
            sec = str(args.get("section", ""))
            return _gate(f"Open Windows {sec} settings", "low", lambda: system_control.open_windows_setting(sec))
        if action == "empty_recycle_bin":
            return _gate("Empty Windows Recycle Bin", "high", system_control.empty_recycle_bin)
        if action == "run_command":
            cmd = str(args.get("command", ""))
            return _gate(f"Run PowerShell command: {cmd}", "high", lambda: system_control.run_shell_command(cmd))
        if action == "lock_computer":
            return _gate("Lock computer screen", "medium", system_control.lock_computer)
        if action == "power_action":
            act = str(args.get("action", ""))
            return _gate(f"Execute power action: {act}", "high", lambda: system_control.execute_power_action(act))
        if action == "set_app_volume":
            app = str(args.get("app", ""))
            pct = int(args.get("percent", 50))
            return _gate(f"Set {app} volume to {pct} percent", "low", lambda: system_control.set_app_volume(app, pct))
        if action == "mute_app":
            app = str(args.get("app", ""))
            m = bool(args.get("mute", True))
            return _gate(f"{'Mute' if m else 'Unmute'} {app}", "low", lambda: system_control.mute_app(app, m))
        if action == "set_dark_mode":
            en = bool(args.get("enabled", True))
            return _gate(f"Set dark mode {'on' if en else 'off'}", "low", lambda: system_control.set_dark_mode(en))
        if action == "set_power_plan":
            pl = str(args.get("plan", "balanced"))
            return _gate(f"Set power plan to {pl}", "low", lambda: system_control.set_power_plan(pl))
        if action == "turn_off_display":
            return _gate("Turn off display", "medium", system_control.turn_off_display)
        if action == "open_admin_tool":
            t = str(args.get("tool", ""))
            return _gate(f"Open {t}", "medium", lambda: system_control.open_admin_tool(t))
        if action == "hardware_report":
            return _gate("Read hardware report", "low", system_control.get_hardware_report)
        if action == "search_files":
            q = str(args.get("query", ""))
            return _gate(f"Search files for {q}", "low", lambda: system_control.search_files(q))
        if action == "read_file":
            p = str(args.get("path", ""))
            return _gate(f"Read file {p}", "medium", lambda: system_control.read_text_file(p))
        if action == "move_path":
            s = str(args.get("src", ""))
            d = str(args.get("dst", ""))
            return _gate(f"Move {s} to {d}", "medium", lambda: system_control.move_or_rename_path(s, d))
        if action == "zip_folder":
            p = str(args.get("path", ""))
            return _gate(f"Zip folder {p}", "medium", lambda: system_control.zip_folder(p))
        if action == "virtual_desktop":
            a = str(args.get("action", "next"))
            return _gate(f"Virtual desktop {a}", "low", lambda: system_control.virtual_desktop(a))
        if action == "pin_window":
            pin_val = bool(args.get("pin", True))
            return _gate(f"{'Pin' if pin_val else 'Unpin'} active window", "low", lambda: system_control.pin_active_window(pin_val))
        if action == "ping_host":
            h = str(args.get("host", "8.8.8.8"))
            return _gate(f"Ping {h}", "low", lambda: system_control.ping_host(h))
        if action == "flush_dns":
            return _gate("Flush DNS cache", "medium", system_control.flush_dns)
        if action == "public_ip":
            return _gate("Get public IP", "low", system_control.get_public_ip)
        if action == "look_at_screen":
            return _gate("Analyze desktop screen with AI vision", "medium", self._look_at_screen)
        if action == "remember_fact":
            return self.memory.remember(str(args.get("fact", "")))
        if action == "recall_facts":
            return self.memory.recall_summary()
        if action == "add_note":
            return self.memory.add_note(str(args.get("text", "")))
        if action == "list_notes":
            return self.memory.list_notes()
        if action == "add_task":
            return self.memory.add_task(str(args.get("text", "")))
        if action == "list_tasks":
            return self.memory.list_tasks()
        if action == "complete_task":
            return self.memory.complete_task(int(args.get("index", 1)))
        if action == "set_timer":
            return self.timers.add_timer(int(args.get("seconds", 60)), label=str(args.get("label", "Timer")))
        if action == "list_timers":
            return self.timers.list_timers()
        if action == "get_weather":
            return get_live_weather(str(args.get("city", "")))
        if action == "daily_briefing":
            return build_daily_briefing(self.memory, self.timers, system_control.get_system_status_summary)
        if action == "calculate":
            return safe_calculate(str(args.get("expr", "")))
        if action == "generate_password":
            pwd = generate_password(int(args.get("length", 16)))
            system_control.set_clipboard_text(pwd)
            return "Generated a strong password and copied it to your clipboard."
        if action == "run_routine":
            rname = str(args.get("name", "coding"))
            return _gate(f"Run {rname} routine", "medium", lambda: self._run_routine(rname))
        return reply or "Done."
