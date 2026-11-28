"""High-level application controller uniting voice, holographic body GUI, AI, proactive monitor, & vision."""

from __future__ import annotations

import queue
import sys
import threading
import time
from typing import Any, Optional

import psutil

from jarvis.ai_brain import AIBrain
from jarvis.assistant_features import AssistantMemory, RoutineStore, ScheduleManager, TimerScheduler
from jarvis.camera_vision import CameraVisionEngine
from jarvis.commands import CommandRouter
from jarvis.config import JarvisConfig
from jarvis.hand_gestures import TrackingMode
from jarvis.permissions import PermissionManager
from jarvis.proactive_monitor import GlobalHotkeyListener, ProactiveAlert, ProactiveMonitor
from jarvis.speech import CommandListener, SpeechEngine, wish_me


class JarvisApp:
    """Orchestrates Jarvis in either Holographic Body GUI mode or headless CLI mode."""

    def __init__(self, config: Optional[JarvisConfig] = None) -> None:
        self.config = config or JarvisConfig()
        self.ai_brain = AIBrain(self.config)
        self.vision = CameraVisionEngine(self.config, on_announce=self._announce_async)
        self.memory = AssistantMemory()
        self.routines = RoutineStore()

        self._gui: Any = None
        self._gui_cmd_queue: queue.Queue[str] = queue.Queue()
        self._stop_event = threading.Event()
        self._mic_paused = False
        self._text_mode = bool(getattr(self.config, "text_mode", False))

        self.speech = SpeechEngine(
            voice_index=self.config.voice_index,
            voice_profile=self.config.voice_profile,
            rate=self.config.speech_rate,
            pitch=self.config.speech_pitch,
            volume=self.config.speech_volume,
            enabled=self.config.tts_enabled,
            on_state_change=self._on_speech_state,
        )
        self.timers = TimerScheduler(on_trigger=self._on_timer_triggered)
        self.schedules = ScheduleManager(on_trigger=self._on_schedule_triggered)
        self.proactive = ProactiveMonitor(on_alert=self._on_proactive_alert)
        self.hotkeys = GlobalHotkeyListener(
            on_summon=self._on_hotkey_summon,
            on_mini_toggle=self._on_hotkey_mini_toggle,
        )
        self.listener = CommandListener(
            self.config,
            on_state_change=self._on_listener_state,
            on_audio_level=self._on_audio_level,
            on_diagnostic=self._on_listener_diag,
        )
        self.permissions = PermissionManager(
            speak_fn=self._speak_and_log,
            listen_fn=self._listen_for_permission,
            mode=self.config.permission_mode,
        )
        self.router = CommandRouter(
            config=self.config,
            vision=self.vision,
            speak_fn=self._speak_and_log,
            listen_fn=lambda: self.listener.take_command(text_mode=self._text_mode),
            toggle_voice_fn=self.speech.toggle_voice,
            set_voice_fn=self.speech.set_voice,
            ai_brain=self.ai_brain,
            permissions=self.permissions,
            speech_engine=self.speech,
            memory=self.memory,
            timers=self.timers,
        )
        self.router.configure_upgrades(
            routines=self.routines,
            schedules=self.schedules,
            proactive=self.proactive,
            on_agent_progress=self._on_agent_progress,
            on_ui_command=self._on_ui_command,
            listener=self.listener,
        )

    # --- Internal State & Background Hooks ---
    def _speak_and_log(self, text: str) -> None:
        if not text:
            return
        if self._gui is not None:
            self._gui.append_chat("jarvis", text)
        self.speech.speak(text)

    def _announce_async(self, message: str) -> None:
        self._speak_and_log(message)

    def _on_speech_state(self, state: str, text: str) -> None:
        if self._gui is not None:
            self._gui.set_state(state, text)

    def _on_listener_state(self, state: str, text: str) -> None:
        if self._gui is not None:
            self._gui.set_state(state, text)

    def _on_audio_level(self, level: float) -> None:
        if self._gui is not None:
            self._gui.set_audio_level(level)

    def _on_listener_diag(self, message: str) -> None:
        if self._gui is not None:
            self._gui.append_chat("system", message)

    def _on_agent_progress(self, status_text: str) -> None:
        if self._gui is not None:
            self._gui.set_agent_progress(status_text)

    def _on_ui_command(self, action: str) -> None:
        if self._gui is None:
            return
        if action == "mini_mode":
            self._gui.enqueue(lambda: self._gui.toggle_mini_mode(True))
        elif action == "full_mode":
            self._gui.enqueue(lambda: self._gui.toggle_mini_mode(False))
        elif action == "summon":
            self._gui.summon_window()

    def _on_timer_triggered(self, message: str) -> None:
        print(f"\n[Timer] {message}")
        self._speak_and_log(message)

    def _on_schedule_triggered(self, payload: str, is_command: bool) -> None:
        if is_command:
            print(f"\n[Schedule CMD] {payload}")
            if self._gui is not None:
                self._gui.append_chat("system", f"Scheduled command: {payload}")
            self._gui_cmd_queue.put(payload)
            self.listener.abort_capture()
        else:
            msg = f"Scheduled reminder: {payload}"
            print(f"\n[Schedule] {msg}")
            self._speak_and_log(msg)

    def _on_proactive_alert(self, alert: ProactiveAlert) -> None:
        print(f"\n[Proactive Alert] {alert.message}")
        if self._gui is not None:
            self._gui.set_state("alert", alert.message)
            self._gui.append_chat("system", alert.message)
        self.speech.speak(alert.message)

    def _on_hotkey_summon(self) -> None:
        if self._gui is not None:
            self._gui.summon_window()
        if self._mic_paused:
            self._mic_paused = False

    def _on_hotkey_mini_toggle(self) -> None:
        if self._gui is not None:
            self._gui.enqueue(lambda: self._gui.toggle_mini_mode())

    def _listen_for_permission(self) -> str:
        if self._text_mode or not self.listener.has_microphone():
            if not sys.stdin or not sys.stdin.isatty():
                return "no"
            try:
                return input("Permission reply [yes/no]: ").strip()
            except (EOFError, KeyboardInterrupt):
                return "no"
        return self.listener.take_command(text_mode=False)

    # --- Dashboard & GUI Callbacks ---
    def _get_dashboard_snapshot(self) -> dict[str, Any]:
        notes_tasks = self.memory._load_nt() if hasattr(self.memory, "_load_nt") else {}
        procs: list[str] = []
        try:
            items = []
            for p in psutil.process_iter(["pid", "name", "memory_percent"]):
                info = p.info
                if info.get("name"):
                    items.append(info)
            items.sort(key=lambda x: float(x.get("memory_percent") or 0.0), reverse=True)
            for it in items[:12]:
                mem = float(it.get("memory_percent") or 0.0)
                procs.append(f"{it['name']:<26} PID {it['pid']:<6} RAM {mem:4.1f}%")
        except Exception:
            pass

        return {
            "facts": self.memory.get_facts(),
            "tasks": notes_tasks.get("tasks", []),
            "notes": notes_tasks.get("notes", []),
            "routines": self.routines.list_routines(),
            "timers": self.timers.get_timers_snapshot(),
            "schedules": self.schedules.get_schedules(),
            "processes": procs,
            "permission_mode": self.permissions.mode,
            "proactive_enabled": self.proactive.is_enabled(),
        }

    def _on_gui_submit(self, text: str) -> None:
        if self._gui is not None:
            self._gui.append_chat("you", text)
        self._gui_cmd_queue.put(text)
        self.listener.abort_capture()

    def _on_gui_voice_profile(self, profile_id: str) -> None:
        _ok, msg = self.speech.set_voice_profile(profile_id)
        if self._gui is not None:
            self._gui.append_chat("system", msg)

    def _on_gui_ai_provider(self, provider_id: str) -> None:
        ok, msg = self.ai_brain.set_active_provider(provider_id)
        if self._gui is not None:
            self._gui.append_chat("system", msg if ok else f"AI notice: {msg}")

    def _on_gui_perm_mode(self, mode: str) -> None:
        msg = self.permissions.set_mode(mode)
        if self._gui is not None:
            self._gui.append_chat("system", msg)

    def _on_gui_volume_change(self, val: int) -> None:
        norm = float(val) / 100.0 if val > 1 else float(val)
        self.speech.set_volume(norm)

    def _on_gui_test_voice(self) -> None:
        self.speech.speak(
            f"Voice calibration complete. Hello {self.config.user_title}, Jarvis core is ready."
        )

    def _on_gui_toggle_mic(self, paused: bool) -> None:
        self._mic_paused = paused
        if not paused:
            self._text_mode = False
        self.listener.abort_capture()
        if self._gui is not None:
            self._gui.append_chat(
                "system",
                "Voice microphone paused (type commands anytime)." if paused else "Voice microphone live — listening enabled.",
            )

    def _on_gui_mic_device(self, dev_id: Optional[int]) -> None:
        self.listener.abort_capture()
        msg = self.listener.set_input_device(dev_id)
        if self._gui is not None:
            self._gui.append_chat("system", msg)

    def _on_gui_mic_sensitivity(self, sens: float) -> None:
        self.listener.set_sensitivity(sens)

    def _on_gui_test_mic(self) -> None:
        def _probe() -> None:
            self.listener.abort_capture()
            time.sleep(0.12)
            _ok, rms, msg = self.listener.probe_mic_level(duration_sec=0.8)
            hint = ""
            if rms < 3.0:
                hint = " Tip: Signal is near zero — check if headset mic is muted or select another mic above."
            if self._gui is not None:
                self._gui.append_chat("system", msg + hint)

        threading.Thread(target=_probe, daemon=True, name="JarvisMicProbe").start()

    def _ui_complete_task(self, idx: int) -> None:
        msg = self.memory.complete_task(idx)
        if self._gui is not None:
            self._gui.append_chat("system", msg)

    def _ui_remove_schedule(self, sched_id: int) -> None:
        msg = self.schedules.remove_schedule(sched_id)
        if self._gui is not None:
            self._gui.append_chat("system", msg)

    def _ui_run_routine(self, name: str) -> None:
        self._gui_cmd_queue.put(f"run routine {name}")
        self.listener.abort_capture()

    def _on_gui_close(self) -> None:
        self._stop_event.set()
        self.listener.abort_capture()

    def _update_gui_badges(self) -> None:
        if self._gui is None:
            return
        st = self.vision.get_status()
        cam_str = "ON" if st.camera_running else "OFF"
        trk_str = st.mode.value.upper() if st.hand_tracking_enabled else "OFF"
        ai_str = self.ai_brain.active_provider_label()
        self._gui.set_status_badges(
            f"CAM: {cam_str}  |  TRACK: {trk_str}  |  AI: {ai_str}",
            active_timers=self.timers.active_count(),
        )

    # --- Execution Loops ---
    def _assistant_loop(self, skip_greeting: bool = False) -> None:
        if not skip_greeting:
            wish_me(self.speech, self.config)
        self._update_gui_badges()
        has_mic = self.listener.has_microphone()
        if self._text_mode and self._gui is not None:
            self._mic_paused = True

        if self._gui is not None:
            mic_devs = self.listener.list_input_devices()
            active_mic_name = dict(mic_devs).get(self.listener.device_index, "System Default Mic")
            self._gui.append_chat(
                "system",
                (
                    f"Ready ({'Voice + Text' if (not self._text_mode and has_mic) else 'Text'} mode). "
                    f"Active Mic: {active_mic_name}. "
                    f"Permissions: {self.permissions.mode}. Hotkeys: Ctrl+Alt+J / Ctrl+Alt+M."
                ),
            )
        else:
            if not has_mic and not self._text_mode:
                print("[Info] No active microphone detected -> text command mode enabled.")

        while not self._stop_event.is_set():
            try:
                query = ""
                # Prioritize GUI/Scheduled commands cleanly
                try:
                    query = self._gui_cmd_queue.get(timeout=0.12)
                except queue.Empty:
                    if self._gui is None:
                        use_voice = (not self._text_mode) and has_mic
                        if use_voice:
                            self.speech.wait_until_idle(timeout=20.0)
                        query = self.listener.take_command(text_mode=not use_voice)
                    elif (not self._text_mode) and (not self._mic_paused):
                        if has_mic or self.listener.has_microphone():
                            has_mic = True
                            self.speech.wait_until_idle(timeout=20.0)
                            if self._stop_event.is_set() or self._mic_paused or not self._gui_cmd_queue.empty():
                                continue
                            query = self.listener.take_command(text_mode=False)

                if not query or query == "None":
                    self._update_gui_badges()
                    continue

                if self._gui is None:
                    print(f"Command -> {query}")

                if self._gui is not None:
                    self._gui.set_state("thinking", query)

                result = self.router.handle(query)
                self._update_gui_badges()
                if self._gui is not None:
                    self._gui.set_state("listening_end", "")

                low_q = query.strip().lower()
                if (
                    result == "exit"
                    or low_q in ("quit", "exit", "bye", "goodbye", "shut down jarvis", "shutdown jarvis")
                    or (isinstance(result, str) and result.startswith("Goodbye "))
                ):
                    self._stop_event.set()
                    if self._gui is not None:
                        self._gui.enqueue(self._gui._handle_close)
                    break
            except Exception as exc:
                print(f"[Loop Error] {exc}")
                if self._gui is not None:
                    self._gui.append_chat("system", f"Loop warning: {exc}")
                time.sleep(0.25)

    def run(
        self,
        text_mode: Optional[bool] = None,
        start_camera: bool = False,
        start_gestures: bool = False,
        gesture_mode: TrackingMode = TrackingMode.WINDOW_MOVE,
        skip_greeting: bool = False,
        show_gui: Optional[bool] = None,
    ) -> None:
        if text_mode is not None:
            self._text_mode = bool(text_mode)

        use_gui = self.config.show_body_gui if show_gui is None else show_gui
        self.proactive.start()

        if start_gestures:
            self.vision.start_hand_tracking(mode=gesture_mode)
        elif start_camera:
            self.vision.start_camera()

        if use_gui:
            try:
                from jarvis.body_gui import JarvisBodyWindow

                self._gui = JarvisBodyWindow(
                    on_submit_command=self._on_gui_submit,
                    on_voice_profile=self._on_gui_voice_profile,
                    on_rate_change=self.speech.set_rate,
                    on_pitch_change=self.speech.set_pitch,
                    on_volume_change=self._on_gui_volume_change,
                    on_tts_toggle=lambda e: setattr(self.speech, "enabled", e),
                    on_test_voice=self._on_gui_test_voice,
                    on_ai_provider_change=self._on_gui_ai_provider,
                    on_permission_mode_change=self._on_gui_perm_mode,
                    on_toggle_mic=self._on_gui_toggle_mic,
                    on_close=self._on_gui_close,
                    on_dashboard_refresh=self._get_dashboard_snapshot,
                    on_toggle_proactive=self.proactive.set_enabled,
                    on_complete_task=self._ui_complete_task,
                    on_remove_schedule=self._ui_remove_schedule,
                    on_run_routine=self._ui_run_routine,
                    on_mic_device_change=self._on_gui_mic_device,
                    on_mic_sensitivity_change=self._on_gui_mic_sensitivity,
                    on_test_mic=self._on_gui_test_mic,
                    mic_devices=self.listener.list_input_devices(),
                    initial_mic_device=self.listener.device_index,
                    initial_mic_sensitivity=self.listener.sensitivity,
                    initial_mic_paused=self._text_mode,
                    initial_voice_profile=self.config.voice_profile,
                    initial_rate=getattr(self.config, "speech_rate", 182),
                    initial_pitch=self.config.speech_pitch,
                    initial_volume=int(round(getattr(self.config, "speech_volume", 1.0) * 100)),
                    initial_ai_provider=getattr(self.config, "ai_provider", "auto"),
                    initial_permission_mode=self.permissions.mode,
                    initial_proactive=True,
                )
                self.hotkeys.start()
            except Exception as exc:
                print(f"[GUI Info] Could not open Holographic Body UI ({exc}); falling back to CLI.")
                self._gui = None

        try:
            if self._gui is not None:
                worker = threading.Thread(
                    target=lambda: self._assistant_loop(skip_greeting=skip_greeting),
                    daemon=True,
                    name="JarvisAssistantCore",
                )
                worker.start()
                self._gui.run_mainloop()
                self._stop_event.set()
                worker.join(timeout=1.5)
            else:
                self._assistant_loop(skip_greeting=skip_greeting)
        except KeyboardInterrupt:
            print("\nShutting down Jarvis...")
        finally:
            self.hotkeys.stop()
            self.proactive.stop()
            self.schedules.shutdown()
            self.timers.shutdown()
            self.vision.close_camera()
            self.speech.shutdown()
