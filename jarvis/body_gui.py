"""Jarvis Next-Gen Holographic Talking Body, Voice Studio, Mini-Orb HUD & Command Center."""

from __future__ import annotations

import math
import queue
import threading
import time
import tkinter as tk
from tkinter import scrolledtext, ttk
from typing import Any, Callable, Optional

import psutil

from jarvis.ai_brain import PROVIDER_REGISTRY
from jarvis.speech import VOICE_PROFILES


BG_DARK = "#070b14"
BG_PANEL = "#0e1628"
BG_CARD = "#142038"
BG_INPUT = "#0b1222"
ACCENT_CYAN = "#22d3ee"
ACCENT_BLUE = "#38bdf8"
ACCENT_GREEN = "#10b981"
ACCENT_GOLD = "#f59e0b"
ACCENT_RED = "#f43f5e"
TEXT_PRIMARY = "#e2e8f0"
TEXT_MUTED = "#94a3b8"


class JarvisBodyWindow:
    """Animated holographic upper-body HUD with Mini-Orb mode, equalizer & tabbed dashboard."""

    def __init__(
        self,
        on_submit_command: Callable[[str], None],
        on_voice_profile: Callable[[str], None],
        on_rate_change: Callable[[int], None],
        on_pitch_change: Callable[[int], None],
        on_volume_change: Callable[[int], None],
        on_tts_toggle: Callable[[bool], None],
        on_test_voice: Callable[[], None],
        on_ai_provider_change: Callable[[str], None],
        on_permission_mode_change: Callable[[str], None],
        on_toggle_mic: Callable[[bool], None],
        on_close: Callable[[], None],
        on_dashboard_refresh: Optional[Callable[[], dict[str, Any]]] = None,
        on_toggle_proactive: Optional[Callable[[bool], None]] = None,
        on_complete_task: Optional[Callable[[int], None]] = None,
        on_remove_schedule: Optional[Callable[[int], None]] = None,
        on_run_routine: Optional[Callable[[str], None]] = None,
        on_mic_device_change: Optional[Callable[[Optional[int]], None]] = None,
        on_mic_sensitivity_change: Optional[Callable[[float], None]] = None,
        on_test_mic: Optional[Callable[[], None]] = None,
        mic_devices: Optional[list[tuple[Optional[int], str]]] = None,
        initial_mic_device: Optional[int] = None,
        initial_mic_sensitivity: float = 1.0,
        initial_mic_paused: bool = False,
        initial_voice_profile: str = "david",
        initial_rate: int = 182,
        initial_pitch: int = 0,
        initial_volume: int = 100,
        initial_ai_provider: str = "auto",
        initial_permission_mode: str = "high_risk_only",
        initial_proactive: bool = True,
    ) -> None:
        self.on_submit_command = on_submit_command
        self.on_voice_profile = on_voice_profile
        self.on_rate_change = on_rate_change
        self.on_pitch_change = on_pitch_change
        self.on_volume_change = on_volume_change
        self.on_tts_toggle = on_tts_toggle
        self.on_test_voice = on_test_voice
        self.on_ai_provider_change = on_ai_provider_change
        self.on_permission_mode_change = on_permission_mode_change
        self.on_toggle_mic = on_toggle_mic
        self.on_close = on_close

        self.on_dashboard_refresh = on_dashboard_refresh
        self.on_toggle_proactive = on_toggle_proactive
        self.on_complete_task = on_complete_task
        self.on_remove_schedule = on_remove_schedule
        self.on_run_routine = on_run_routine
        self.on_mic_device_change = on_mic_device_change
        self.on_mic_sensitivity_change = on_mic_sensitivity_change
        self.on_test_mic = on_test_mic
        self._mic_devices = mic_devices or [(None, "System Default Mic")]
        self._mic_label_to_id = {label: dev_id for dev_id, label in self._mic_devices}
        self._mic_id_to_label = {dev_id: label for dev_id, label in self._mic_devices}
        self._initial_mic_device = initial_mic_device
        self._initial_mic_sensitivity = float(initial_mic_sensitivity)

        self._event_queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._closed = False
        self._state = "idle"  # idle | listening | thinking | speaking | alert
        self._speaking_text = ""
        self._agent_progress_text = ""
        self._mic_paused = bool(initial_mic_paused)
        self._tts_enabled = True
        self._proactive_enabled = bool(initial_proactive)
        self._mini_mode = False
        self._closing_notified = False
        self._badge_text = "CAM: OFF  |  TRACK: OFF  |  AI: READY"
        self._active_timers = 0
        self._audio_level = 0.0
        self._eq_levels = [0.08] * 16
        self._last_dashboard_sync = 0.0

        self.root = tk.Tk()
        self.root.title("J.A.R.V.I.S. — Holographic AI Command Center")
        self.root.geometry("1120x710")
        self.root.minsize(920, 610)
        self.root.configure(bg=BG_DARK)
        self.root.protocol("WM_DELETE_WINDOW", self._handle_close)

        self._profile_label_to_id = {
            f"{p.display_name} ({'HD' if p.backend == 'neural' else 'Offline'})": pid
            for pid, p in VOICE_PROFILES.items()
        }
        self._profile_id_to_label = {v: k for k, v in self._profile_label_to_id.items()}

        self._configure_ttk_theme()
        self._build_ui(
            initial_voice_profile=initial_voice_profile,
            initial_rate=initial_rate,
            initial_pitch=initial_pitch,
            initial_volume=initial_volume,
            initial_ai_provider=initial_ai_provider,
            initial_permission_mode=initial_permission_mode,
        )

        # Prime non-blocking CPU baseline
        try:
            psutil.cpu_percent(interval=None)
        except Exception:
            pass

        self._last_blink = time.monotonic()
        self._next_blink = self._last_blink + 3.2
        self._blink_until = 0.0
        self._last_telemetry = 0.0

        self.root.after(40, self._animation_tick)

    @property
    def is_mini_mode(self) -> bool:
        return self._mini_mode

    def _configure_ttk_theme(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Jarvis.TNotebook", background=BG_DARK, borderwidth=0)
        style.configure(
            "Jarvis.TNotebook.Tab",
            background=BG_CARD,
            foreground=TEXT_MUTED,
            padding=(12, 6),
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
        )
        style.map(
            "Jarvis.TNotebook.Tab",
            background=[("selected", BG_PANEL)],
            foreground=[("selected", ACCENT_CYAN)],
        )
        style.configure(
            "Jarvis.Horizontal.TProgressbar",
            troughcolor="#0b1222",
            background=ACCENT_CYAN,
            borderwidth=0,
            thickness=8,
        )

    def _build_ui(
        self,
        initial_voice_profile: str,
        initial_rate: int,
        initial_pitch: int,
        initial_volume: int,
        initial_ai_provider: str,
        initial_permission_mode: str,
    ) -> None:
        # Top Header Bar
        self.header_frame = tk.Frame(self.root, bg=BG_PANEL, height=48, padx=14)
        self.header_frame.pack(fill=tk.X, side=tk.TOP)

        self.title_label = tk.Label(
            self.header_frame,
            text="◈  J.A.R.V.I.S. CORE v3.0",
            font=("Segoe UI", 12, "bold"),
            bg=BG_PANEL,
            fg=ACCENT_CYAN,
        )
        self.title_label.pack(side=tk.LEFT, pady=10)

        self.mini_btn = tk.Button(
            self.header_frame,
            text="◈ Mini Orb",
            command=lambda: self.toggle_mini_mode(),
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            activebackground="#1d2f52",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=9,
            pady=4,
            cursor="hand2",
        )
        self.mini_btn.pack(side=tk.RIGHT, padx=(6, 0), pady=8)

        self.mic_btn = tk.Button(
            self.header_frame,
            text="🎙 Mic: PAUSED" if self._mic_paused else "🎙 Mic: LIVE",
            command=self._toggle_mic_clicked,
            bg="#78350f" if self._mic_paused else "#0f5132",
            fg="#ffffff",
            activebackground="#146c43",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.mic_btn.pack(side=tk.RIGHT, padx=(6, 0), pady=8)

        self.badge_label = tk.Label(
            self.header_frame,
            text=self._badge_text,
            font=("Consolas", 9),
            bg=BG_PANEL,
            fg=TEXT_MUTED,
        )
        self.badge_label.pack(side=tk.RIGHT, padx=10)

        # Agent step status strip (hidden unless active)
        self.agent_banner = tk.Label(
            self.root,
            text="",
            font=("Consolas", 9, "bold"),
            bg="#10253f",
            fg=ACCENT_GOLD,
            anchor="w",
            padx=12,
            pady=4,
        )

        # Main Two-Column Body
        self.main_frame = tk.Frame(self.root, bg=BG_DARK, padx=12, pady=10)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Left Panel: Holographic Talking Body + Equalizer + Live Telemetry
        self.left_col = tk.Frame(self.main_frame, bg=BG_PANEL, width=370, padx=10, pady=10)
        self.left_col.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        self.left_col.pack_propagate(False)

        self.state_label = tk.Label(
            self.left_col,
            text="● STANDBY — READY",
            font=("Consolas", 10, "bold"),
            bg=BG_PANEL,
            fg=ACCENT_CYAN,
        )
        self.state_label.pack(pady=(0, 6))

        self.body_canvas = tk.Canvas(
            self.left_col,
            width=346,
            height=410,
            bg="#050912",
            highlightthickness=1,
            highlightbackground="#1e3254",
        )
        self.body_canvas.pack(fill=tk.BOTH, expand=False)

        self.caption_label = tk.Label(
            self.left_col,
            text="Awaiting command... (Ctrl+Alt+J to summon)",
            font=("Segoe UI", 9, "italic"),
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            wraplength=340,
            justify=tk.CENTER,
            height=2,
        )
        self.caption_label.pack(fill=tk.X, pady=(8, 6))

        # Mini-orb inline expand & input controls (packed only in mini mode)
        self.mini_input_frame = tk.Frame(self.left_col, bg=BG_PANEL)

        # Telemetry Bars Frame
        self.tele_frame = tk.Frame(self.left_col, bg=BG_CARD, padx=10, pady=8)
        self.tele_frame.pack(fill=tk.X, pady=(4, 0))

        self.telemetry_label = tk.Label(
            self.tele_frame,
            text="CPU: --%  |  RAM: --%  |  BAT: --",
            font=("Consolas", 9),
            bg=BG_CARD,
            fg=ACCENT_BLUE,
        )
        self.telemetry_label.pack(anchor="w")

        self.cpu_bar = ttk.Progressbar(self.tele_frame, style="Jarvis.Horizontal.TProgressbar", maximum=100)
        self.cpu_bar.pack(fill=tk.X, pady=(4, 2))
        self.ram_bar = ttk.Progressbar(self.tele_frame, style="Jarvis.Horizontal.TProgressbar", maximum=100)
        self.ram_bar.pack(fill=tk.X, pady=(2, 0))

        # Right Column: Tabbed Command Center
        self.right_col = tk.Frame(self.main_frame, bg=BG_DARK)
        self.right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(self.right_col, style="Jarvis.TNotebook")
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_chat = tk.Frame(self.notebook, bg=BG_PANEL, padx=10, pady=10)
        self.tab_voice = tk.Frame(self.notebook, bg=BG_PANEL, padx=12, pady=12)
        self.tab_memory = tk.Frame(self.notebook, bg=BG_PANEL, padx=10, pady=10)
        self.tab_schedules = tk.Frame(self.notebook, bg=BG_PANEL, padx=10, pady=10)
        self.tab_system = tk.Frame(self.notebook, bg=BG_PANEL, padx=10, pady=10)

        self.notebook.add(self.tab_chat, text=" 💬 Chat & Agent ")
        self.notebook.add(self.tab_voice, text=" 🎙 Voice & AI ")
        self.notebook.add(self.tab_memory, text=" 🧠 Memory & Tasks ")
        self.notebook.add(self.tab_schedules, text=" ⏰ Schedules ")
        self.notebook.add(self.tab_system, text=" ⚙ System ")
        self.notebook.bind("<<NotebookTabChanged>>", lambda _e: self._refresh_dashboard_data(force=True))

        self._build_chat_tab()
        self._build_voice_ai_tab(
            initial_voice_profile=initial_voice_profile,
            initial_rate=initial_rate,
            initial_pitch=initial_pitch,
            initial_volume=initial_volume,
            initial_ai_provider=initial_ai_provider,
            initial_permission_mode=initial_permission_mode,
        )
        self._build_memory_tab()
        self._build_schedules_tab()
        self._build_system_tab()

    def _build_chat_tab(self) -> None:
        self.chat_box = scrolledtext.ScrolledText(
            self.tab_chat,
            wrap=tk.WORD,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_CYAN,
            font=("Segoe UI", 10),
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self.chat_box.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self.chat_box.tag_config("user", foreground="#60a5fa", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("jarvis", foreground="#34d399", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("system", foreground="#fbbf24", font=("Segoe UI", 9, "italic"))

        # Quick Action Matrix
        quick_frame = tk.Frame(self.tab_chat, bg=BG_PANEL)
        quick_frame.pack(fill=tk.X, pady=(0, 8))
        quick_buttons = [
            ("🖐 Finger Control", "start finger tracking"),
            ("📋 Daily Briefing", "daily briefing"),
            ("💻 Work Mode", "work mode"),
            ("👁 Look Screen", "look at screen"),
            ("🧹 Close Camera", "close camera"),
            ("🔒 Lock PC", "lock computer"),
        ]
        for label, cmd in quick_buttons:
            tk.Button(
                quick_frame,
                text=label,
                command=lambda c=cmd: self._dispatch_command_text(c),
                bg=BG_CARD,
                fg=TEXT_PRIMARY,
                activebackground="#1d2f52",
                activeforeground=ACCENT_CYAN,
                relief=tk.FLAT,
                font=("Segoe UI", 8, "bold"),
                padx=8,
                pady=4,
                cursor="hand2",
            ).pack(side=tk.LEFT, padx=(0, 5))

        # Input bar (keeps exact attribute `self.cmd_entry` for tests/callers)
        entry_row = tk.Frame(self.tab_chat, bg=BG_PANEL)
        entry_row.pack(fill=tk.X)

        self.cmd_entry = tk.Entry(
            entry_row,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_CYAN,
            relief=tk.FLAT,
            font=("Segoe UI", 11),
        )
        self.cmd_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 8))
        self.cmd_entry.bind("<Return>", lambda _e: self._send_entry())

        tk.Button(
            entry_row,
            text="Send ➤",
            command=self._send_entry,
            bg=ACCENT_CYAN,
            fg="#050912",
            activebackground=ACCENT_BLUE,
            relief=tk.FLAT,
            font=("Segoe UI", 10, "bold"),
            padx=16,
            pady=6,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

    def _build_voice_ai_tab(
        self,
        initial_voice_profile: str,
        initial_rate: int,
        initial_pitch: int,
        initial_volume: int,
        initial_ai_provider: str,
        initial_permission_mode: str,
    ) -> None:
        voice_card = tk.LabelFrame(
            self.tab_voice,
            text="  Voice Synthesis Studio  ",
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=10,
            bd=1,
            relief=tk.GROOVE,
        )
        voice_card.pack(fill=tk.X, pady=(0, 10))

        row1 = tk.Frame(voice_card, bg=BG_CARD)
        row1.pack(fill=tk.X, pady=4)
        tk.Label(row1, text="Voice Persona:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        init_label = self._profile_id_to_label.get(
            initial_voice_profile, next(iter(self._profile_label_to_id))
        )
        self.voice_var = tk.StringVar(value=init_label)
        voice_combo = ttk.Combobox(
            row1,
            textvariable=self.voice_var,
            values=list(self._profile_label_to_id.keys()),
            state="readonly",
            width=36,
        )
        voice_combo.pack(side=tk.LEFT, padx=8)
        voice_combo.bind("<<ComboboxSelected>>", self._on_voice_selected)

        tk.Button(
            row1,
            text="🔊 Test Voice",
            command=self.on_test_voice,
            bg="#1e3a5f",
            fg=ACCENT_CYAN,
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        self.tts_btn = tk.Button(
            row1,
            text="Speech: ON",
            command=self._toggle_tts_clicked,
            bg="#0f5132",
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
            cursor="hand2",
        )
        self.tts_btn.pack(side=tk.RIGHT, padx=(0, 6))

        sliders = tk.Frame(voice_card, bg=BG_CARD)
        sliders.pack(fill=tk.X, pady=(8, 0))

        self.rate_var = tk.IntVar(value=initial_rate)
        self.pitch_var = tk.IntVar(value=initial_pitch)
        self.vol_var = tk.IntVar(value=initial_volume)

        for idx, (lbl, var, lo, hi, cmd) in enumerate(
            [
                ("Speed (WPM)", self.rate_var, 100, 280, lambda v: self.on_rate_change(int(float(v)))),
                ("Pitch Tone", self.pitch_var, -8, 8, lambda v: self.on_pitch_change(int(float(v)))),
                ("Volume (%)", self.vol_var, 0, 100, lambda v: self.on_volume_change(int(float(v)))),
            ]
        ):
            col = tk.Frame(sliders, bg=BG_CARD)
            col.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0 if idx == 0 else 8, 0))
            tk.Label(col, text=lbl, bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(anchor="w")
            tk.Scale(
                col,
                from_=lo,
                to=hi,
                orient=tk.HORIZONTAL,
                variable=var,
                command=cmd,
                bg=BG_CARD,
                fg=TEXT_PRIMARY,
                troughcolor=BG_INPUT,
                highlightthickness=0,
            ).pack(fill=tk.X)

        ai_card = tk.LabelFrame(
            self.tab_voice,
            text="  Microphone & Input Signal  ",
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=10,
            bd=1,
            relief=tk.GROOVE,
        )
        ai_card_mic = ai_card
        ai_card_mic.pack(fill=tk.X, pady=(0, 10))

        mic_row1 = tk.Frame(ai_card_mic, bg=BG_CARD)
        mic_row1.pack(fill=tk.X, pady=4)
        tk.Label(mic_row1, text="Input Mic:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        init_mic_lbl = self._mic_id_to_label.get(self._initial_mic_device, self._mic_devices[0][1])
        self.mic_dev_var = tk.StringVar(value=init_mic_lbl)
        mic_combo = ttk.Combobox(
            mic_row1,
            textvariable=self.mic_dev_var,
            values=[lbl for _, lbl in self._mic_devices],
            state="readonly",
            width=40,
        )
        mic_combo.pack(side=tk.LEFT, padx=8)
        mic_combo.bind("<<ComboboxSelected>>", self._on_mic_device_selected)

        tk.Button(
            mic_row1,
            text="🎯 Test Mic",
            command=self._on_test_mic_clicked,
            bg="#1e3a5f",
            fg=ACCENT_CYAN,
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        mic_row2 = tk.Frame(ai_card_mic, bg=BG_CARD)
        mic_row2.pack(fill=tk.X, pady=(6, 0))
        tk.Label(mic_row2, text="Sensitivity:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.mic_sens_var = tk.DoubleVar(value=self._initial_mic_sensitivity)
        tk.Scale(
            mic_row2,
            from_=0.5,
            to=3.0,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            variable=self.mic_sens_var,
            command=self._on_mic_sens_changed,
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            troughcolor=BG_INPUT,
            highlightthickness=0,
            length=180,
        ).pack(side=tk.LEFT, padx=(6, 16))
        tk.Label(mic_row2, text="Live Signal:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.mic_meter = ttk.Progressbar(mic_row2, style="Jarvis.Horizontal.TProgressbar", maximum=100)
        self.mic_meter.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))

        ai_card = tk.LabelFrame(
            self.tab_voice,
            text="  AI Brain & Safety Governance  ",
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=10,
            bd=1,
            relief=tk.GROOVE,
        )
        ai_card.pack(fill=tk.X)

        ai_row = tk.Frame(ai_card, bg=BG_CARD)
        ai_row.pack(fill=tk.X, pady=4)
        tk.Label(ai_row, text="AI Brain:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        providers = ["auto"] + list(PROVIDER_REGISTRY.keys())
        self.ai_var = tk.StringVar(value=initial_ai_provider)
        ai_combo = ttk.Combobox(ai_row, textvariable=self.ai_var, values=providers, state="readonly", width=18)
        ai_combo.pack(side=tk.LEFT, padx=(6, 16))
        ai_combo.bind("<<ComboboxSelected>>", lambda _e: self.on_ai_provider_change(self.ai_var.get()))

        tk.Label(ai_row, text="Permissions:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.perm_var = tk.StringVar(value=initial_permission_mode)
        perm_combo = ttk.Combobox(
            ai_row,
            textvariable=self.perm_var,
            values=["high_risk_only", "always_ask", "trusted"],
            state="readonly",
            width=18,
        )
        perm_combo.pack(side=tk.LEFT, padx=6)
        perm_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self.on_permission_mode_change(self.perm_var.get())
        )

        pro_row = tk.Frame(ai_card, bg=BG_CARD)
        pro_row.pack(fill=tk.X, pady=(8, 0))
        self.proactive_btn = tk.Button(
            pro_row,
            text=f"🛡 Proactive Health Alerts: {'ON' if self._proactive_enabled else 'OFF'}",
            command=self._toggle_proactive_clicked,
            bg="#0f5132" if self._proactive_enabled else "#334155",
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            cursor="hand2",
        )
        self.proactive_btn.pack(side=tk.LEFT)

        tk.Button(
            pro_row,
            text="🔌 Configure New AI Key",
            command=lambda: self._dispatch_command_text("configure ai"),
            bg="#1e3a5f",
            fg=ACCENT_CYAN,
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=5,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

    def _build_memory_tab(self) -> None:
        top = tk.Frame(self.tab_memory, bg=BG_PANEL)
        top.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            top,
            text="Persistent Memory, Tasks, Notes & Custom Routines",
            bg=BG_PANEL,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)
        tk.Button(
            top,
            text="↻ Refresh",
            command=lambda: self._refresh_dashboard_data(force=True),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        self.memory_text = scrolledtext.ScrolledText(
            self.tab_memory,
            height=14,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            font=("Consolas", 9),
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self.memory_text.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        act_row = tk.Frame(self.tab_memory, bg=BG_PANEL)
        act_row.pack(fill=tk.X)
        tk.Label(act_row, text="Complete Task #:", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.task_idx_entry = tk.Entry(act_row, width=5, bg=BG_INPUT, fg=TEXT_PRIMARY, relief=tk.FLAT)
        self.task_idx_entry.pack(side=tk.LEFT, padx=6, ipady=3)
        tk.Button(
            act_row,
            text="✔ Done",
            command=self._complete_task_clicked,
            bg=ACCENT_GREEN,
            fg="#050912",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=3,
        ).pack(side=tk.LEFT, padx=(0, 14))

        tk.Label(act_row, text="Run Routine:", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.routine_var = tk.StringVar(value="morning")
        self.routine_combo = ttk.Combobox(
            act_row,
            textvariable=self.routine_var,
            values=["morning", "work", "focus", "gaming", "chill"],
            state="readonly",
            width=14,
        )
        self.routine_combo.pack(side=tk.LEFT, padx=6)
        tk.Button(
            act_row,
            text="▶ Run",
            command=self._run_routine_clicked,
            bg=ACCENT_CYAN,
            fg="#050912",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=3,
        ).pack(side=tk.LEFT)

    def _build_schedules_tab(self) -> None:
        hdr = tk.Frame(self.tab_schedules, bg=BG_PANEL)
        hdr.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            hdr,
            text="Active Countdown Timers & Persistent Recurring Schedules",
            bg=BG_PANEL,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)
        tk.Button(
            hdr,
            text="↻ Refresh",
            command=lambda: self._refresh_dashboard_data(force=True),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=3,
        ).pack(side=tk.RIGHT)

        self.schedules_text = scrolledtext.ScrolledText(
            self.tab_schedules,
            height=14,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            font=("Consolas", 9),
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self.schedules_text.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        ctrl = tk.Frame(self.tab_schedules, bg=BG_PANEL)
        ctrl.pack(fill=tk.X)
        tk.Label(ctrl, text="Remove Schedule ID #:", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.sched_id_entry = tk.Entry(ctrl, width=6, bg=BG_INPUT, fg=TEXT_PRIMARY, relief=tk.FLAT)
        self.sched_id_entry.pack(side=tk.LEFT, padx=6, ipady=3)
        tk.Button(
            ctrl,
            text="🗑 Remove",
            command=self._remove_schedule_clicked,
            bg=ACCENT_RED,
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=3,
        ).pack(side=tk.LEFT, padx=(0, 12))
        tk.Button(
            ctrl,
            text="+ Drink Water (45m)",
            command=lambda: self._dispatch_command_text("every 45 minutes remind me to drink water"),
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=3,
        ).pack(side=tk.RIGHT)

    def _build_system_tab(self) -> None:
        hdr = tk.Frame(self.tab_system, bg=BG_PANEL)
        hdr.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            hdr,
            text="Hardware Telemetry, Vision HUD & Top Processes",
            bg=BG_PANEL,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)
        tk.Button(
            hdr,
            text="↻ Refresh",
            command=lambda: self._refresh_dashboard_data(force=True),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=3,
        ).pack(side=tk.RIGHT)

        self.system_text = scrolledtext.ScrolledText(
            self.tab_system,
            height=15,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            font=("Consolas", 9),
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self.system_text.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        btns = tk.Frame(self.tab_system, bg=BG_PANEL)
        btns.pack(fill=tk.X)
        for lbl, cmd in [
            ("📊 Full Hardware Report", "hardware info"),
            ("🌐 Network Status", "network status"),
            ("📸 Screenshot", "take screenshot"),
            ("🖐 Toggle Finger Mode", "toggle tracking mode"),
        ]:
            tk.Button(
                btns,
                text=lbl,
                command=lambda c=cmd: self._dispatch_command_text(c),
                bg=BG_CARD,
                fg=TEXT_PRIMARY,
                relief=tk.FLAT,
                font=("Segoe UI", 8, "bold"),
                padx=8,
                pady=4,
            ).pack(side=tk.LEFT, padx=(0, 6))

    # --- Thread-safe UI Queue API ---
    def enqueue(self, fn: Callable[[], None]) -> None:
        if not self._closed:
            self._event_queue.put(fn)

    def set_state(self, state: str, text: str = "") -> None:
        def _apply() -> None:
            mapping = {
                "speaking_start": ("speaking", f"🔊 SPEAKING", ACCENT_BLUE),
                "speaking_end": ("idle", "● STANDBY — READY", ACCENT_CYAN),
                "listening_start": ("listening", "🎙 LISTENING...", ACCENT_GREEN),
                "listening_end": ("idle", "● STANDBY — READY", ACCENT_CYAN),
                "thinking": ("thinking", "⚡ THINKING...", ACCENT_GOLD),
                "alert": ("alert", "⚠ PROACTIVE ALERT", ACCENT_RED),
            }
            norm, label, color = mapping.get(state, ("idle", "● STANDBY — READY", ACCENT_CYAN))
            self._state = norm
            self._speaking_text = text if norm in ("speaking", "alert") else ""
            if norm != "thinking":
                self._agent_progress_text = ""
                self._sync_agent_banner()
            self.state_label.configure(text=label, fg=color)
            if text:
                short = text if len(text) <= 88 else text[:85] + "..."
                self.caption_label.configure(text=short)
            elif norm == "listening":
                self.caption_label.configure(text="Listening for voice command...")
            elif norm == "thinking":
                self.caption_label.configure(text="Processing with Jarvis AI Core...")
            else:
                self.caption_label.configure(text="Awaiting command... (Ctrl+Alt+J to summon)")

        self.enqueue(_apply)

    def set_audio_level(self, level: float) -> None:
        clamped = max(0.0, min(1.0, float(level)))
        def _apply() -> None:
            self._audio_level = clamped
            try:
                self.mic_meter["value"] = clamped * 100.0
            except Exception:
                pass
        self.enqueue(_apply)

    def set_agent_progress(self, status_text: str) -> None:
        def _apply() -> None:
            self._agent_progress_text = status_text.strip()
            self._sync_agent_banner()

        self.enqueue(_apply)

    def _sync_agent_banner(self) -> None:
        if self._mini_mode or not self._agent_progress_text:
            self.agent_banner.pack_forget()
        else:
            self.agent_banner.configure(text=f"🤖 AUTONOMOUS AGENT  |  {self._agent_progress_text}")
            self.agent_banner.pack(fill=tk.X, before=self.main_frame)

    def append_chat(self, speaker: str, text: str) -> None:
        if not text:
            return

        def _apply() -> None:
            tag = "jarvis"
            prefix = "Jarvis"
            if speaker.lower() in ("you", "user"):
                tag = "user"
                prefix = "You"
            elif speaker.lower() == "system":
                tag = "system"
                prefix = "System"
            self.chat_box.configure(state=tk.NORMAL)
            self.chat_box.insert(tk.END, f"{prefix}: ", tag)
            self.chat_box.insert(tk.END, f"{text}\n")
            self.chat_box.see(tk.END)
            self.chat_box.configure(state=tk.DISABLED)

        self.enqueue(_apply)

    def set_status_badges(self, badge_text: str, active_timers: int = 0) -> None:
        def _apply() -> None:
            self._badge_text = badge_text
            self._active_timers = active_timers
            suffix = f"  |  TIMERS: {active_timers}" if active_timers else ""
            self.badge_label.configure(text=f"{badge_text}{suffix}")

        self.enqueue(_apply)

    def toggle_mini_mode(self, mini: Optional[bool] = None) -> bool:
        target = (not self._mini_mode) if mini is None else bool(mini)
        if target == self._mini_mode:
            return self._mini_mode
        self._mini_mode = target
        if self._mini_mode:
            self.right_col.pack_forget()
            self.tele_frame.pack_forget()
            self.badge_label.pack_forget()
            self.agent_banner.pack_forget()
            self.mini_btn.configure(text="⤢ Expand")
            self.left_col.configure(width=280)
            self.body_canvas.configure(height=220)
            self.root.geometry("304x360")
            self.root.minsize(280, 320)
            try:
                self.root.attributes("-topmost", True)
            except Exception:
                pass
        else:
            try:
                self.root.attributes("-topmost", False)
            except Exception:
                pass
            self.left_col.configure(width=370)
            self.body_canvas.configure(height=410)
            self.tele_frame.pack(fill=tk.X, pady=(4, 0))
            self.right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            self.badge_label.pack(side=tk.RIGHT, padx=10)
            self.mini_btn.configure(text="◈ Mini Orb")
            self.root.minsize(920, 610)
            self.root.geometry("1120x710")
            self._sync_agent_banner()
        return self._mini_mode

    def summon_window(self) -> None:
        def _apply() -> None:
            try:
                self.root.deiconify()
                self.root.lift()
                self.root.focus_force()
                if not self._mini_mode:
                    self.cmd_entry.focus_set()
            except Exception:
                pass

        self.enqueue(_apply)

    # --- Internal UI Callbacks ---
    def _dispatch_command_text(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self.on_submit_command(cleaned)

    def _send_entry(self) -> None:
        text = self.cmd_entry.get().strip()
        if not text:
            return
        self.cmd_entry.delete(0, tk.END)
        self.on_submit_command(text)

    def _on_voice_selected(self, _event=None) -> None:
        pid = self._profile_label_to_id.get(self.voice_var.get())
        if pid:
            self.on_voice_profile(pid)

    def _on_mic_device_selected(self, _event=None) -> None:
        dev_id = self._mic_label_to_id.get(self.mic_dev_var.get())
        if self.on_mic_device_change:
            self.on_mic_device_change(dev_id)

    def _on_mic_sens_changed(self, val: str) -> None:
        if self.on_mic_sensitivity_change:
            self.on_mic_sensitivity_change(float(val))

    def _on_test_mic_clicked(self) -> None:
        if self.on_test_mic:
            self.on_test_mic()

    def _toggle_tts_clicked(self) -> None:
        self._tts_enabled = not self._tts_enabled
        self.tts_btn.configure(
            text="Speech: ON" if self._tts_enabled else "Speech: OFF",
            bg="#0f5132" if self._tts_enabled else "#7f1d1d",
        )
        self.on_tts_toggle(self._tts_enabled)

    def _toggle_mic_clicked(self) -> None:
        self._mic_paused = not self._mic_paused
        self.mic_btn.configure(
            text="🎙 Mic: PAUSED" if self._mic_paused else "🎙 Mic: LIVE",
            bg="#78350f" if self._mic_paused else "#0f5132",
        )
        self.on_toggle_mic(self._mic_paused)

    def _toggle_proactive_clicked(self) -> None:
        self._proactive_enabled = not self._proactive_enabled
        self.proactive_btn.configure(
            text=f"🛡 Proactive Health Alerts: {'ON' if self._proactive_enabled else 'OFF'}",
            bg="#0f5132" if self._proactive_enabled else "#334155",
        )
        if self.on_toggle_proactive:
            self.on_toggle_proactive(self._proactive_enabled)

    def _complete_task_clicked(self) -> None:
        raw = self.task_idx_entry.get().strip()
        if raw.isdigit() and self.on_complete_task:
            self.on_complete_task(int(raw))
            self.task_idx_entry.delete(0, tk.END)
            self._refresh_dashboard_data(force=True)

    def _remove_schedule_clicked(self) -> None:
        raw = self.sched_id_entry.get().strip()
        if raw.isdigit() and self.on_remove_schedule:
            self.on_remove_schedule(int(raw))
            self.sched_id_entry.delete(0, tk.END)
            self._refresh_dashboard_data(force=True)

    def _run_routine_clicked(self) -> None:
        name = self.routine_var.get().strip()
        if not name:
            return
        if self.on_run_routine:
            self.on_run_routine(name)
        else:
            self._dispatch_command_text(f"{name} mode")

    def _set_readonly_text(self, widget: scrolledtext.ScrolledText, content: str) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, content)
        widget.configure(state=tk.DISABLED)

    def _refresh_dashboard_data(self, force: bool = False) -> None:
        if not self.on_dashboard_refresh or self._mini_mode:
            return
        now = time.monotonic()
        if not force and (now - self._last_dashboard_sync) < 1.8:
            return
        self._last_dashboard_sync = now
        try:
            snap = self.on_dashboard_refresh()
        except Exception:
            return

        # Populate Memory & Tasks tab
        facts = snap.get("facts", [])
        tasks = snap.get("tasks", [])
        notes = snap.get("notes", [])
        routines = snap.get("routines", {})

        mem_lines = ["=== STORED PERSONAL MEMORY ==="]
        mem_lines.extend(f"  • {f}" for f in facts) if facts else mem_lines.append("  (none yet)")
        mem_lines.append("\n=== PENDING TASKS ===")
        if tasks:
            for idx, t in enumerate(tasks, start=1):
                mark = "✔" if t.get("done") else "○"
                mem_lines.append(f"  {idx}. [{mark}] {t.get('text', '')}")
        else:
            mem_lines.append("  (no tasks)")
        mem_lines.append("\n=== QUICK NOTES ===")
        mem_lines.extend(f"  - {n}" for n in notes) if notes else mem_lines.append("  (none)")
        mem_lines.append("\n=== SAVED ROUTINES ===")
        for rname, rsteps in sorted(routines.items()):
            mem_lines.append(f"  ▶ {rname}: {' -> '.join(rsteps)}")
        self._set_readonly_text(self.memory_text, "\n".join(mem_lines))
        if routines:
            self.routine_combo.configure(values=sorted(routines.keys()))

        # Populate Schedules & Timers tab
        timers = snap.get("timers", [])
        schedules = snap.get("schedules", [])
        sched_lines = ["=== ACTIVE COUNTDOWN TIMERS ==="]
        if timers:
            for tm in timers:
                sched_lines.append(
                    f"  ⏱ #{tm.get('id')} {tm.get('label', 'Timer')} — {tm.get('remaining_sec', 0)}s remaining"
                )
        else:
            sched_lines.append("  (no active countdown timers)")
        sched_lines.append("\n=== PERSISTENT RECURRING SCHEDULES ===")
        if schedules:
            for s in schedules:
                if s.get("kind") == "daily":
                    when = f"Daily @ {s.get('daily_time', '00:00')}"
                else:
                    secs = int(s.get("interval_sec", 60))
                    when = f"Every {secs // 60}m" if secs >= 60 and secs % 60 == 0 else f"Every {secs}s"
                kind_lbl = "CMD" if s.get("is_command") else "REMIND"
                sched_lines.append(f"  #{s.get('id')} [{kind_lbl}] {when} -> {s.get('message', '')}")
        else:
            sched_lines.append("  (no recurring schedules — try 'every 30 minutes remind me to stretch')")
        self._set_readonly_text(self.schedules_text, "\n".join(sched_lines))

        # Populate System tab
        procs = snap.get("processes", [])
        sys_lines = [
            f"Vision HUD: {self._badge_text}",
            f"Permission Governance: {snap.get('permission_mode', 'high_risk_only')}",
            f"Proactive Health Monitor: {'ACTIVE' if snap.get('proactive_enabled', True) else 'PAUSED'}",
            f"Global Hotkeys: Ctrl+Alt+J (Summon)  |  Ctrl+Alt+M (Mini Orb)",
            "\n=== TOP RUNNING PROCESSES ===",
        ]
        sys_lines.extend(f"  {line}" for line in procs) if procs else sys_lines.append("  (unavailable)")
        self._set_readonly_text(self.system_text, "\n".join(sys_lines))

    def _process_events(self) -> None:
        for _ in range(40):
            try:
                fn = self._event_queue.get_nowait()
                fn()
            except queue.Empty:
                break
            except Exception:
                pass

    def _update_telemetry(self, now: float) -> None:
        if now - self._last_telemetry < 1.5:
            return
        self._last_telemetry = now
        try:
            cpu = float(psutil.cpu_percent(interval=None))
            ram = float(psutil.virtual_memory().percent)
            batt = psutil.sensors_battery()
            batt_txt = f"{batt.percent:.0f}%{'⚡' if batt.power_plugged else ''}" if batt else "AC"
            self.telemetry_label.configure(
                text=f"CPU: {cpu:.0f}%  |  RAM: {ram:.0f}%  |  BAT: {batt_txt}"
            )
            self.cpu_bar["value"] = min(100.0, cpu)
            self.ram_bar["value"] = min(100.0, ram)
        except Exception:
            pass
        # Sync active tab lazily if viewing non-chat tab
        try:
            current_tab = self.notebook.index(self.notebook.select())
            if current_tab in (2, 3, 4):
                self._refresh_dashboard_data(force=False)
        except Exception:
            pass

    def _draw_body_frame(self, now: float) -> None:
        if self._closed:
            return
        c = self.body_canvas
        c.delete("all")
        w = max(240, c.winfo_width() or (260 if self._mini_mode else 346))
        h = max(190, c.winfo_height() or (220 if self._mini_mode else 410))
        cx = w // 2
        cy = int(h * (0.45 if self._mini_mode else 0.42))

        palette = {
            "idle": ACCENT_CYAN,
            "listening": ACCENT_GREEN,
            "thinking": ACCENT_GOLD,
            "speaking": ACCENT_BLUE,
            "alert": ACCENT_RED,
        }
        ring_color = palette.get(self._state, ACCENT_CYAN)

        scale = 0.72 if self._mini_mode else 1.0
        pulse = math.sin(now * (5.2 if self._state in ("speaking", "listening", "alert") else 2.2))

        # Rotating holographic orbital rings
        r_outer = int((128 + 3 * pulse) * scale)
        start_deg = (now * 36) % 360
        c.create_arc(
            cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer,
            start=start_deg, extent=105, style=tk.ARC, outline="#164e63", width=2,
        )
        c.create_arc(
            cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer,
            start=(start_deg + 180) % 360, extent=105, style=tk.ARC, outline="#164e63", width=2,
        )

        r_mid = int((108 + 2 * pulse) * scale)
        c.create_arc(
            cx - r_mid, cy - r_mid, cx + r_mid, cy + r_mid,
            start=(-now * 54) % 360, extent=235, style=tk.ARC, outline=ring_color, width=2,
        )

        # Shoulders & chest armor silhouette (drawn cleanly in full & mini scaled)
        sh_y = cy + int(76 * scale)
        bot_y = int(h * 0.90)
        sw = int(124 * scale)
        nw = int(32 * scale)
        shoulder_pts = [
            cx - sw, bot_y,
            cx - int(102 * scale), sh_y + int(16 * scale),
            cx - nw, cy + int(56 * scale),
            cx + nw, cy + int(56 * scale),
            cx + int(102 * scale), sh_y + int(16 * scale),
            cx + sw, bot_y,
        ]
        c.create_polygon(shoulder_pts, fill="#0b172a", outline=ring_color, width=2)

        # Cybernetic conduits on collar
        c.create_line(cx - nw, cy + int(62 * scale), cx - int(72 * scale), bot_y - 14, fill="#1e40af", width=2)
        c.create_line(cx + nw, cy + int(62 * scale), cx + int(72 * scale), bot_y - 14, fill="#1e40af", width=2)

        # Arc Reactor core on chest
        arc_y = sh_y + int(42 * scale)
        arc_r = int((22 + (4 if self._state in ("speaking", "thinking") else 2) * abs(pulse)) * scale)
        c.create_oval(
            cx - arc_r - 5, arc_y - arc_r - 5, cx + arc_r + 5, arc_y + arc_r + 5,
            outline="#164e63", width=2,
        )
        c.create_oval(
            cx - arc_r, arc_y - arc_r, cx + arc_r, arc_y + arc_r,
            outline=ring_color, fill="#082f49", width=3,
        )
        c.create_oval(
            cx - max(5, arc_r // 2), arc_y - max(5, arc_r // 2),
            cx + max(5, arc_r // 2), arc_y + max(5, arc_r // 2),
            fill="#e0f2fe", outline="",
        )

        # Armored Head / Faceplate
        hw = int(50 * scale)
        hh = int(60 * scale)
        head_y = cy - int(6 * scale)
        c.create_polygon(
            [
                cx - int(34 * scale), head_y - hh,
                cx + int(34 * scale), head_y - hh,
                cx + hw, head_y - int(22 * scale),
                cx + int(40 * scale), head_y + int(34 * scale),
                cx + int(18 * scale), head_y + int(52 * scale),
                cx - int(18 * scale), head_y + int(52 * scale),
                cx - int(40 * scale), head_y + int(34 * scale),
                cx - hw, head_y - int(22 * scale),
            ],
            fill="#0d1b2e",
            outline=ring_color,
            width=2,
        )

        # Blinking Eyes
        if now >= self._next_blink:
            self._blink_until = now + 0.13
            self._next_blink = now + 3.4
        eyes_closed = now < self._blink_until
        eye_y = head_y - int(12 * scale)
        eye_off = int(20 * scale)
        ew = int(12 * scale)
        eh = max(1, int((1.5 if eyes_closed else 6.5) * scale))
        scan_dx = int(math.sin(now * 6.0) * 3 * scale) if self._state == "thinking" else 0
        for side in (-1, 1):
            ex = cx + side * eye_off + scan_dx
            c.create_rectangle(ex - ew, eye_y - eh, ex + ew, eye_y + eh, fill=ring_color, outline="#ffffff", width=1)

        # Mouth Visualizer Bars (Lip Sync)
        mouth_y = head_y + int(22 * scale)
        for i in range(9):
            dist_c = abs(i - 4)
            if self._state == "speaking":
                amp = (0.35 + 0.65 * abs(math.sin(now * 16.0 + i * 0.75))) * (1.0 - dist_c * 0.12)
            elif self._state == "listening":
                amp = max(0.18, self._audio_level * (1.0 - dist_c * 0.1))
            elif self._state == "thinking":
                amp = 0.28 + 0.25 * abs(math.sin(now * 6.0 + i * 0.5))
            else:
                amp = 0.12
            bh = max(2, int((2.0 + 13.0 * amp) * scale))
            bx = cx + (i - 4) * int(6 * scale)
            c.create_rectangle(bx - 2, mouth_y - bh, bx + 2, mouth_y + bh, fill=ring_color, outline="")

        # Live Equalizer Waveform Strip along bottom of Hologram Canvas
        eq_y = h - 18
        num_bars = 16
        step = min(14, (w - 40) // num_bars)
        start_x = cx - ((num_bars - 1) * step) // 2
        for i in range(num_bars):
            if self._state == "listening":
                target = max(0.08, self._audio_level * (0.45 + 0.55 * abs(math.sin(now * 12 + i * 0.6))))
            elif self._state == "speaking":
                target = 0.18 + 0.78 * abs(math.sin(now * 14 + i * 0.55))
            elif self._state == "thinking":
                target = 0.15 + 0.35 * abs(math.sin(now * 5 + i * 0.4))
            else:
                target = 0.06 + 0.04 * abs(math.sin(now * 2 + i * 0.3))
            self._eq_levels[i] = self._eq_levels[i] * 0.55 + target * 0.45
            bh = max(2, int(self._eq_levels[i] * 24))
            bx = start_x + i * step
            c.create_rectangle(bx - 3, eq_y - bh, bx + 3, eq_y, fill=ring_color, outline="")

    def _animation_tick(self) -> None:
        if self._closed:
            return
        self._process_events()
        if self._closed:
            return
        now = time.monotonic()
        self._update_telemetry(now)
        self._draw_body_frame(now)
        if not self._closed:
            self.root.after(45, self._animation_tick)

    def _handle_close(self) -> None:
        self._closed = True
        if not self._closing_notified:
            self._closing_notified = True
            try:
                self.on_close()
            except Exception:
                pass
        try:
            self.root.destroy()
        except Exception:
            pass

    def run_mainloop(self) -> None:
        self.root.mainloop()
