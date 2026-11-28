"""Proactive system health monitoring and Windows global hotkey listener for Jarvis."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
import threading
import time
from typing import Callable, Optional

import psutil


WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
VK_J = 0x4A
VK_M = 0x4D


@dataclass
class SystemSample:
    """Point-in-time snapshot of device health metrics."""

    cpu_percent: float
    ram_percent: float
    battery_percent: Optional[float] = None
    power_plugged: Optional[bool] = None


@dataclass
class ProactiveAlert:
    """Alert generated when a system metric crosses a sustained threshold."""

    kind: str  # "battery_low" | "cpu_high" | "ram_high"
    message: str
    value: float


def sample_system_health() -> SystemSample:
    """Read CPU, RAM, and optional battery metrics from psutil."""
    cpu = float(psutil.cpu_percent(interval=None))
    ram = float(psutil.virtual_memory().percent)
    batt_pct: Optional[float] = None
    plugged: Optional[bool] = None
    try:
        batt = psutil.sensors_battery()
        if batt is not None:
            batt_pct = float(batt.percent)
            plugged = bool(batt.power_plugged)
    except Exception:
        pass
    return SystemSample(
        cpu_percent=cpu,
        ram_percent=ram,
        battery_percent=batt_pct,
        power_plugged=plugged,
    )


class ProactiveMonitor:
    """Background monitor that alerts gently on low battery or sustained high CPU/RAM."""

    def __init__(
        self,
        on_alert: Optional[Callable[[ProactiveAlert], None]] = None,
        poll_interval_sec: float = 15.0,
        alert_cooldown_sec: float = 900.0,
        battery_low_threshold: float = 20.0,
        cpu_high_threshold: float = 92.0,
        ram_high_threshold: float = 94.0,
        sustained_samples: int = 3,
        sample_fn: Optional[Callable[[], SystemSample]] = None,
        time_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.on_alert = on_alert
        self.poll_interval_sec = max(1.0, float(poll_interval_sec))
        self.alert_cooldown_sec = max(10.0, float(alert_cooldown_sec))
        self.battery_low_threshold = float(battery_low_threshold)
        self.cpu_high_threshold = float(cpu_high_threshold)
        self.ram_high_threshold = float(ram_high_threshold)
        self.sustained_samples = max(1, int(sustained_samples))
        self._sample_fn = sample_fn or sample_system_health
        self._time_fn = time_fn or time.monotonic

        self._enabled = True
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._cpu_streak = 0
        self._ram_streak = 0
        self._last_alert_at: dict[str, float] = {}

    def is_enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        # Prime psutil cpu_percent baseline without blocking
        try:
            self._sample_fn()
        except Exception:
            pass
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="jarvis-proactive-monitor",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _can_emit(self, kind: str, now: float) -> bool:
        last = self._last_alert_at.get(kind)
        return last is None or (now - last) >= self.alert_cooldown_sec

    def check_once(self) -> list[ProactiveAlert]:
        """Sample metrics once and return any newly triggered alerts."""
        if not self.is_enabled():
            return []

        sample = self._sample_fn()
        now = float(self._time_fn())
        alerts: list[ProactiveAlert] = []

        with self._lock:
            if (
                sample.battery_percent is not None
                and sample.power_plugged is False
                and sample.battery_percent <= self.battery_low_threshold
            ):
                if self._can_emit("battery_low", now):
                    self._last_alert_at["battery_low"] = now
                    alerts.append(
                        ProactiveAlert(
                            kind="battery_low",
                            value=sample.battery_percent,
                            message=(
                                f"Battery is at {sample.battery_percent:.0f}% and unplugged. "
                                "You may want to connect a charger."
                            ),
                        )
                    )

            if sample.cpu_percent >= self.cpu_high_threshold:
                self._cpu_streak += 1
                if self._cpu_streak >= self.sustained_samples and self._can_emit("cpu_high", now):
                    self._last_alert_at["cpu_high"] = now
                    alerts.append(
                        ProactiveAlert(
                            kind="cpu_high",
                            value=sample.cpu_percent,
                            message=(
                                f"Sustained high CPU load detected at {sample.cpu_percent:.0f}%."
                            ),
                        )
                    )
            else:
                self._cpu_streak = 0

            if sample.ram_percent >= self.ram_high_threshold:
                self._ram_streak += 1
                if self._ram_streak >= self.sustained_samples and self._can_emit("ram_high", now):
                    self._last_alert_at["ram_high"] = now
                    alerts.append(
                        ProactiveAlert(
                            kind="ram_high",
                            value=sample.ram_percent,
                            message=(
                                f"Memory usage has reached {sample.ram_percent:.0f}%."
                            ),
                        )
                    )
            else:
                self._ram_streak = 0

        if self.on_alert:
            for alert in alerts:
                try:
                    self.on_alert(alert)
                except Exception:
                    pass
        return alerts

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_sec):
            try:
                self.check_once()
            except Exception:
                pass


class GlobalHotkeyListener:
    """Listens for system-wide Windows hotkeys (default Ctrl+Alt+J) on a clean thread."""

    def __init__(
        self,
        on_summon: Optional[Callable[[], None]] = None,
        on_mini_toggle: Optional[Callable[[], None]] = None,
    ) -> None:
        self.on_summon = on_summon
        self.on_mini_toggle = on_mini_toggle
        self._thread: Optional[threading.Thread] = None
        self._thread_id: Optional[int] = None
        self._ready = threading.Event()
        self._registered_ids: list[int] = []

    @property
    def is_active(self) -> bool:
        return bool(self._registered_ids and self._thread and self._thread.is_alive())

    def start(self) -> bool:
        """Start the hotkey listener; returns True if at least one hotkey registered."""
        if sys.platform != "win32":
            return False
        if self._thread and self._thread.is_alive():
            return bool(self._registered_ids)
        self._ready.clear()
        self._thread = threading.Thread(
            target=self._message_loop,
            daemon=True,
            name="jarvis-global-hotkey",
        )
        self._thread.start()
        self._ready.wait(timeout=1.5)
        return bool(self._registered_ids)

    def stop(self) -> None:
        if sys.platform == "win32" and self._thread_id is not None:
            try:
                ctypes.windll.user32.PostThreadMessageW(int(self._thread_id), WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self._thread_id = None
        self._registered_ids.clear()

    def _message_loop(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = int(kernel32.GetCurrentThreadId())
        self._registered_ids = []

        # ID 1: Ctrl+Alt+J -> Summon / Focus / Listen
        if user32.RegisterHotKey(None, 1, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_J):
            self._registered_ids.append(1)

        # ID 2: Ctrl+Alt+M -> Toggle Mini Orb Mode
        if self.on_mini_toggle and user32.RegisterHotKey(
            None, 2, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_M
        ):
            self._registered_ids.append(2)

        self._ready.set()
        if not self._registered_ids:
            return

        class MSG(ctypes.Structure):
            _fields_ = [
                ("hwnd", ctypes.c_void_p),
                ("message", ctypes.c_uint),
                ("wParam", ctypes.c_size_t),
                ("lParam", ctypes.c_ssize_t),
                ("time", ctypes.c_uint),
                ("pt_x", ctypes.c_long),
                ("pt_y", ctypes.c_long),
            ]

        msg = MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY:
                    hotkey_id = int(msg.wParam)
                    if hotkey_id == 1 and self.on_summon:
                        try:
                            self.on_summon()
                        except Exception:
                            pass
                    elif hotkey_id == 2 and self.on_mini_toggle:
                        try:
                            self.on_mini_toggle()
                        except Exception:
                            pass
        finally:
            for hk_id in list(self._registered_ids):
                try:
                    user32.UnregisterHotKey(None, hk_id)
                except Exception:
                    pass
            self._registered_ids.clear()
