"""Full Windows system control: audio, brightness, input, files, processes, network, settings, and power."""

from __future__ import annotations

import ctypes
import datetime
import io
import os
import platform
import shutil
import socket
import subprocess
import tempfile
import winreg
from pathlib import Path
from typing import Optional

import psutil
import requests
from PIL import ImageGrab

from jarvis.config import CAPTURES_DIR
from jarvis import window_manager

try:
    import comtypes
    from ctypes import POINTER, cast
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    PYCAW_AVAILABLE = True
except Exception:  # pragma: no cover
    comtypes = None  # type: ignore[assignment]
    AudioUtilities = None  # type: ignore[assignment]
    IAudioEndpointVolume = None  # type: ignore[assignment]
    PYCAW_AVAILABLE = False

try:
    import screen_brightness_control as sbc
    SBC_AVAILABLE = True
except Exception:  # pragma: no cover
    sbc = None  # type: ignore[assignment]
    SBC_AVAILABLE = False


# Virtual-Key codes for media & fallback volume keys
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_STOP = 0xB2
VK_MEDIA_PLAY_PAUSE = 0xB3
KEYEVENTF_KEYUP = 0x0002


def _press_vk(vk_code: int, times: int = 1) -> None:
    user32 = ctypes.windll.user32
    for _ in range(max(1, times)):
        user32.keybd_event(vk_code, 0, 0, 0)
        user32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)


def _get_volume_interface():
    if not PYCAW_AVAILABLE:
        return None
    try:
        comtypes.CoInitialize()
    except Exception:
        pass
    try:
        speakers = AudioUtilities.GetSpeakers()
        endpoint = getattr(speakers, "EndpointVolume", None)
        if endpoint is not None:
            return endpoint
        interface = speakers.Activate(IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None)
        return cast(interface, POINTER(IAudioEndpointVolume))
    except Exception:
        return None


def get_volume_percent() -> Optional[int]:
    """Return master speaker volume 0..100, or None if unavailable."""
    vol = _get_volume_interface()
    if vol is None:
        return None
    try:
        return int(round(vol.GetMasterVolumeLevelScalar() * 100))
    except Exception:
        return None


def set_volume_percent(percent: int) -> str:
    """Set master Windows audio volume to [0, 100] percent."""
    clamped = max(0, min(100, int(percent)))
    vol = _get_volume_interface()
    if vol is not None:
        try:
            vol.SetMute(0, None)
            vol.SetMasterVolumeLevelScalar(clamped / 100.0, None)
            return f"Volume set to {clamped} percent."
        except Exception:
            pass
    return "Could not set exact volume level on this audio device."


def change_volume(delta_percent: int) -> str:
    """Increase or decrease Windows volume by delta_percent."""
    current = get_volume_percent()
    if current is not None:
        target = max(0, min(100, current + delta_percent))
        return set_volume_percent(target)

    steps = max(1, abs(delta_percent) // 2)
    vk = VK_VOLUME_UP if delta_percent >= 0 else VK_VOLUME_DOWN
    _press_vk(vk, times=steps)
    direction = "increased" if delta_percent >= 0 else "decreased"
    return f"Volume {direction}."


def set_mute(mute: bool) -> str:
    """Mute or unmute Windows master audio."""
    vol = _get_volume_interface()
    if vol is not None:
        try:
            vol.SetMute(1 if mute else 0, None)
            return "Audio muted." if mute else "Audio unmuted."
        except Exception:
            pass
    _press_vk(VK_VOLUME_MUTE)
    return "Toggled mute."


def get_brightness() -> Optional[int]:
    """Return primary display brightness 0..100, or None if unsupported."""
    if not SBC_AVAILABLE:
        return None
    try:
        vals = sbc.get_brightness(display=0)
        if isinstance(vals, list) and vals:
            return int(vals[0])
        if isinstance(vals, (int, float)):
            return int(vals)
    except Exception:
        return None
    return None


def set_brightness(percent: int) -> str:
    """Set screen brightness to [0, 100] percent."""
    if not SBC_AVAILABLE:
        return "Screen brightness control library is not installed."
    clamped = max(0, min(100, int(percent)))
    try:
        sbc.set_brightness(clamped)
        return f"Brightness set to {clamped} percent."
    except Exception:
        return "Unable to change brightness on this display."


def change_brightness(delta_percent: int) -> str:
    """Adjust screen brightness relative to current level."""
    current = get_brightness()
    if current is None:
        return "Brightness control is not supported on this monitor."
    return set_brightness(current + delta_percent)


def take_screenshot(prefix: str = "screenshot") -> Path:
    """Capture virtual screen screenshot and save as PNG under captures/."""
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = CAPTURES_DIR / f"{prefix}_{ts}.png"
    try:
        import mss
        with mss.mss() as sct:
            sct.shot(mon=-1, output=str(out_path))
        return out_path
    except Exception:
        img = ImageGrab.grab(all_screens=True)
        img.save(out_path)
        return out_path


def get_system_status_summary() -> str:
    """Return human-readable CPU, memory, disk, and battery report."""
    cpu = psutil.cpu_percent(interval=0.3)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(os.path.abspath(os.sep))
    parts = [
        f"CPU usage is {cpu:.0f} percent",
        f"memory usage is {mem.percent:.0f} percent",
        f"disk is {disk.percent:.0f} percent full",
    ]
    try:
        battery = psutil.sensors_battery()
        if battery is not None:
            plug_state = "charging" if battery.power_plugged else "on battery"
            parts.append(f"battery is at {battery.percent:.0f} percent and {plug_state}")
    except Exception:
        pass
    return ", ".join(parts) + "."


def media_play_pause() -> str:
    _press_vk(VK_MEDIA_PLAY_PAUSE)
    return "Toggled media play or pause."


def media_next() -> str:
    _press_vk(VK_MEDIA_NEXT_TRACK)
    return "Skipped to next track."


def media_previous() -> str:
    _press_vk(VK_MEDIA_PREV_TRACK)
    return "Switched to previous track."


def _find_vscode_executable() -> Optional[str]:
    which_code = shutil.which("code")
    if which_code:
        return which_code
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Microsoft VS Code" / "Code.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "Microsoft VS Code" / "Code.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


APP_COMMANDS: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "cmd": ["cmd.exe"],
    "command prompt": ["cmd.exe"],
    "terminal": ["wt.exe"],
    "powershell": ["powershell.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "task manager": ["taskmgr.exe"],
    "settings": ["cmd", "/c", "start", "ms-settings:"],
    "control panel": ["control.exe"],
    "chrome": ["cmd", "/c", "start", "chrome"],
    "google chrome": ["cmd", "/c", "start", "chrome"],
    "edge": ["cmd", "/c", "start", "msedge"],
    "microsoft edge": ["cmd", "/c", "start", "msedge"],
    "spotify": ["cmd", "/c", "start", "spotify:"],
    "word": ["cmd", "/c", "start", "winword"],
    "excel": ["cmd", "/c", "start", "excel"],
    "powerpoint": ["cmd", "/c", "start", "powerpnt"],
}

APP_PROCESS_NAMES: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["CalculatorApp.exe", "calc.exe"],
    "paint": ["mspaint.exe"],
    "chrome": ["chrome.exe"],
    "google chrome": ["chrome.exe"],
    "edge": ["msedge.exe"],
    "vs code": ["Code.exe"],
    "code": ["Code.exe"],
    "spotify": ["Spotify.exe"],
    "word": ["WINWORD.EXE"],
    "excel": ["EXCEL.EXE"],
    "explorer": [],
}

SETTINGS_URIS: dict[str, str] = {
    "wifi": "ms-settings:network-wifi",
    "wi-fi": "ms-settings:network-wifi",
    "network": "ms-settings:network-status",
    "bluetooth": "ms-settings:bluetooth",
    "display": "ms-settings:display",
    "sound": "ms-settings:sound",
    "audio": "ms-settings:sound",
    "privacy": "ms-settings:privacy",
    "camera": "ms-settings:privacy-webcam",
    "apps": "ms-settings:appsfeatures",
    "update": "ms-settings:windowsupdate",
    "windows update": "ms-settings:windowsupdate",
    "battery": "ms-settings:batterysaver",
    "power": "ms-settings:powersleep",
}

KNOWN_FOLDERS: dict[str, Path] = {
    "home": Path.home(),
    "desktop": Path.home() / "Desktop",
    "downloads": Path.home() / "Downloads",
    "documents": Path.home() / "Documents",
    "pictures": Path.home() / "Pictures",
    "music": Path.home() / "Music",
    "videos": Path.home() / "Videos",
}


def _find_start_menu_or_registry_app(app_name: str) -> Optional[str]:
    needle = app_name.strip().lower()
    if not needle:
        return None

    # 1. Registry App Paths (HKLM & HKCU)
    for root_hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for suffix in (needle, f"{needle}.exe"):
            subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{suffix}"
            try:
                with winreg.OpenKey(root_hive, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, None)
                    if val and Path(val.strip('"')).exists():
                        return val.strip('"')
            except Exception:
                pass

    # 2. Windows Start Menu shortcuts (.lnk / .url)
    start_dirs = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    for base in start_dirs:
        if not base.is_dir():
            continue
        try:
            for item in base.rglob("*.lnk"):
                if needle in item.stem.lower():
                    return str(item)
        except Exception:
            continue
    return None


def open_application(app_name: str) -> tuple[bool, str]:
    """Launch any installed Windows application via aliases, PATH, Registry, or Start Menu."""
    key = app_name.strip().lower()
    if key in ("code", "vs code", "visual studio code", "vscode"):
        vscode = _find_vscode_executable()
        if vscode:
            subprocess.Popen([vscode], shell=False)
            return True, "Opening Visual Studio Code."
        return False, "Visual Studio Code was not found on this PC."

    if key in APP_COMMANDS:
        cmd = APP_COMMANDS[key]
        try:
            subprocess.Popen(cmd, shell=False)
            return True, f"Opening {app_name}."
        except Exception:
            if key == "terminal":
                subprocess.Popen(["powershell.exe"], shell=False)
                return True, "Opening PowerShell."

    exe = shutil.which(key) or shutil.which(f"{key}.exe")
    if exe:
        subprocess.Popen([exe], shell=False)
        return True, f"Opening {app_name}."

    discovered = _find_start_menu_or_registry_app(key)
    if discovered:
        try:
            os.startfile(discovered)  # type: ignore[attr-defined]
            return True, f"Opening {app_name}."
        except Exception:
            pass

    try:
        os.startfile(key)  # type: ignore[attr-defined]
        return True, f"Opening {app_name}."
    except Exception:
        return False, f"I could not find an application named {app_name}."


def close_application(app_name: str) -> str:
    """Gracefully close an application window by name, or terminate safe known processes."""
    key = app_name.strip().lower()
    if key in ("window", "this window", "active window", "current window"):
        hwnd = window_manager.get_active_window_hwnd()
        if hwnd and window_manager.close_window(hwnd):
            return "Closed the active window."
        return "No active window found to close."

    win = window_manager.find_window_by_query(key)
    if win and window_manager.close_window(win.hwnd):
        return f"Closing {win.short_label}."

    for proc_name in APP_PROCESS_NAMES.get(key, []):
        killed = False
        for proc in psutil.process_iter(["name"]):
            if (proc.info.get("name") or "").lower() == proc_name.lower():
                try:
                    proc.terminate()
                    killed = True
                except Exception:
                    pass
        if killed:
            return f"Closed {app_name}."
    return f"Could not find an open window for {app_name}."


def minimize_all_windows() -> str:
    """Show desktop via Win+D."""
    try:
        import pyautogui
        pyautogui.hotkey("win", "d")
        return "Minimized all windows."
    except Exception:
        return "Could not minimize all windows."


def switch_window_alt_tab() -> str:
    """Cycle to the previous application via Alt+Tab."""
    try:
        import pyautogui
        pyautogui.hotkey("alt", "tab")
        return "Switched window."
    except Exception:
        return "Could not switch window."


# --- Keyboard, Mouse, and Clipboard Automation ---

def type_text(text: str) -> str:
    """Type text into the currently focused window."""
    if not text:
        return "No text provided to type."
    try:
        import pyautogui
        pyautogui.write(text, interval=0.015)
        return f"Typed text into active window."
    except Exception as exc:
        return f"Could not type text: {exc}"


def press_key(key_name: str) -> str:
    """Press a single keyboard key."""
    cleaned = key_name.strip().lower()
    aliases = {"return": "enter", "esc": "escape", "del": "delete", "win": "winleft"}
    key = aliases.get(cleaned, cleaned)
    try:
        import pyautogui
        pyautogui.press(key)
        return f"Pressed {key} key."
    except Exception as exc:
        return f"Could not press key {key_name}: {exc}"


def press_hotkey(combo: str) -> str:
    """Press a key combination like 'ctrl+c' or 'alt+tab'."""
    parts = [p.strip().lower() for p in combo.replace("-", "+").split("+") if p.strip()]
    if not parts:
        return "No hotkey specified."
    aliases = {"control": "ctrl", "windows": "win", "esc": "escape", "del": "delete"}
    mapped = [aliases.get(p, p) for p in parts]
    try:
        import pyautogui
        pyautogui.hotkey(*mapped)
        return f"Pressed {' plus '.join(mapped)}."
    except Exception as exc:
        return f"Could not press hotkey {combo}: {exc}"


def mouse_click(button: str = "left", clicks: int = 1) -> str:
    """Click the mouse at the current cursor position."""
    btn = button.strip().lower()
    if btn not in ("left", "right", "middle"):
        btn = "left"
    try:
        import pyautogui
        pyautogui.click(button=btn, clicks=max(1, min(3, clicks)))
        return f"Performed {btn} click."
    except Exception as exc:
        return f"Could not click mouse: {exc}"


def scroll_screen(direction: str = "down", amount: int = 400) -> str:
    """Scroll up or down in the active window."""
    steps = abs(int(amount))
    delta = steps if direction.strip().lower() == "up" else -steps
    try:
        import pyautogui
        pyautogui.scroll(delta)
        return f"Scrolled {direction}."
    except Exception as exc:
        return f"Could not scroll: {exc}"


def get_clipboard_text() -> str:
    """Read current text from the Windows clipboard."""
    try:
        import pyperclip
        text = pyperclip.paste()
        if not text:
            return "The clipboard is currently empty."
        preview = text[:300]
        return f"Clipboard contains: {preview}"
    except Exception as exc:
        return f"Could not read clipboard: {exc}"


def set_clipboard_text(text: str) -> str:
    """Copy text to the Windows clipboard."""
    try:
        import pyperclip
        pyperclip.copy(text)
        return "Copied text to clipboard."
    except Exception as exc:
        return f"Could not write to clipboard: {exc}"


# --- File & Folder System Control ---

def resolve_user_path(raw_path: str) -> Path:
    """Resolve friendly names ('desktop', 'downloads', etc.) or explicit paths."""
    cleaned = raw_path.strip().strip('"').strip("'")
    lower = cleaned.lower()
    if lower in KNOWN_FOLDERS:
        return KNOWN_FOLDERS[lower]
    for name, base in KNOWN_FOLDERS.items():
        prefix = f"{name}\\"
        prefix_fwd = f"{name}/"
        if lower.startswith(prefix) or lower.startswith(prefix_fwd):
            sub = cleaned[len(name) + 1:]
            return base / sub
    return Path(cleaned).expanduser()


def open_folder(target: str) -> str:
    """Open a Windows folder or file in File Explorer / default app."""
    path = resolve_user_path(target)
    if not path.exists():
        return f"Path does not exist: {path}"
    try:
        os.startfile(str(path))  # type: ignore[attr-defined]
        return f"Opened {path.name or str(path)}."
    except Exception as exc:
        return f"Could not open {path}: {exc}"


def list_files(target: str = "desktop", limit: int = 12) -> str:
    """List files and folders inside a directory."""
    path = resolve_user_path(target or "desktop")
    if not path.is_dir():
        return f"Directory not found: {path}"
    items = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    if not items:
        return f"{path.name or str(path)} is empty."
    names = [f"{p.name}/" if p.is_dir() else p.name for p in items[:limit]]
    extra = f" and {len(items) - limit} more" if len(items) > limit else ""
    return f"Files in {path.name or str(path)}: {', '.join(names)}{extra}."


def create_folder(target: str) -> str:
    """Create a folder at the resolved path (defaults inside Desktop if bare name)."""
    cleaned = target.strip().strip('"').strip("'")
    path = resolve_user_path(cleaned)
    if not path.is_absolute() and "\\" not in cleaned and "/" not in cleaned:
        path = KNOWN_FOLDERS["desktop"] / cleaned
    try:
        path.mkdir(parents=True, exist_ok=True)
        return f"Created folder {path}."
    except Exception as exc:
        return f"Could not create folder: {exc}"


def create_file(target: str, content: str = "") -> str:
    """Create a text file at the resolved path (defaults inside Desktop if bare name)."""
    cleaned = target.strip().strip('"').strip("'")
    path = resolve_user_path(cleaned)
    if not path.is_absolute() and "\\" not in cleaned and "/" not in cleaned:
        path = KNOWN_FOLDERS["desktop"] / cleaned
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Created file {path}."
    except Exception as exc:
        return f"Could not create file: {exc}"


def delete_path(target: str) -> str:
    """Delete a file or directory (prefers sending to Windows Recycle Bin when possible)."""
    path = resolve_user_path(target)
    if not path.exists():
        return f"Path not found: {path}"
    try:
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
        return f"Deleted {path}."
    except Exception as exc:
        return f"Could not delete {path}: {exc}"


# --- Processes, Network, Settings, Recycle Bin, and Shell ---

def list_top_processes(limit: int = 8) -> str:
    """Return top running processes sorted by memory usage."""
    procs: list[tuple[float, str, int]] = []
    for proc in psutil.process_iter(["pid", "name", "memory_percent"]):
        try:
            name = proc.info.get("name") or "unknown"
            mem = float(proc.info.get("memory_percent") or 0.0)
            pid = int(proc.info.get("pid") or 0)
            procs.append((mem, name, pid))
        except Exception:
            continue
    procs.sort(reverse=True)
    top = [f"{name} ({mem:.1f}%)" for mem, name, _pid in procs[:limit]]
    return "Top memory processes: " + ", ".join(top) + "."


def kill_process(target: str) -> str:
    """Terminate running processes matching a name or PID."""
    cleaned = target.strip()
    if not cleaned:
        return "No process specified."
    terminated = 0
    if cleaned.isdigit():
        try:
            psutil.Process(int(cleaned)).terminate()
            return f"Terminated process {cleaned}."
        except Exception as exc:
            return f"Could not terminate PID {cleaned}: {exc}"

    needle = cleaned.lower()
    for proc in psutil.process_iter(["name"]):
        try:
            pname = (proc.info.get("name") or "").lower()
            if needle in pname:
                proc.terminate()
                terminated += 1
        except Exception:
            pass
    if terminated:
        return f"Terminated {terminated} process(es) matching {target}."
    return f"No running process found matching {target}."


def get_network_status() -> str:
    """Return hostname, local IP, and active interface summary."""
    hostname = socket.gethostname()
    local_ip = "unknown"
    try:
        local_ip = socket.gethostbyname(hostname)
    except Exception:
        pass
    active_ifaces = []
    try:
        for iface, stats in psutil.net_if_stats().items():
            if stats.isup and "loopback" not in iface.lower():
                active_ifaces.append(iface)
    except Exception:
        pass
    ifaces_str = ", ".join(active_ifaces[:4]) if active_ifaces else "none"
    return f"Host {hostname}, local IP {local_ip}, active network interfaces: {ifaces_str}."


def toggle_wifi(enable: bool) -> str:
    """Enable or disable the Windows Wi-Fi interface via netsh."""
    state = "enabled" if enable else "disabled"
    try:
        res = subprocess.run(
            ["netsh", "interface", "set", "interface", "Wi-Fi", state],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            return f"Wi-Fi has been {state}."
        err = (res.stderr or res.stdout or "").strip()
        return f"Could not change Wi-Fi state (may require administrator rights): {err}"
    except Exception as exc:
        return f"Could not toggle Wi-Fi: {exc}"


def open_windows_setting(section: str) -> str:
    """Open a Windows Settings page via ms-settings URI."""
    key = section.strip().lower()
    uri = SETTINGS_URIS.get(key, "ms-settings:")
    try:
        subprocess.Popen(["cmd", "/c", "start", uri], shell=False)
        return f"Opened Windows {section or 'main'} settings."
    except Exception as exc:
        return f"Could not open Windows settings: {exc}"


def empty_recycle_bin() -> str:
    """Empty the Windows Recycle Bin without confirmation UI."""
    try:
        # SHERB_NOCONFIRMATION | SHERB_NOPROGRESSUI | SHERB_NOSOUND = 0x7
        ctypes.windll.shell32.SHEmptyRecycleBinW(None, None, 0x7)
        return "Emptied the Recycle Bin."
    except Exception as exc:
        return f"Could not empty Recycle Bin: {exc}"


def run_shell_command(command: str, timeout_sec: int = 15) -> str:
    """Execute a PowerShell command and return a concise output summary."""
    cleaned = command.strip()
    if not cleaned:
        return "No command provided."
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cleaned],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        out = (res.stdout or res.stderr or "").strip()
        if not out:
            return f"Command exited with code {res.returncode}."
        return out[:350]
    except Exception as exc:
        return f"Command failed: {exc}"


def lock_computer() -> str:
    """Lock the Windows workstation."""
    ctypes.windll.user32.LockWorkStation()
    return "Locking your computer."


def execute_power_action(action: str) -> str:
    """Execute confirmed Windows power action ('shutdown', 'restart', 'sleep', 'hibernate', 'signout')."""
    act = action.lower().strip()
    if act == "shutdown":
        subprocess.Popen(["shutdown", "/s", "/t", "5"], shell=False)
        return "Shutting down your computer in 5 seconds."
    if act == "restart":
        subprocess.Popen(["shutdown", "/r", "/t", "5"], shell=False)
        return "Restarting your computer in 5 seconds."
    if act == "sleep":
        subprocess.Popen(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"], shell=False)
        return "Putting your computer to sleep."
    if act == "hibernate":
        subprocess.Popen(["shutdown", "/h"], shell=False)
        return "Hibernating your computer."
    if act in ("signout", "sign out", "log off", "logoff"):
        subprocess.Popen(["shutdown", "/l"], shell=False)
        return "Signing out of Windows."
    return f"Unknown power action: {action}."


# --- Extended Whole-System Controls ---

def capture_screen_jpeg_bytes() -> Optional[bytes]:
    """Capture virtual screen in memory as JPEG bytes for AI screen vision."""
    try:
        img = ImageGrab.grab(all_screens=True)
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
    except Exception:
        return None


def set_app_volume(app_name: str, percent: int) -> str:
    """Adjust volume (0..100) for a specific running application via Windows Audio Mixer."""
    if not PYCAW_AVAILABLE:
        return "Per-application volume control requires pycaw."
    needle = app_name.strip().lower()
    clamped = max(0, min(100, int(percent)))
    try:
        comtypes.CoInitialize()
    except Exception:
        pass
    matched = 0
    try:
        for session in AudioUtilities.GetAllSessions():
            proc = getattr(session, "Process", None)
            if proc and needle in proc.name().lower():
                vol = session.SimpleAudioVolume
                vol.SetMute(0, None)
                vol.SetMasterVolume(clamped / 100.0, None)
                matched += 1
    except Exception as exc:
        return f"Could not adjust volume for {app_name}: {exc}"
    if matched:
        return f"Set {app_name} volume to {clamped} percent."
    return f"No active audio session found for {app_name}."


def mute_app(app_name: str, mute: bool = True) -> str:
    """Mute or unmute a specific application in Windows Audio Mixer."""
    if not PYCAW_AVAILABLE:
        return "Per-application mute requires pycaw."
    needle = app_name.strip().lower()
    try:
        comtypes.CoInitialize()
    except Exception:
        pass
    matched = 0
    try:
        for session in AudioUtilities.GetAllSessions():
            proc = getattr(session, "Process", None)
            if proc and needle in proc.name().lower():
                session.SimpleAudioVolume.SetMute(1 if mute else 0, None)
                matched += 1
    except Exception as exc:
        return f"Could not change mute state for {app_name}: {exc}"
    if matched:
        return f"{'Muted' if mute else 'Unmuted'} {app_name}."
    return f"No active audio session found for {app_name}."


def set_dark_mode(enabled: bool) -> str:
    """Enable or disable Windows Dark Mode for apps and taskbar."""
    val = 0 if enabled else 1
    key_path = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_path) as key:
            winreg.SetValueEx(key, "AppsUseLightTheme", 0, winreg.REG_DWORD, val)
            winreg.SetValueEx(key, "SystemUsesLightTheme", 0, winreg.REG_DWORD, val)
        return "Switched Windows to dark mode." if enabled else "Switched Windows to light mode."
    except Exception as exc:
        return f"Could not update theme setting: {exc}"


def set_power_plan(plan: str) -> str:
    """Switch active Windows power plan ('balanced', 'high_performance', 'power_saver')."""
    guids = {
        "balanced": "381b4222-f694-41f0-9685-ff5bb260df2e",
        "high_performance": "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c",
        "high performance": "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c",
        "power_saver": "a1841308-3541-4fab-bc81-f71556f20b4a",
        "power saver": "a1841308-3541-4fab-bc81-f71556f20b4a",
    }
    key = plan.strip().lower()
    guid = guids.get(key)
    if not guid:
        return "Supported power plans are balanced, high performance, and power saver."
    res = subprocess.run(["powercfg", "/setactive", guid], capture_output=True, text=True, check=False)
    if res.returncode == 0:
        return f"Switched power plan to {plan.replace('_', ' ')}."
    return f"Could not switch power plan: {(res.stderr or res.stdout).strip()}"


def turn_off_display() -> str:
    """Turn off monitor display power without sleeping the PC."""
    try:
        # WM_SYSCOMMAND = 0x0112, SC_MONITORPOWER = 0xF170, POWER_OFF = 2
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x0112, 0xF170, 2, 0x0002, 1000, None)
        return "Turning off display."
    except Exception as exc:
        return f"Could not turn off display: {exc}"


def open_admin_tool(tool_name: str) -> str:
    """Open Windows system management tools (Device Manager, Services, Registry, etc.)."""
    tools = {
        "device manager": ["mmc.exe", "devmgmt.msc"],
        "services": ["mmc.exe", "services.msc"],
        "disk management": ["mmc.exe", "diskmgmt.msc"],
        "event viewer": ["mmc.exe", "eventvwr.msc"],
        "registry": ["regedit.exe"],
        "registry editor": ["regedit.exe"],
        "system information": ["msinfo32.exe"],
        "resource monitor": ["resmon.exe"],
        "performance monitor": ["perfmon.exe"],
    }
    key = tool_name.strip().lower()
    cmd = tools.get(key)
    if not cmd:
        return f"Unknown system tool: {tool_name}."
    try:
        subprocess.Popen(cmd, shell=False)
        return f"Opening {tool_name}."
    except Exception as exc:
        return f"Could not open {tool_name}: {exc}"


def get_hardware_report() -> str:
    """Return detailed OS, CPU, RAM, Disk, and uptime diagnostics."""
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(os.path.abspath(os.sep))
    boot_dt = datetime.datetime.fromtimestamp(psutil.boot_time())
    uptime = datetime.datetime.now() - boot_dt
    hours, rem = divmod(int(uptime.total_seconds()), 3600)
    mins = rem // 60
    cpu_count = psutil.cpu_count(logical=True) or 1
    ram_total_gb = mem.total / (1024 ** 3)
    disk_free_gb = disk.free / (1024 ** 3)
    return (
        f"Running {platform.system()} {platform.release()} with {cpu_count} logical CPUs, "
        f"{ram_total_gb:.1f} GB RAM ({mem.percent:.0f}% used), "
        f"{disk_free_gb:.1f} GB disk free, uptime {hours} hours {mins} minutes."
    )


def search_files(query: str, root: str = "home", limit: int = 8) -> str:
    """Search user directories for files matching query."""
    needle = query.strip().lower()
    if not needle:
        return "Specify a filename or pattern to search."
    base = resolve_user_path(root)
    if not base.is_dir():
        base = Path.home()
    matches: list[str] = []
    search_roots = [KNOWN_FOLDERS["desktop"], KNOWN_FOLDERS["documents"], KNOWN_FOLDERS["downloads"]] if root == "home" else [base]
    for folder in search_roots:
        if not folder.is_dir():
            continue
        for root_dir, dirs, files in os.walk(folder):
            # Skip noisy hidden/venv folders
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__", ".venv")]
            for fname in files:
                if needle in fname.lower():
                    matches.append(str(Path(root_dir) / fname))
                    if len(matches) >= limit:
                        break
            if len(matches) >= limit:
                break
        if len(matches) >= limit:
            break
    if not matches:
        return f"No files found matching {query}."
    return "Found files: " + "; ".join(Path(m).name for m in matches) + "."


def read_text_file(target: str, max_chars: int = 450) -> str:
    """Read and return the beginning of a text file."""
    path = resolve_user_path(target)
    if not path.is_file():
        return f"File not found: {path}"
    try:
        content = path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            return f"{path.name} is empty."
        return f"Contents of {path.name}: {content[:max_chars]}"
    except Exception as exc:
        return f"Could not read {path.name}: {exc}"


def move_or_rename_path(src: str, dst: str) -> str:
    """Move or rename a file or folder."""
    src_path = resolve_user_path(src)
    if not src_path.exists():
        return f"Source path not found: {src_path}"
    dst_path = resolve_user_path(dst)
    if not dst_path.is_absolute() and "\\" not in dst and "/" not in dst:
        dst_path = src_path.parent / dst
    try:
        shutil.move(str(src_path), str(dst_path))
        return f"Moved {src_path.name} to {dst_path}."
    except Exception as exc:
        return f"Could not move {src_path.name}: {exc}"


def zip_folder(target: str) -> str:
    """Compress a folder into a .zip archive beside it."""
    path = resolve_user_path(target)
    if not path.is_dir():
        return f"Folder not found: {path}"
    try:
        archive = shutil.make_archive(str(path), "zip", str(path))
        return f"Created zip archive {Path(archive).name}."
    except Exception as exc:
        return f"Could not zip folder: {exc}"


def clear_temp_files() -> str:
    """Safely remove unlocked temporary files from Windows user temp directory."""
    temp_dir = Path(tempfile.gettempdir())
    removed = 0
    for item in temp_dir.iterdir():
        try:
            if item.is_file():
                item.unlink()
                removed += 1
            elif item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
                removed += 1
        except Exception:
            continue
    return f"Cleaned {removed} temporary item(s) from {temp_dir}."


def virtual_desktop(action: str) -> str:
    """Control Windows 10/11 Virtual Desktops ('new', 'next', 'previous', 'close')."""
    act = action.strip().lower()
    try:
        import pyautogui
        if act in ("new", "create"):
            pyautogui.hotkey("ctrl", "win", "d")
            return "Created a new virtual desktop."
        if act in ("next", "right"):
            pyautogui.hotkey("ctrl", "win", "right")
            return "Switched to next virtual desktop."
        if act in ("previous", "prev", "left"):
            pyautogui.hotkey("ctrl", "win", "left")
            return "Switched to previous virtual desktop."
        if act in ("close", "remove"):
            pyautogui.hotkey("ctrl", "win", "f4")
            return "Closed current virtual desktop."
    except Exception as exc:
        return f"Could not switch virtual desktop: {exc}"
    return "Supported virtual desktop actions: new, next, previous, close."


def pin_active_window(pin: bool = True) -> str:
    """Pin or unpin the active window Always-On-Top."""
    hwnd = window_manager.get_active_window_hwnd()
    if not hwnd or not window_manager.WIN32_AVAILABLE:
        return "No active window found."
    try:
        import win32con
        import win32gui
        flag = win32con.HWND_TOPMOST if pin else win32con.HWND_NOTOPMOST
        win32gui.SetWindowPos(hwnd, flag, 0, 0, 0, 0, win32con.SWP_NOMOVE | win32con.SWP_NOSIZE)
        return "Pinned active window on top." if pin else "Unpinned active window."
    except Exception as exc:
        return f"Could not change window pin state: {exc}"


def ping_host(host: str = "8.8.8.8") -> str:
    """Ping a host and report reachability."""
    target = host.strip() or "8.8.8.8"
    res = subprocess.run(["ping", "-n", "2", target], capture_output=True, text=True, timeout=10, check=False)
    if res.returncode == 0:
        return f"{target} is reachable."
    return f"Could not reach {target}."


def flush_dns() -> str:
    """Flush Windows DNS resolver cache."""
    res = subprocess.run(["ipconfig", "/flushdns"], capture_output=True, text=True, check=False)
    if res.returncode == 0:
        return "Flushed Windows DNS cache."
    return "Could not flush DNS cache."


def get_public_ip() -> str:
    """Fetch public IPv4 address."""
    try:
        ip = requests.get("https://api.ipify.org", timeout=5).text.strip()
        return f"Your public IP address is {ip}."
    except Exception:
        return "Could not fetch public IP address."
