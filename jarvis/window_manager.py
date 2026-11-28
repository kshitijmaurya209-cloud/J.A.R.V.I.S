"""Windows DPI-aware application window enumeration, positioning, and finger-drag engine."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Optional

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

try:
    import win32api
    import win32con
    import win32gui
    import win32process
    WIN32_AVAILABLE = True
except ImportError:  # pragma: no cover
    win32api = None  # type: ignore[assignment]
    win32con = None  # type: ignore[assignment]
    win32gui = None  # type: ignore[assignment]
    win32process = None  # type: ignore[assignment]
    WIN32_AVAILABLE = False


IGNORED_WINDOW_CLASSES = {
    "Progman",
    "WorkerW",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "Windows.UI.Core.CoreWindow",
    "MultitaskingViewFrame",
    "ForegroundStaging",
    "TaskListThumbnailWnd",
}

IGNORED_WINDOW_TITLES = {
    "",
    "Program Manager",
    "Windows Input Experience",
    "Microsoft Text Input Application",
    "Jarvis Vision HUD",
}


def enable_dpi_awareness() -> None:
    """Make current process per-monitor DPI aware for pixel-exact window coordinates."""
    try:
        user32 = ctypes.windll.user32
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 == -4
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def get_virtual_screen_bounds() -> tuple[int, int, int, int]:
    """Return (left, top, width, height) covering all connected monitors."""
    user32 = ctypes.windll.user32
    left = user32.GetSystemMetrics(76)    # SM_XVIRTUALSCREEN
    top = user32.GetSystemMetrics(77)     # SM_YVIRTUALSCREEN
    width = user32.GetSystemMetrics(78)   # SM_CXVIRTUALSCREEN
    height = user32.GetSystemMetrics(79)  # SM_CYVIRTUALSCREEN
    if width <= 0 or height <= 0:
        width = user32.GetSystemMetrics(0)
        height = user32.GetSystemMetrics(1)
        left, top = 0, 0
    return left, top, width, height


def get_primary_screen_size() -> tuple[int, int]:
    """Return (width, height) of primary monitor."""
    user32 = ctypes.windll.user32
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def get_cursor_pos() -> tuple[int, int]:
    """Return current screen cursor position."""
    if WIN32_AVAILABLE:
        return win32gui.GetCursorPos()
    pt = ctypes.wintypes.POINT()  # type: ignore[attr-defined]
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def set_cursor_pos(x: int, y: int) -> None:
    """Move OS mouse cursor to exact screen pixel coordinates."""
    ctypes.windll.user32.SetCursorPos(int(x), int(y))


def send_mouse_event(flags: int, data: int = 0) -> None:
    """Dispatch low-level mouse event (click, down, up, wheel)."""
    ctypes.windll.user32.mouse_event(flags, 0, 0, data, 0)


def get_monitor_work_area(x: int, y: int) -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) work area for monitor containing (x, y)."""
    if WIN32_AVAILABLE:
        try:
            monitor = win32api.MonitorFromPoint((int(x), int(y)), win32con.MONITOR_DEFAULTTONEAREST)
            info = win32api.GetMonitorInfo(monitor)
            work = info["Work"]
            return int(work[0]), int(work[1]), int(work[2]), int(work[3])
        except Exception:
            pass
    w, h = get_primary_screen_size()
    return 0, 0, w, h


@dataclass
class WindowInfo:
    """Metadata describing a visible top-level application window."""

    hwnd: int
    title: str
    class_name: str
    process_name: str
    rect: tuple[int, int, int, int]

    @property
    def short_label(self) -> str:
        """Compact label suitable for HUD overlays and speech."""
        if len(self.title) > 36:
            return f"{self.title[:33]}..."
        return self.title or self.process_name or f"Window {self.hwnd}"


def _get_process_name(hwnd: int) -> str:
    if not WIN32_AVAILABLE or psutil is None:
        return ""
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        if pid:
            return psutil.Process(pid).name()
    except Exception:
        pass
    return ""


def is_eligible_app_window(
    hwnd: int,
    extra_ignored_titles: Optional[set[str]] = None,
) -> bool:
    """Return True if hwnd is a real visible user application window."""
    if not WIN32_AVAILABLE or not hwnd:
        return False
    if not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd):
        return False
    if win32gui.IsIconic(hwnd):
        return False

    class_name = win32gui.GetClassName(hwnd)
    if class_name in IGNORED_WINDOW_CLASSES:
        return False

    title = win32gui.GetWindowText(hwnd).strip()
    ignored_titles = IGNORED_WINDOW_TITLES | (extra_ignored_titles or set())
    if title in ignored_titles:
        return False

    ex_style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
    if ex_style & win32con.WS_EX_TOOLWINDOW:
        return False

    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    if (right - left) < 80 or (bottom - top) < 60:
        return False

    return True


def list_open_windows(include_minimized: bool = False) -> list[WindowInfo]:
    """Enumerate visible top-level application windows in Z-order."""
    if not WIN32_AVAILABLE:
        return []
    windows: list[WindowInfo] = []

    def _callback(hwnd: int, _extra: object) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        if not include_minimized and win32gui.IsIconic(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd).strip()
        class_name = win32gui.GetClassName(hwnd)
        if class_name in IGNORED_WINDOW_CLASSES or title in IGNORED_WINDOW_TITLES:
            return True
        ex_style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        if ex_style & win32con.WS_EX_TOOLWINDOW:
            return True
        rect = win32gui.GetWindowRect(hwnd)
        if not win32gui.IsIconic(hwnd) and ((rect[2] - rect[0]) < 80 or (rect[3] - rect[1]) < 60):
            return True
        windows.append(
            WindowInfo(
                hwnd=hwnd,
                title=title,
                class_name=class_name,
                process_name=_get_process_name(hwnd),
                rect=rect,
            )
        )
        return True

    win32gui.EnumWindows(_callback, None)
    return windows


def get_window_at_point(
    x: int,
    y: int,
    extra_ignored_titles: Optional[set[str]] = None,
) -> Optional[WindowInfo]:
    """Find the top-level application window located underneath screen point (x, y)."""
    if not WIN32_AVAILABLE:
        return None
    try:
        raw_hwnd = win32gui.WindowFromPoint((int(x), int(y)))
        if not raw_hwnd:
            return None
        root_hwnd = win32gui.GetAncestor(raw_hwnd, win32con.GA_ROOT) or raw_hwnd
        if is_eligible_app_window(root_hwnd, extra_ignored_titles=extra_ignored_titles):
            return WindowInfo(
                hwnd=root_hwnd,
                title=win32gui.GetWindowText(root_hwnd).strip(),
                class_name=win32gui.GetClassName(root_hwnd),
                process_name=_get_process_name(root_hwnd),
                rect=win32gui.GetWindowRect(root_hwnd),
            )
    except Exception:
        pass

    # Fallback: scan top-down Z-order for first eligible window whose rect contains (x, y)
    ignored = IGNORED_WINDOW_TITLES | (extra_ignored_titles or set())
    for win in list_open_windows(include_minimized=False):
        if win.title in ignored:
            continue
        l, t, r, b = win.rect
        if l <= x <= r and t <= y <= b:
            return win
    return None


def bring_window_to_front(hwnd: int) -> None:
    """Restore if minimized and safely bring window to the top of Z-order."""
    if not WIN32_AVAILABLE or not hwnd:
        return
    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        win32gui.SetWindowPos(
            hwnd,
            win32con.HWND_TOP,
            0,
            0,
            0,
            0,
            win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW,
        )
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            pass
    except Exception:
        pass


def find_window_by_query(query: str) -> Optional[WindowInfo]:
    """Find first open window matching query against title or process name."""
    cleaned = query.strip().lower()
    if not cleaned:
        return None
    windows = list_open_windows(include_minimized=True)
    for win in windows:
        if cleaned in win.title.lower() or cleaned in win.process_name.lower():
            return win
    return None


def focus_window(query: str) -> Optional[WindowInfo]:
    """Focus the first open window matching query."""
    win = find_window_by_query(query)
    if win:
        bring_window_to_front(win.hwnd)
    return win


def snap_window(hwnd: int, target: str, cursor_x: int = 0, cursor_y: int = 0) -> bool:
    """Snap a window to 'left', 'right', 'maximize', or 'center' on its monitor."""
    if not WIN32_AVAILABLE or not hwnd or not win32gui.IsWindow(hwnd):
        return False
    try:
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        ref_x = cursor_x if (cursor_x or cursor_y) else (left + right) // 2
        ref_y = cursor_y if (cursor_x or cursor_y) else (top + bottom) // 2
        wl, wt, wr, wb = get_monitor_work_area(ref_x, ref_y)
        work_w = wr - wl
        work_h = wb - wt

        if target == "maximize":
            win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
            return True

        if win32gui.IsZoomed(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

        if target == "left":
            win32gui.MoveWindow(hwnd, wl, wt, work_w // 2, work_h, True)
            return True
        if target == "right":
            win32gui.MoveWindow(hwnd, wl + work_w // 2, wt, work_w - (work_w // 2), work_h, True)
            return True
        if target == "center":
            w = min(int(work_w * 0.72), max(600, right - left))
            h = min(int(work_h * 0.78), max(450, bottom - top))
            cx = wl + (work_w - w) // 2
            cy = wt + (work_h - h) // 2
            win32gui.MoveWindow(hwnd, cx, cy, w, h, True)
            return True
    except Exception:
        return False
    return False


def get_active_window_hwnd() -> int:
    """Return HWND of current foreground window."""
    if not WIN32_AVAILABLE:
        return 0
    return int(win32gui.GetForegroundWindow() or 0)


def minimize_active_window() -> bool:
    hwnd = get_active_window_hwnd()
    if hwnd and WIN32_AVAILABLE:
        try:
            win32gui.ShowWindow(hwnd, win32con.SW_MINIMIZE)
            return True
        except Exception:
            return False
    return False


def maximize_active_window() -> bool:
    hwnd = get_active_window_hwnd()
    if hwnd and WIN32_AVAILABLE:
        try:
            win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
            return True
        except Exception:
            return False
    return False


def restore_active_window() -> bool:
    hwnd = get_active_window_hwnd()
    if hwnd and WIN32_AVAILABLE:
        try:
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            return True
        except Exception:
            return False
    return False


def close_window(hwnd: int) -> bool:
    if hwnd and WIN32_AVAILABLE and win32gui.IsWindow(hwnd):
        try:
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
            return True
        except Exception:
            return False
    return False


class WindowDragSession:
    """Manages smooth real-time finger-tracking drag of any Windows application window."""

    def __init__(self, edge_snap_px: int = 18) -> None:
        self.edge_snap_px = edge_snap_px
        self.active_window: Optional[WindowInfo] = None
        self.grab_offset_x: int = 0
        self.grab_offset_y: int = 0
        self.window_width: int = 0
        self.window_height: int = 0
        self.pending_snap: Optional[str] = None
        self._last_pos: Optional[tuple[int, int]] = None

    @property
    def is_dragging(self) -> bool:
        return self.active_window is not None

    def begin_drag(self, cursor_x: int, cursor_y: int) -> Optional[WindowInfo]:
        """Grab the application window beneath (cursor_x, cursor_y)."""
        if not WIN32_AVAILABLE:
            return None
        win = get_window_at_point(cursor_x, cursor_y)
        if not win:
            return None

        hwnd = win.hwnd
        try:
            bring_window_to_front(hwnd)

            # If maximized, restore to normal bounds anchored cleanly under the cursor
            if win32gui.IsZoomed(hwnd):
                norm_w, norm_h = 900, 620
                try:
                    placement = win32gui.GetWindowPlacement(hwnd)
                    rc = placement[4]
                    if (rc[2] - rc[0]) >= 240 and (rc[3] - rc[1]) >= 180:
                        norm_w = rc[2] - rc[0]
                        norm_h = rc[3] - rc[1]
                except Exception:
                    pass
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
                new_left = int(cursor_x - norm_w // 2)
                new_top = int(cursor_y - min(44, norm_h // 6))
                win32gui.SetWindowPos(
                    hwnd,
                    win32con.HWND_TOP,
                    new_left,
                    new_top,
                    norm_w,
                    norm_h,
                    win32con.SWP_NOACTIVATE,
                )
                l, t, r, b = new_left, new_top, new_left + norm_w, new_top + norm_h
            else:
                l, t, r, b = win32gui.GetWindowRect(hwnd)
        except Exception:
            self.cancel()
            return None

        self.active_window = WindowInfo(
            hwnd=hwnd,
            title=win.title,
            class_name=win.class_name,
            process_name=win.process_name,
            rect=(l, t, r, b),
        )
        self.window_width = r - l
        self.window_height = b - t
        self.grab_offset_x = int(cursor_x - l)
        self.grab_offset_y = int(cursor_y - t)
        self.pending_snap = None
        self._last_pos = (l, t)
        return self.active_window

    def update_drag(self, cursor_x: int, cursor_y: int) -> Optional[str]:
        """Move the grabbed window smoothly with the user's finger; returns edge snap hint."""
        if not self.active_window or not WIN32_AVAILABLE:
            return None
        hwnd = self.active_window.hwnd
        if not win32gui.IsWindow(hwnd):
            self.cancel()
            return None

        vx, vy, vw, vh = get_virtual_screen_bounds()
        new_x = int(cursor_x - self.grab_offset_x)
        new_y = int(cursor_y - self.grab_offset_y)

        # Keep at least part of the window reachable inside the virtual screen
        min_x = vx - max(0, self.window_width - 120)
        max_x = vx + vw - 120
        min_y = vy
        max_y = vy + vh - 60
        new_x = max(min_x, min(max_x, new_x))
        new_y = max(min_y, min(max_y, new_y))

        if self._last_pos != (new_x, new_y):
            try:
                swp_async = getattr(win32con, "SWP_ASYNCWINDOWPOS", 0x4000)
                win32gui.SetWindowPos(
                    hwnd,
                    0,
                    new_x,
                    new_y,
                    0,
                    0,
                    win32con.SWP_NOSIZE | win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE | swp_async,
                )
                self._last_pos = (new_x, new_y)
            except Exception:
                self.cancel()
                return None

        # Check monitor edges for optional Aero snap
        wl, wt, wr, _wb = get_monitor_work_area(cursor_x, cursor_y)
        if cursor_x <= wl + self.edge_snap_px:
            self.pending_snap = "left"
        elif cursor_x >= wr - self.edge_snap_px:
            self.pending_snap = "right"
        elif cursor_y <= wt + self.edge_snap_px:
            self.pending_snap = "maximize"
        else:
            self.pending_snap = None
        return self.pending_snap

    def end_drag(self, cursor_x: int, cursor_y: int) -> Optional[str]:
        """Drop the grabbed window and apply Aero edge snap if cursor is at a screen edge."""
        if not self.active_window:
            return None
        hwnd = self.active_window.hwnd
        snap_applied = None
        if self.pending_snap:
            if snap_window(hwnd, self.pending_snap, cursor_x=cursor_x, cursor_y=cursor_y):
                snap_applied = self.pending_snap
        self.cancel()
        return snap_applied

    def cancel(self) -> None:
        self.active_window = None
        self.pending_snap = None
        self._last_pos = None


def get_foreground_eligible_window() -> Optional[WindowInfo]:
    """Return the active foreground window if it is an eligible movable/resizable app."""
    if not WIN32_AVAILABLE:
        return None
    try:
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd:
            return None
        root_hwnd = win32gui.GetAncestor(hwnd, win32con.GA_ROOT) or hwnd
        if not is_eligible_app_window(root_hwnd):
            return None
        return WindowInfo(
            hwnd=root_hwnd,
            title=win32gui.GetWindowText(root_hwnd).strip(),
            class_name=win32gui.GetClassName(root_hwnd),
            process_name=_get_process_name(root_hwnd),
            rect=win32gui.GetWindowRect(root_hwnd),
        )
    except Exception:
        return None


def resize_window_by_scale(
    hwnd: int,
    scale: float,
    base_rect: tuple[int, int, int, int],
    min_width: int = 360,
    min_height: int = 240,
) -> bool:
    """Resize a window smoothly around its center given a base rect and scale multiplier."""
    if not WIN32_AVAILABLE or not hwnd:
        return False
    try:
        if win32gui.IsZoomed(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        l, t, r, b = base_rect
        base_w = max(min_width, r - l)
        base_h = max(min_height, b - t)
        cx = (l + r) * 0.5
        cy = (t + b) * 0.5

        wl, wt, wr, wb = get_monitor_work_area(int(cx), int(cy))
        max_w = max(min_width, wr - wl)
        max_h = max(min_height, wb - wt)

        clamped_scale = max(0.5, min(2.2, float(scale)))
        new_w = max(min_width, min(max_w, int(round(base_w * clamped_scale))))
        new_h = max(min_height, min(max_h, int(round(base_h * clamped_scale))))
        new_x = max(wl, min(wr - new_w, int(round(cx - new_w * 0.5))))
        new_y = max(wt, min(wb - new_h, int(round(cy - new_h * 0.5))))

        swp_async = getattr(win32con, "SWP_ASYNCWINDOWPOS", 0x4000)
        win32gui.SetWindowPos(
            hwnd,
            0,
            new_x,
            new_y,
            new_w,
            new_h,
            win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE | swp_async,
        )
        return True
    except Exception:
        return False
