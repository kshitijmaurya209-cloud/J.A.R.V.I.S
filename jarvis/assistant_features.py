"""High-grade assistant capabilities: persistent memory, notes, tasks, timers, weather, briefing, and math."""

from __future__ import annotations

import ast
import datetime
import json
import operator
import re
import secrets
import string
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from bs4 import BeautifulSoup
import requests

from jarvis.config import PROJECT_ROOT


DATA_DIR = PROJECT_ROOT / "data"
MEMORY_FILE = DATA_DIR / "memory.json"
NOTES_TASKS_FILE = DATA_DIR / "notes_tasks.json"
ROUTINES_FILE = DATA_DIR / "routines.json"
SCHEDULES_FILE = DATA_DIR / "schedules.json"


_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> str:
    """Safely evaluate arithmetic expressions without eval()."""
    cleaned = expression.strip().lower()
    cleaned = cleaned.replace("plus", "+").replace("minus", "-")
    cleaned = cleaned.replace("times", "*").replace("multiplied by", "*").replace("x", "*")
    cleaned = cleaned.replace("divided by", "/").replace("over", "/")
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", r"(\1/100)*\2", cleaned)
    cleaned = re.sub(r"[^0-9+\-*/().%\s]", "", cleaned).strip()
    if not cleaned:
        return "Could not parse a mathematical expression."

    def _eval_node(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large.")
            return _SAFE_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            return _SAFE_UNARY_OPS[type(node.op)](_eval_node(node.operand))
        raise ValueError("Unsupported expression")

    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_node(tree.body)
        if abs(val - round(val)) < 1e-9:
            return f"The answer is {int(round(val))}."
        return f"The answer is {val:.4f}".rstrip("0").rstrip(".") + "."
    except Exception:
        return "I could not calculate that expression."


def generate_password(length: int = 16) -> str:
    """Generate a cryptographically random strong password."""
    length = max(8, min(64, int(length)))
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*()-_=+"
    pwd = "".join(secrets.choice(alphabet) for _ in range(length))
    return pwd


def parse_duration_seconds(text: str) -> Optional[int]:
    """Parse phrases like '5 minutes', '1 hour 20 min', '45 seconds' into total seconds."""
    lower = text.lower()
    total = 0
    matched = False
    for num_str, unit in re.findall(r"(\d+)\s*(hours?|hrs?|hr|minutes?|mins?|min|seconds?|secs?|sec)\b", lower):
        num = int(num_str)
        matched = True
        if unit.startswith(("h",)):
            total += num * 3600
        elif unit.startswith(("m",)):
            total += num * 60
        else:
            total += num
    if matched and total > 0:
        return total
    return None


@dataclass
class ActiveTimer:
    timer_id: int
    label: str
    fire_at: float
    duration_sec: int


class AssistantMemory:
    """Persistent user facts, notes, tasks, and custom routines."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.memory_file = data_dir / "memory.json"
        self.notes_tasks_file = data_dir / "notes_tasks.json"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _read_json(self, path: Path, default):
        if not path.is_file():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _write_json(self, path: Path, data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # --- Long-term Facts ---
    def remember(self, fact: str) -> str:
        cleaned = fact.strip()
        if not cleaned:
            return "Tell me what you want me to remember."
        with self._lock:
            facts: list[str] = self._read_json(self.memory_file, [])
            if cleaned not in facts:
                facts.append(cleaned)
                self._write_json(self.memory_file, facts[-100:])
        return f"Got it. I will remember that: {cleaned}."

    def get_facts(self) -> list[str]:
        with self._lock:
            return list(self._read_json(self.memory_file, []))

    def recall_summary(self) -> str:
        facts = self.get_facts()
        if not facts:
            return "I do not have any saved personal memories yet."
        return "Here is what I remember: " + "; ".join(facts[-8:]) + "."

    def forget(self, keyword: str) -> str:
        needle = keyword.strip().lower()
        with self._lock:
            facts: list[str] = self._read_json(self.memory_file, [])
            if needle in ("everything", "all", "all memories"):
                self._write_json(self.memory_file, [])
                return "Cleared all saved memories."
            kept = [f for f in facts if needle not in f.lower()]
            removed = len(facts) - len(kept)
            self._write_json(self.memory_file, kept)
        if removed:
            return f"Forgot {removed} memory item(s) matching {keyword}."
        return f"No saved memory matched {keyword}."

    # --- Notes & To-Do Tasks ---
    def _load_nt(self) -> dict:
        data = self._read_json(self.notes_tasks_file, {"notes": [], "tasks": []})
        if not isinstance(data, dict):
            return {"notes": [], "tasks": []}
        data.setdefault("notes", [])
        data.setdefault("tasks", [])
        return data

    def add_note(self, text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return "What would you like me to note down?"
        with self._lock:
            data = self._load_nt()
            ts = datetime.datetime.now().strftime("%b %d %I:%M %p")
            data["notes"].append({"text": cleaned, "created": ts})
            self._write_json(self.notes_tasks_file, data)
        return f"Saved note: {cleaned}."

    def list_notes(self) -> str:
        with self._lock:
            notes = self._load_nt()["notes"]
        if not notes:
            return "You have no saved notes."
        items = [f"{i + 1}. {n['text']}" for i, n in enumerate(notes[-6:])]
        return "Your notes: " + " | ".join(items)

    def clear_notes(self) -> str:
        with self._lock:
            data = self._load_nt()
            data["notes"] = []
            self._write_json(self.notes_tasks_file, data)
        return "Cleared all notes."

    def add_task(self, text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return "Tell me the task to add."
        with self._lock:
            data = self._load_nt()
            data["tasks"].append({"text": cleaned, "done": False})
            self._write_json(self.notes_tasks_file, data)
        return f"Added to-do task: {cleaned}."

    def list_tasks(self) -> str:
        with self._lock:
            tasks = self._load_nt()["tasks"]
        pending = [(i + 1, t["text"]) for i, t in enumerate(tasks) if not t.get("done")]
        if not pending:
            return "You have no pending tasks."
        return "Pending tasks: " + "; ".join(f"{idx}: {txt}" for idx, txt in pending[:8]) + "."

    def complete_task(self, index_1based: int) -> str:
        with self._lock:
            data = self._load_nt()
            tasks = data["tasks"]
            idx = index_1based - 1
            if 0 <= idx < len(tasks):
                tasks[idx]["done"] = True
                self._write_json(self.notes_tasks_file, data)
                return f"Marked task {index_1based} complete: {tasks[idx]['text']}."
        return f"Could not find task number {index_1based}."

    def clear_tasks(self) -> str:
        with self._lock:
            data = self._load_nt()
            data["tasks"] = []
            self._write_json(self.notes_tasks_file, data)
        return "Cleared all tasks."


class TimerScheduler:
    """Background daemon scheduler for spoken & GUI-notified timers/reminders."""

    def __init__(self, on_trigger: Callable[[str], None]) -> None:
        self.on_trigger = on_trigger
        self._lock = threading.RLock()
        self._timers: list[ActiveTimer] = []
        self._next_id = 1
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="JarvisTimers")
        self._thread.start()

    def add_timer(self, seconds: int, label: str = "Timer") -> str:
        secs = max(1, int(seconds))
        with self._lock:
            t = ActiveTimer(
                timer_id=self._next_id,
                label=label.strip() or "Timer",
                fire_at=time.monotonic() + secs,
                duration_sec=secs,
            )
            self._next_id += 1
            self._timers.append(t)
        mins, rem = divmod(secs, 60)
        hrs, mins = divmod(mins, 60)
        parts = []
        if hrs:
            parts.append(f"{hrs} hour{'s' if hrs != 1 else ''}")
        if mins:
            parts.append(f"{mins} minute{'s' if mins != 1 else ''}")
        if rem:
            parts.append(f"{rem} second{'s' if rem != 1 else ''}")
        dur_str = " ".join(parts)
        return f"Set {t.label} for {dur_str}."

    def list_timers(self) -> str:
        now = time.monotonic()
        with self._lock:
            active = [t for t in self._timers if t.fire_at > now]
        if not active:
            return "No active timers."
        desc = []
        for t in active:
            rem = max(0, int(round(t.fire_at - now)))
            desc.append(f"{t.label} ({rem}s left)")
        return "Active timers: " + ", ".join(desc) + "."

    def active_count(self) -> int:
        now = time.monotonic()
        with self._lock:
            return sum(1 for t in self._timers if t.fire_at > now)

    def get_timers_snapshot(self) -> list[dict]:
        """Return active timers as structured dicts for UI display."""
        now = time.monotonic()
        with self._lock:
            return [
                {
                    "id": t.timer_id,
                    "label": t.label,
                    "remaining_sec": max(0, int(round(t.fire_at - now))),
                    "duration_sec": t.duration_sec,
                }
                for t in self._timers
                if t.fire_at > now
            ]

    def cancel_all(self) -> str:
        with self._lock:
            count = len(self._timers)
            self._timers.clear()
        return f"Cancelled {count} timer(s)." if count else "No timers to cancel."

    def _loop(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            fired: list[ActiveTimer] = []
            with self._lock:
                remaining: list[ActiveTimer] = []
                for t in self._timers:
                    if t.fire_at <= now:
                        fired.append(t)
                    else:
                        remaining.append(t)
                self._timers = remaining

            for t in fired:
                try:
                    self.on_trigger(f"Reminder: {t.label} is complete!")
                except Exception:
                    pass
            time.sleep(0.4)

    def shutdown(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.5)


def get_live_weather(city: str = "") -> str:
    """Fetch concise current weather via wttr.in without requiring an API key."""
    loc = city.strip().replace(" ", "+")
    url = f"https://wttr.in/{loc}?format=j1"
    try:
        resp = requests.get(url, timeout=6, headers={"User-Agent": "JarvisAI/2.0"})
        resp.raise_for_status()
        data = resp.json()
        current = data["current_condition"][0]
        area = data.get("nearest_area", [{}])[0]
        area_name = area.get("areaName", [{}])[0].get("value", city or "your area")
        temp_c = current.get("temp_C", "?")
        feels = current.get("FeelsLikeC", "?")
        desc = current.get("weatherDesc", [{}])[0].get("value", "clear")
        humidity = current.get("humidity", "?")
        return f"Weather in {area_name}: {desc}, {temp_c} degrees Celsius (feels like {feels}), humidity {humidity} percent."
    except Exception:
        return "I could not reach the weather service right now."


def build_daily_briefing(
    memory: AssistantMemory,
    timers: TimerScheduler,
    system_status_fn: Callable[[], str],
    city: str = "",
) -> str:
    """Assemble a concise morning/daily briefing."""
    now = datetime.datetime.now()
    time_str = now.strftime("%A, %B %d, %I:%M %p")
    weather = get_live_weather(city)
    sys_info = system_status_fn()
    tasks = memory.list_tasks()
    timer_info = timers.list_timers()
    return f"Daily briefing for {time_str}. {weather} System status: {sys_info} {tasks} {timer_info}"


def fetch_webpage_text(url: str, max_chars: int = 8000, timeout: float = 8.0) -> tuple[bool, str, str]:
    """Fetch a webpage and extract clean readable text using BeautifulSoup.

    Returns (ok, page_title, text_or_error).
    """
    target = (url or "").strip()
    if not target:
        return False, "", "Please provide a URL."
    if not target.startswith(("http://", "https://")):
        target = "https://" + target

    try:
        resp = requests.get(
            target,
            timeout=timeout,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "JarvisAI/3.0"
                )
            },
        )
        resp.raise_for_status()
    except Exception as exc:
        return False, "", f"Failed to fetch {target}: {exc}"

    soup = BeautifulSoup(resp.text, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
        tag.decompose()

    raw_text = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw_text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "..."
    if not cleaned:
        return False, title, f"No readable text found at {target}."
    return True, title or target, cleaned


DEFAULT_ROUTINES: dict[str, list[str]] = {
    "morning": ["daily briefing", "list tasks", "open chrome"],
    "work": ["volume 35", "brightness 75", "open vs code", "list tasks"],
    "focus": ["volume 15", "brightness 65", "dark mode on"],
    "gaming": ["volume 80", "brightness 95", "list processes"],
    "chill": ["volume 45", "brightness 55", "open youtube"],
}


class RoutineStore:
    """Stores built-in and custom user multi-step command routines in JSON."""

    def __init__(self, routines_file: Path = ROUTINES_FILE) -> None:
        self.routines_file = Path(routines_file)
        self._lock = threading.RLock()

    def _load_custom(self) -> dict[str, list[str]]:
        if not self.routines_file.exists():
            return {}
        try:
            data = json.loads(self.routines_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                out: dict[str, list[str]] = {}
                for k, v in data.items():
                    if isinstance(k, str) and isinstance(v, list):
                        steps = [str(s).strip() for s in v if str(s).strip()]
                        if steps:
                            out[k.strip().lower()] = steps
                return out
        except Exception:
            pass
        return {}

    def _save_custom(self, custom: dict[str, list[str]]) -> None:
        self.routines_file.parent.mkdir(parents=True, exist_ok=True)
        self.routines_file.write_text(json.dumps(custom, indent=2), encoding="utf-8")

    def list_routines(self) -> dict[str, list[str]]:
        with self._lock:
            merged = {k: list(v) for k, v in DEFAULT_ROUTINES.items()}
            merged.update(self._load_custom())
            return merged

    def get_routine(self, name: str) -> Optional[list[str]]:
        key = re.sub(r"\s+", " ", name.strip().lower())
        if not key:
            return None
        routines = self.list_routines()
        if key in routines:
            return routines[key]
        # Strip trailing "mode" / "routine"
        trimmed = re.sub(r"\b(mode|routine)\b", "", key).strip()
        return routines.get(trimmed)

    def save_routine(self, name: str, steps: list[str]) -> str:
        clean_name = re.sub(r"\s+", " ", name.strip().lower())
        clean_steps = [s.strip() for s in steps if s and s.strip()]
        if not clean_name:
            return "Please provide a routine name."
        if not clean_steps:
            return "Please provide at least one command step for the routine."
        with self._lock:
            custom = self._load_custom()
            custom[clean_name] = clean_steps
            self._save_custom(custom)
        return f"Saved routine '{clean_name}' with {len(clean_steps)} steps."

    def delete_routine(self, name: str) -> str:
        clean_name = re.sub(r"\s+", " ", name.strip().lower())
        with self._lock:
            custom = self._load_custom()
            if clean_name in custom:
                del custom[clean_name]
                self._save_custom(custom)
                return f"Deleted custom routine '{clean_name}'."
        return f"No custom routine named '{clean_name}'."

    def describe_routines(self) -> str:
        routines = self.list_routines()
        parts = [f"{name} ({len(steps)} steps)" for name, steps in sorted(routines.items())]
        return "Available routines: " + ", ".join(parts) + "."


class ScheduleManager:
    """Persistent recurring reminder & automation scheduler stored in data/schedules.json."""

    def __init__(
        self,
        on_trigger: Callable[[str, bool], None],
        schedules_file: Path = SCHEDULES_FILE,
        start_thread: bool = True,
    ) -> None:
        self.on_trigger = on_trigger
        self.schedules_file = Path(schedules_file)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if start_thread:
            self._thread = threading.Thread(
                target=self._loop,
                daemon=True,
                name="JarvisSchedules",
            )
            self._thread.start()

    def _load(self) -> list[dict]:
        if not self.schedules_file.exists():
            return []
        try:
            data = json.loads(self.schedules_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
        except Exception:
            pass
        return []

    def _save(self, items: list[dict]) -> None:
        self.schedules_file.parent.mkdir(parents=True, exist_ok=True)
        self.schedules_file.write_text(json.dumps(items, indent=2), encoding="utf-8")

    def _next_id(self, items: list[dict]) -> int:
        return max((int(item.get("id", 0)) for item in items), default=0) + 1

    def add_interval(
        self,
        interval_seconds: int,
        message: str,
        is_command: bool = False,
        now_epoch: Optional[float] = None,
    ) -> str:
        secs = max(5, int(interval_seconds))
        label = message.strip()
        if not label:
            return "Please specify what to remind or run."
        base_now = time.time() if now_epoch is None else float(now_epoch)
        with self._lock:
            items = self._load()
            sched_id = self._next_id(items)
            items.append(
                {
                    "id": sched_id,
                    "kind": "interval",
                    "interval_sec": secs,
                    "next_run_epoch": base_now + secs,
                    "message": label,
                    "is_command": bool(is_command),
                    "enabled": True,
                }
            )
            self._save(items)
        if secs % 3600 == 0:
            human = f"every {secs // 3600} hour(s)"
        elif secs % 60 == 0:
            human = f"every {secs // 60} minute(s)"
        else:
            human = f"every {secs} second(s)"
        return f"Scheduled recurring {'command' if is_command else 'reminder'} #{sched_id} ({human}): {label}."

    def add_daily(self, time_hhmm: str, message: str, is_command: bool = False) -> str:
        m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", time_hhmm or "")
        if not m:
            return "Please specify daily time in HH:MM format, such as 09:00 or 18:30."
        hh, mm = int(m.group(1)), int(m.group(2))
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            return "Time must be between 00:00 and 23:59."
        norm_time = f"{hh:02d}:{mm:02d}"
        label = message.strip()
        if not label:
            return "Please specify what to remind or run daily."
        with self._lock:
            items = self._load()
            sched_id = self._next_id(items)
            items.append(
                {
                    "id": sched_id,
                    "kind": "daily",
                    "daily_time": norm_time,
                    "last_run_date": "",
                    "message": label,
                    "is_command": bool(is_command),
                    "enabled": True,
                }
            )
            self._save(items)
        return f"Scheduled daily {'command' if is_command else 'reminder'} #{sched_id} at {norm_time}: {label}."

    def remove_schedule(self, schedule_id: int) -> str:
        with self._lock:
            items = self._load()
            kept = [item for item in items if int(item.get("id", -1)) != int(schedule_id)]
            if len(kept) == len(items):
                return f"Schedule #{schedule_id} was not found."
            self._save(kept)
        return f"Removed schedule #{schedule_id}."

    def clear_schedules(self) -> str:
        with self._lock:
            self._save([])
        return "Cleared all recurring schedules."

    def get_schedules(self) -> list[dict]:
        with self._lock:
            return self._load()

    def list_schedules(self) -> str:
        items = self.get_schedules()
        if not items:
            return "No recurring schedules configured."
        parts = []
        for item in items:
            sid = item.get("id", "?")
            msg = item.get("message", "")
            if item.get("kind") == "daily":
                when = f"daily at {item.get('daily_time', '00:00')}"
            else:
                secs = int(item.get("interval_sec", 60))
                when = f"every {secs // 60}m" if secs >= 60 and secs % 60 == 0 else f"every {secs}s"
            parts.append(f"#{sid} ({when}): {msg}")
        return "Recurring schedules: " + "; ".join(parts) + "."

    def tick_once(
        self,
        now_dt: Optional[datetime.datetime] = None,
        now_epoch: Optional[float] = None,
    ) -> list[dict]:
        dt = now_dt or datetime.datetime.now()
        epoch = time.time() if now_epoch is None else float(now_epoch)
        today_str = dt.strftime("%Y-%m-%d")
        now_hhmm = dt.strftime("%H:%M")
        due: list[dict] = []

        with self._lock:
            items = self._load()
            changed = False
            for item in items:
                if not item.get("enabled", True):
                    continue
                kind = item.get("kind")
                if kind == "interval":
                    next_ep = float(item.get("next_run_epoch", 0.0))
                    interval_sec = max(5, int(item.get("interval_sec", 60)))
                    if epoch >= next_ep:
                        due.append(dict(item))
                        # Advance cleanly past epoch to avoid burst catching-up after sleep
                        item["next_run_epoch"] = epoch + interval_sec
                        changed = True
                elif kind == "daily":
                    target_hhmm = str(item.get("daily_time", ""))
                    last_date = str(item.get("last_run_date", ""))
                    if target_hhmm and last_date != today_str and now_hhmm >= target_hhmm:
                        due.append(dict(item))
                        item["last_run_date"] = today_str
                        changed = True
            if changed:
                self._save(items)

        for item in due:
            try:
                self.on_trigger(
                    str(item.get("message", "")),
                    bool(item.get("is_command", False)),
                )
            except Exception:
                pass
        return due

    def _loop(self) -> None:
        while not self._stop.wait(4.0):
            try:
                self.tick_once()
            except Exception:
                pass

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
