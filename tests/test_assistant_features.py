"""Unit tests for high-grade assistant features: memory, notes, tasks, timers, and safe math."""

from __future__ import annotations

import datetime
import time
from pathlib import Path
from types import SimpleNamespace

from jarvis.assistant_features import (
    AssistantMemory,
    RoutineStore,
    ScheduleManager,
    TimerScheduler,
    fetch_webpage_text,
    generate_password,
    parse_duration_seconds,
    safe_calculate,
)


def test_safe_calculate_and_password() -> None:
    assert "42" in safe_calculate("6 * 7")
    assert "30" in safe_calculate("15% of 200")
    assert "could not" in safe_calculate("__import__('os').system('echo bad')").lower()
    pwd = generate_password(20)
    assert len(pwd) == 20


def test_parse_duration_seconds() -> None:
    assert parse_duration_seconds("5 minutes") == 300
    assert parse_duration_seconds("1 hour 2 minutes 10 seconds") == 3730
    assert parse_duration_seconds("no time") is None


def test_assistant_memory_notes_and_tasks(tmp_path: Path) -> None:
    mem = AssistantMemory(data_dir=tmp_path)
    assert "blue" in mem.remember("my favorite color is blue")
    assert "blue" in mem.recall_summary()
    assert "Forgot 1" in mem.forget("blue")

    mem.add_note("Buy GPU")
    assert "Buy GPU" in mem.list_notes()

    mem.add_task("Finish presentation")
    assert "Finish presentation" in mem.list_tasks()
    assert "Marked task 1 complete" in mem.complete_task(1)
    assert "no pending tasks" in mem.list_tasks().lower()


def test_timer_scheduler_triggers() -> None:
    triggered: list[str] = []
    sched = TimerScheduler(on_trigger=triggered.append)
    try:
        res = sched.add_timer(1, label="Coffee break")
        assert "Coffee break" in res
        deadline = time.monotonic() + 3.0
        while not triggered and time.monotonic() < deadline:
            time.sleep(0.1)
        assert len(triggered) == 1
        assert "Coffee break" in triggered[0]
        assert isinstance(sched.get_timers_snapshot(), list)
    finally:
        sched.shutdown()


def test_routine_store_save_get_delete(tmp_path: Path) -> None:
    store = RoutineStore(routines_file=tmp_path / "routines.json")
    assert "morning" in store.list_routines()
    res = store.save_routine("Deep Study", ["volume 15", "dark mode on"])
    assert "Saved routine 'deep study'" in res
    assert store.get_routine("deep study mode") == ["volume 15", "dark mode on"]
    assert "deep study" in store.describe_routines()
    assert "Deleted" in store.delete_routine("Deep Study")
    assert store.get_routine("Deep Study") is None


def test_schedule_manager_interval_and_daily(tmp_path: Path) -> None:
    fired: list[tuple[str, bool]] = []
    mgr = ScheduleManager(
        on_trigger=lambda msg, is_cmd: fired.append((msg, is_cmd)),
        schedules_file=tmp_path / "schedules.json",
        start_thread=False,
    )
    msg1 = mgr.add_interval(60, "Drink water", is_command=False, now_epoch=1000.0)
    assert "#1" in msg1
    msg2 = mgr.add_daily("09:00", "daily briefing", is_command=True)
    assert "#2" in msg2
    assert "Drink water" in mgr.list_schedules()

    # Before due time
    dt_early = datetime.datetime(2026, 5, 1, 8, 55)
    assert mgr.tick_once(now_dt=dt_early, now_epoch=1030.0) == []

    # At 1065s & 09:00 -> both trigger
    dt_due = datetime.datetime(2026, 5, 1, 9, 0)
    due = mgr.tick_once(now_dt=dt_due, now_epoch=1065.0)
    assert len(due) == 2
    assert ("Drink water", False) in fired
    assert ("daily briefing", True) in fired

    # Same day 09:05 -> daily doesn't double fire
    dt_later = datetime.datetime(2026, 5, 1, 9, 5)
    assert mgr.tick_once(now_dt=dt_later, now_epoch=1070.0) == []

    assert "Removed schedule #1" in mgr.remove_schedule(1)
    assert "Cleared" in mgr.clear_schedules()


def test_fetch_webpage_text_parses_html(monkeypatch) -> None:
    html = """
    <html>
      <head><title>Jarvis Specs</title><style>.hidden{display:none;}</style></head>
      <body>
        <nav>Menu links</nav>
        <main><h1>Core Architecture</h1><p>Autonomous planner online.</p></main>
        <script>console.log('ignore me')</script>
      </body>
    </html>
    """

    def fake_get(url, timeout=8.0, headers=None):
        return SimpleNamespace(text=html, raise_for_status=lambda: None)

    monkeypatch.setattr("jarvis.assistant_features.requests.get", fake_get)
    ok, title, body = fetch_webpage_text("example.com/specs")
    assert ok is True
    assert title == "Jarvis Specs"
    assert "Core Architecture" in body
    assert "Autonomous planner online." in body
    assert "ignore me" not in body
    assert "Menu links" not in body
