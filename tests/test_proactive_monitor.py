"""Unit tests for ProactiveMonitor thresholds, sustained load streaks, and alert cooldowns."""

from __future__ import annotations

from jarvis.proactive_monitor import ProactiveAlert, ProactiveMonitor, SystemSample


def test_proactive_battery_alert_and_cooldown() -> None:
    now = [100.0]
    alerts: list[ProactiveAlert] = []
    plugged_state = [False]
    batt_pct = [15.0]

    mon = ProactiveMonitor(
        on_alert=alerts.append,
        alert_cooldown_sec=300.0,
        battery_low_threshold=20.0,
        sample_fn=lambda: SystemSample(
            cpu_percent=10.0,
            ram_percent=40.0,
            battery_percent=batt_pct[0],
            power_plugged=plugged_state[0],
        ),
        time_fn=lambda: now[0],
    )

    first = mon.check_once()
    assert len(first) == 1 and first[0].kind == "battery_low"

    # Inside cooldown window -> suppressed
    now[0] = 200.0
    assert mon.check_once() == []

    # After cooldown expires -> fires again if still unplugged
    now[0] = 450.0
    second = mon.check_once()
    assert len(second) == 1

    # Plugged in -> no alert even if low
    now[0] = 900.0
    plugged_state[0] = True
    assert mon.check_once() == []


def test_proactive_sustained_cpu_streak_ignores_brief_spike() -> None:
    cpu_vals = iter([96.0, 20.0, 97.0, 98.0, 99.0])
    mon = ProactiveMonitor(
        sustained_samples=3,
        cpu_high_threshold=92.0,
        sample_fn=lambda: SystemSample(cpu_percent=next(cpu_vals), ram_percent=30.0),
        time_fn=lambda: 500.0,
    )

    # Spike then drop -> streak resets, zero alerts
    assert mon.check_once() == []
    assert mon.check_once() == []
    # Two high samples (<3) -> zero alerts
    assert mon.check_once() == []
    assert mon.check_once() == []
    # Third consecutive high sample -> alert!
    hit = mon.check_once()
    assert len(hit) == 1 and hit[0].kind == "cpu_high"

    # Toggle off suppresses future checks
    mon.set_enabled(False)
    assert mon.is_enabled() is False
    assert mon.check_once() == []
