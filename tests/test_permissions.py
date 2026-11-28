"""Unit tests for PermissionManager modes: high_risk_only (default), always_ask, and trusted."""

from __future__ import annotations

from jarvis.permissions import PermissionManager


def test_default_high_risk_only_skips_low_and_medium_but_confirms_high() -> None:
    spoken: list[str] = []
    answers = iter(["no", "yes"])
    pm = PermissionManager(speak_fn=spoken.append, listen_fn=lambda: next(answers))
    assert pm.mode == "high_risk_only"

    # Low and medium everyday actions execute immediately with zero prompt
    assert pm.request_permission("set_volume", "Set volume to 50", risk="low") is True
    assert pm.request_permission("open_app", "Open Notepad", risk="medium") is True
    assert spoken == []

    # High-risk destructive actions still require confirmation
    assert pm.request_permission("delete_path", "Delete old.txt", risk="high") is False
    assert pm.request_permission("delete_path", "Delete old.txt", risk="high") is True
    assert len(spoken) == 3


def test_permission_always_ask_grants_and_denies() -> None:
    spoken: list[str] = []
    answers = iter(["no", "None", "yes", "allow"])
    pm = PermissionManager(speak_fn=spoken.append, listen_fn=lambda: next(answers), mode="always_ask")

    assert pm.request_permission("open_app", "Open Notepad", risk="medium") is False
    assert pm.request_permission("open_app", "Open Notepad", risk="medium") is False
    assert pm.request_permission("open_app", "Open Notepad", risk="medium") is True
    assert pm.request_permission("set_volume", "Set volume to 50", risk="low") is True


def test_always_allow_and_trusted_mode() -> None:
    spoken: list[str] = []
    answers = iter(["always allow", "always allow", "no"])
    pm = PermissionManager(speak_fn=spoken.append, listen_fn=lambda: next(answers), mode="always_ask")

    assert pm.request_permission("open_app", "Open Notepad", risk="medium") is True
    assert pm.request_permission("open_app", "Open Calculator", risk="medium") is True

    # High risk never auto-remembers even after "always allow" in always_ask mode
    assert pm.request_permission("delete_path", "Delete secret.txt", risk="high") is True
    assert pm.request_permission("delete_path", "Delete other.txt", risk="high") is False

    # Trusted mode disables all prompts
    pm.set_mode("trusted")
    assert pm.request_permission("delete_path", "Delete temp.txt", risk="high") is True
