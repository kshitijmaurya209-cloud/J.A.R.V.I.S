"""Unit tests for AgentPlanner multi-step execution and permission short-circuiting."""

from __future__ import annotations

from typing import Any, Optional

from jarvis.agent_planner import AgentPlanner, should_use_agent_planner, strip_agent_prefix
from jarvis.ai_brain import AIBrain
from jarvis.config import JarvisConfig


def test_should_use_agent_planner_heuristics() -> None:
    assert should_use_agent_planner("check cpu and then list my tasks") is True
    assert should_use_agent_planner("agent: check weather and add a task") is True
    assert should_use_agent_planner("summarize https://example.com and save to desktop") is True
    assert should_use_agent_planner("what time is it") is False
    assert strip_agent_prefix("agent run: check weather") == "check weather"


def test_agent_planner_multi_step_chain_and_progress_clear() -> None:
    executed: list[str] = []
    progress_events: list[str] = []

    def fake_plan_step(
        goal: str,
        observations: list[dict[str, Any]],
        memory_facts: Optional[list[str]],
    ):
        assert "check tasks" in goal
        assert memory_facts == ["name is Kshitij"]
        if len(observations) == 0:
            return {"done": False, "thought": "read tasks", "action": "list_tasks", "args": {}}, ""
        if len(observations) == 1:
            return {
                "done": False,
                "thought": "save report",
                "action": "create_file",
                "args": {"path": "desktop/report.txt", "content": observations[0]["result"]},
            }, ""
        return {"done": True, "reply": "Checked your tasks and saved the report to Desktop."}, ""

    def fake_execute(payload: dict[str, Any]) -> str:
        act = payload["action"]
        executed.append(act)
        if act == "list_tasks":
            return "Pending tasks: Buy SSD"
        return "Created desktop/report.txt"

    planner = AgentPlanner(
        ai_brain=None,
        execute_action_fn=fake_execute,
        on_progress=progress_events.append,
        plan_step_fn=fake_plan_step,
    )
    reply = planner.run("agent: check tasks and then save report", memory_facts=["name is Kshitij"])
    assert reply == "Checked your tasks and saved the report to Desktop."
    assert executed == ["list_tasks", "create_file"]
    assert progress_events[-1] == ""  # Always cleared on completion


def test_agent_planner_aborts_on_permission_decline() -> None:
    executed: list[str] = []

    def fake_plan_step(_goal, _observations, _facts):
        return {"done": False, "thought": "rm", "action": "delete_path", "args": {"path": "x"}}, ""

    def fake_execute(payload: dict[str, Any]) -> str:
        executed.append(payload["action"])
        return "Action declined by user."

    planner = AgentPlanner(
        ai_brain=None,
        execute_action_fn=fake_execute,
        plan_step_fn=fake_plan_step,
    )
    reply = planner.run("agent: delete temp and then shutdown")
    assert reply == "Action declined by user."
    assert executed == ["delete_path"]


def test_agent_planner_prevents_duplicate_step_loops() -> None:
    calls = 0

    def fake_plan_step(_goal, _observations, _facts):
        nonlocal calls
        calls += 1
        return {"done": False, "thought": "repeat", "action": "system_status", "args": {}}, ""

    planner = AgentPlanner(
        ai_brain=None,
        execute_action_fn=lambda _p: "CPU 12%",
        plan_step_fn=fake_plan_step,
    )
    reply = planner.run("agent: repeat")
    assert calls == 2  # First runs, second identical signature aborts loop cleanly
    assert "CPU 12%" in (reply or "")


def test_ai_brain_plan_next_step_and_summarize(monkeypatch) -> None:
    cfg = JarvisConfig(ai_provider="openai", openai_api_key="test-key")
    brain = AIBrain(cfg)

    monkeypatch.setattr(
        brain,
        "_call_provider_text",
        lambda prov, sys_p, usr_p: '{"done": false, "thought": "read", "action": "list_tasks", "args": {}}',
    )
    decision, _ = brain.plan_next_step("check tasks", [], memory_facts=["user=Dev"])
    assert decision is not None
    assert decision["done"] is False
    assert decision["action"] == "list_tasks"

    monkeypatch.setattr(
        brain,
        "_call_provider_text",
        lambda prov, sys_p, usr_p: "**Summary**: Jarvis core **v3.0** is live.",
    )
    summary = brain.summarize_text("Release Notes", "Raw body content")
    assert summary == "Summary: Jarvis core v3.0 is live."


def test_controller_cli_run_signature(monkeypatch) -> None:
    from jarvis.controller import JarvisApp
    from jarvis.hand_gestures import TrackingMode

    cfg = JarvisConfig(show_body_gui=False)
    app = JarvisApp(config=cfg)
    assert isinstance(app.speech.voice_index, int)
    app.speech.enabled = False
    cmds = iter(["list routines", "quit"])
    monkeypatch.setattr(app.listener, "take_command", lambda text_mode=True: next(cmds, "quit"))

    app.run(
        text_mode=True,
        start_camera=False,
        start_gestures=False,
        gesture_mode=TrackingMode.WINDOW_MOVE,
        skip_greeting=True,
        show_gui=False,
    )
    app.speech.shutdown()
    app.timers.shutdown()
    app.schedules.shutdown()
    app.proactive.stop()
