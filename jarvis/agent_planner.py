"""Autonomous multi-step AI planner and permission-gated executor for Jarvis."""

from __future__ import annotations

import re
from typing import Any, Callable, Optional


_COMPOSITE_PATTERNS = (
    r"^agent(?:\s+run)?\s*[:\-]?\s+",
    r"^plan(?:\s+and\s+execute)?\s*[:\-]?\s+",
    r"\band\s+then\b",
    r",\s*then\s+",
    r"\bafter\s+that\b",
    r"\bfirst\b.+\bthen\b",
    r"\bsave\s+(?:it|that|the\s+(?:report|summary|output|result))\s+to\b",
    r"\b(?:check|fetch|read|summarize)\b.+\band\s+(?:add|save|email|write|create|remind|open|tell)\b",
)


def should_use_agent_planner(prompt: str) -> bool:
    """Heuristically decide if a prompt requires multi-step tool chaining."""
    low = (prompt or "").strip().lower()
    if not low:
        return False
    return any(re.search(pat, low) for pat in _COMPOSITE_PATTERNS)


def strip_agent_prefix(prompt: str) -> str:
    cleaned = re.sub(
        r"^(?:agent(?:\s+run)?|plan(?:\s+and\s+execute)?)\s*[:\-]?\s+",
        "",
        (prompt or "").strip(),
        flags=re.IGNORECASE,
    )
    return cleaned.strip() or prompt.strip()


class AgentPlanner:
    """Executes multi-step tool goals using AIBrain + permission-gated action execution."""

    def __init__(
        self,
        ai_brain: Any,
        execute_action_fn: Callable[[dict[str, Any]], str],
        on_progress: Optional[Callable[[str], None]] = None,
        max_steps: int = 6,
        plan_step_fn: Optional[Callable[[str, list[dict[str, Any]], Optional[list[str]]], tuple[Optional[dict[str, Any]], str]]] = None,
    ) -> None:
        self.ai_brain = ai_brain
        self.execute_action_fn = execute_action_fn
        self.on_progress = on_progress
        self.max_steps = max(1, min(10, int(max_steps)))
        self._plan_step_fn = plan_step_fn

    def _emit(self, status: str) -> None:
        if self.on_progress:
            try:
                self.on_progress(status)
            except Exception:
                pass

    def run(
        self,
        goal: str,
        memory_facts: Optional[list[str]] = None,
    ) -> Optional[str]:
        clean_goal = strip_agent_prefix(goal)
        observations: list[dict[str, Any]] = []
        seen_signatures: set[str] = set()

        try:
            for step_num in range(1, self.max_steps + 1):
                self._emit(f"Planner step {step_num}/{self.max_steps}: thinking...")
                if self._plan_step_fn is not None:
                    decision, direct_text = self._plan_step_fn(clean_goal, observations, memory_facts)
                else:
                    decision, direct_text = self.ai_brain.plan_next_step(
                        clean_goal,
                        observations,
                        memory_facts=memory_facts,
                    )

                if decision is None:
                    if direct_text:
                        return direct_text
                    break

                if decision.get("done"):
                    reply = str(decision.get("reply") or direct_text or "").strip()
                    if reply:
                        return reply
                    break

                action = str(decision.get("action", "")).strip()
                args = decision.get("args", {})
                if not action or not isinstance(args, dict):
                    break

                sig = f"{action}:{sorted(args.items())}"
                if sig in seen_signatures:
                    # Avoid infinite identical loops by letting final observation synthesize
                    break
                seen_signatures.add(sig)

                thought = str(decision.get("thought", "")).strip()
                label = f"Step {step_num}/{self.max_steps}: {action}"
                if thought:
                    label += f" ({thought[:48]})"
                self._emit(label)

                try:
                    result = self.execute_action_fn(
                        {"action": action, "args": args, "reply": ""}
                    )
                except Exception as exc:
                    result = f"Error running {action}: {exc}"

                observations.append(
                    {
                        "action": action,
                        "args": args,
                        "thought": thought,
                        "result": result,
                    }
                )

                # Stop immediately if the user explicitly declined a permission gate
                if "declined" in result.lower() or "blocked" in result.lower():
                    return result

            if not observations:
                return None

            # Final synthesis fallback if max steps exhausted
            self._emit("Synthesizing final report...")
            last_results = "; ".join(
                f"{obs['action']}: {obs['result']}" for obs in observations[-3:]
            )
            return last_results
        finally:
            self._emit("")
