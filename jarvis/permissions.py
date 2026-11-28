"""Permission gate requiring explicit user approval before Jarvis executes system actions."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Callable, Optional


YES_WORDS = {
    "yes", "yeah", "yep", "yup", "y", "allow", "approve", "approved",
    "confirm", "ok", "okay", "sure", "go ahead", "proceed", "do it", "grant",
}
NO_WORDS = {
    "no", "nope", "nah", "n", "deny", "denied", "cancel", "stop",
    "abort", "dont", "don't", "never", "refuse",
}
ALWAYS_ALLOW_PHRASES = (
    "always allow",
    "allow always",
    "allow for session",
    "remember permission",
)


@dataclass(frozen=True)
class PermissionRecord:
    timestamp: str
    action_key: str
    description: str
    risk: str
    granted: bool
    reason: str


class PermissionManager:
    """Enforces explicit user permission before executing system, app, file, camera, or input actions."""

    def __init__(
        self,
        speak_fn: Callable[[str], None],
        listen_fn: Callable[[], str],
        mode: str = "high_risk_only",
    ) -> None:
        self.speak = speak_fn
        self.listen = listen_fn
        self.mode = mode  # "high_risk_only" | "always_ask" | "trusted"
        self.session_allowed_actions: set[str] = set()
        self.audit_log: list[PermissionRecord] = []

    def set_mode(self, mode: str) -> str:
        cleaned = mode.strip().lower()
        if cleaned not in ("always_ask", "high_risk_only", "trusted"):
            return "Invalid permission mode. Use 'high_risk_only', 'always_ask', or 'trusted'."
        self.mode = cleaned
        if cleaned == "always_ask":
            self.session_allowed_actions.clear()
            return "Permission mode set to always ask. I will ask your permission before every action."
        if cleaned == "trusted":
            return "Permission prompts disabled."
        return "Permission mode set to high risk only. Everyday actions run immediately."

    def reset_session_grants(self) -> None:
        self.session_allowed_actions.clear()

    def _record(self, action_key: str, description: str, risk: str, granted: bool, reason: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self.audit_log.append(
            PermissionRecord(
                timestamp=ts,
                action_key=action_key,
                description=description,
                risk=risk,
                granted=granted,
                reason=reason,
            )
        )
        if len(self.audit_log) > 50:
            self.audit_log = self.audit_log[-50:]

    def request_permission(
        self,
        action_key: str,
        description: str,
        risk: str = "medium",
    ) -> bool:
        """Ask the user for permission before performing an action; fails closed on silence/error."""
        risk_norm = risk.lower().strip()
        if risk_norm not in ("low", "medium", "high"):
            risk_norm = "medium"

        if self.mode == "trusted":
            self._record(action_key, description, risk_norm, True, "trusted_auto")
            return True

        if self.mode == "high_risk_only" and risk_norm in ("low", "medium"):
            self._record(action_key, description, risk_norm, True, "safe_auto")
            return True

        if risk_norm != "high" and action_key in self.session_allowed_actions:
            self._record(action_key, description, risk_norm, True, "session_allow")
            return True

        if risk_norm == "high":
            prompt = f"Confirm: {description}? Say yes or no."
        else:
            prompt = (
                f"Allow {description}? "
                "Say yes, always allow, or no."
            )

        self.speak(prompt)
        try:
            reply = (self.listen() or "").strip().lower()
        except Exception:
            reply = ""

        if not reply or reply == "none":
            self._record(action_key, description, risk_norm, False, "no_response")
            self.speak("No permission heard. Action cancelled.")
            return False

        if any(phrase in reply for phrase in ALWAYS_ALLOW_PHRASES):
            if risk_norm == "high":
                self._record(action_key, description, risk_norm, True, "granted_once_high_risk")
                return True
            self.session_allowed_actions.add(action_key)
            self._record(action_key, description, risk_norm, True, "granted_session")
            return True

        tokens = set(reply.replace(",", " ").replace(".", " ").split())
        if any(neg in tokens for neg in NO_WORDS) or any(neg in reply for neg in ("don't", "cancel", "deny")):
            self._record(action_key, description, risk_norm, False, "denied_by_user")
            self.speak("Permission denied. Action cancelled.")
            return False

        if reply in YES_WORDS or any(pos in tokens for pos in YES_WORDS) or "go ahead" in reply or "do it" in reply:
            self._record(action_key, description, risk_norm, True, "granted_once")
            return True

        self._record(action_key, description, risk_norm, False, f"unclear_reply:{reply}")
        self.speak("Unclear response. Permission denied for safety.")
        return False

    def get_summary(self) -> str:
        total = len(self.audit_log)
        granted = sum(1 for r in self.audit_log if r.granted)
        denied = total - granted
        if self.mode == "always_ask":
            mode_desc = "always ask before any action"
        elif self.mode == "trusted":
            mode_desc = "no confirmation prompts"
        else:
            mode_desc = "ask only on high risk destructive actions"
        return (
            f"Permission mode is {mode_desc}. "
            f"This session has {granted} approved and {denied} denied actions."
        )
