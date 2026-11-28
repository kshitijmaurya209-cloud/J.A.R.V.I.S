"""Universal multi-provider AI brain with intent routing, vision, failover, and .env management."""

from __future__ import annotations

import base64
import json
import os
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import requests
from dotenv import set_key

from jarvis.config import PROJECT_ROOT, JarvisConfig


@dataclass(frozen=True)
class ProviderPreset:
    """Metadata and connection defaults for an AI provider."""

    provider_id: str
    display_name: str
    kind: str  # "gemini" | "openai_compat" | "anthropic"
    env_key_var: str
    env_model_var: str
    env_base_url_var: str
    default_model: str
    default_base_url: str = ""
    supports_vision: bool = False
    requires_api_key: bool = True


PROVIDER_REGISTRY: dict[str, ProviderPreset] = {
    "gemini": ProviderPreset(
        provider_id="gemini",
        display_name="Google Gemini",
        kind="gemini",
        env_key_var="GEMINI_API_KEY",
        env_model_var="JARVIS_GEMINI_MODEL",
        env_base_url_var="",
        default_model="gemini-3.5-flash-lite",
        supports_vision=True,
    ),
    "openai": ProviderPreset(
        provider_id="openai",
        display_name="OpenAI",
        kind="openai_compat",
        env_key_var="OPENAI_API_KEY",
        env_model_var="JARVIS_OPENAI_MODEL",
        env_base_url_var="OPENAI_BASE_URL",
        default_model="gpt-4o-mini",
        default_base_url="https://api.openai.com/v1",
        supports_vision=True,
    ),
    "groq": ProviderPreset(
        provider_id="groq",
        display_name="Groq",
        kind="openai_compat",
        env_key_var="GROQ_API_KEY",
        env_model_var="GROQ_MODEL",
        env_base_url_var="GROQ_BASE_URL",
        default_model="llama-3.3-70b-versatile",
        default_base_url="https://api.groq.com/openai/v1",
        supports_vision=False,
    ),
    "openrouter": ProviderPreset(
        provider_id="openrouter",
        display_name="OpenRouter",
        kind="openai_compat",
        env_key_var="OPENROUTER_API_KEY",
        env_model_var="OPENROUTER_MODEL",
        env_base_url_var="OPENROUTER_BASE_URL",
        default_model="openai/gpt-4o-mini",
        default_base_url="https://openrouter.ai/api/v1",
        supports_vision=True,
    ),
    "anthropic": ProviderPreset(
        provider_id="anthropic",
        display_name="Anthropic Claude",
        kind="anthropic",
        env_key_var="ANTHROPIC_API_KEY",
        env_model_var="ANTHROPIC_MODEL",
        env_base_url_var="ANTHROPIC_BASE_URL",
        default_model="claude-sonnet-4-20250514",
        default_base_url="https://api.anthropic.com/v1/messages",
        supports_vision=True,
    ),
    "deepseek": ProviderPreset(
        provider_id="deepseek",
        display_name="DeepSeek",
        kind="openai_compat",
        env_key_var="DEEPSEEK_API_KEY",
        env_model_var="DEEPSEEK_MODEL",
        env_base_url_var="DEEPSEEK_BASE_URL",
        default_model="deepseek-chat",
        default_base_url="https://api.deepseek.com/v1",
        supports_vision=False,
    ),
    "xai": ProviderPreset(
        provider_id="xai",
        display_name="xAI Grok",
        kind="openai_compat",
        env_key_var="XAI_API_KEY",
        env_model_var="XAI_MODEL",
        env_base_url_var="XAI_BASE_URL",
        default_model="grok-3-mini",
        default_base_url="https://api.x.ai/v1",
        supports_vision=False,
    ),
    "mistral": ProviderPreset(
        provider_id="mistral",
        display_name="Mistral AI",
        kind="openai_compat",
        env_key_var="MISTRAL_API_KEY",
        env_model_var="MISTRAL_MODEL",
        env_base_url_var="MISTRAL_BASE_URL",
        default_model="mistral-small-latest",
        default_base_url="https://api.mistral.ai/v1",
        supports_vision=False,
    ),
    "perplexity": ProviderPreset(
        provider_id="perplexity",
        display_name="Perplexity",
        kind="openai_compat",
        env_key_var="PERPLEXITY_API_KEY",
        env_model_var="PERPLEXITY_MODEL",
        env_base_url_var="PERPLEXITY_BASE_URL",
        default_model="sonar",
        default_base_url="https://api.perplexity.ai",
        supports_vision=False,
    ),
    "together": ProviderPreset(
        provider_id="together",
        display_name="Together AI",
        kind="openai_compat",
        env_key_var="TOGETHER_API_KEY",
        env_model_var="TOGETHER_MODEL",
        env_base_url_var="TOGETHER_BASE_URL",
        default_model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        default_base_url="https://api.together.xyz/v1",
        supports_vision=False,
    ),
    "ollama": ProviderPreset(
        provider_id="ollama",
        display_name="Ollama (Local)",
        kind="openai_compat",
        env_key_var="OLLAMA_API_KEY",
        env_model_var="OLLAMA_MODEL",
        env_base_url_var="OLLAMA_BASE_URL",
        default_model="llama3.2",
        default_base_url="http://localhost:11434/v1",
        supports_vision=True,
        requires_api_key=False,
    ),
    "lmstudio": ProviderPreset(
        provider_id="lmstudio",
        display_name="LM Studio (Local)",
        kind="openai_compat",
        env_key_var="LMSTUDIO_API_KEY",
        env_model_var="LMSTUDIO_MODEL",
        env_base_url_var="LMSTUDIO_BASE_URL",
        default_model="local-model",
        default_base_url="http://localhost:1234/v1",
        supports_vision=True,
        requires_api_key=False,
    ),
    "custom": ProviderPreset(
        provider_id="custom",
        display_name="Custom OpenAI-Compatible API",
        kind="openai_compat",
        env_key_var="AI_API_KEY",
        env_model_var="AI_MODEL",
        env_base_url_var="AI_BASE_URL",
        default_model="",
        default_base_url="",
        supports_vision=True,
        requires_api_key=False,
    ),
}

PROVIDER_ALIASES: dict[str, str] = {
    "claude": "anthropic",
    "anthropic claude": "anthropic",
    "google": "gemini",
    "google gemini": "gemini",
    "chatgpt": "openai",
    "gpt": "openai",
    "grok": "xai",
    "x.ai": "xai",
    "local": "ollama",
    "lm studio": "lmstudio",
    "open router": "openrouter",
    "deep seek": "deepseek",
}

AUTO_PRIORITY: tuple[str, ...] = (
    "groq",
    "gemini",
    "openai",
    "anthropic",
    "openrouter",
    "deepseek",
    "xai",
    "mistral",
    "perplexity",
    "together",
    "custom",
    "ollama",
    "lmstudio",
)

SAFE_AI_ACTIONS: set[str] = {
    "open_app",
    "close_app",
    "open_website",
    "search_google",
    "play_youtube",
    "wikipedia",
    "set_volume",
    "change_volume",
    "mute",
    "set_brightness",
    "change_brightness",
    "open_camera",
    "close_camera",
    "take_photo",
    "start_recording",
    "stop_recording",
    "count_faces",
    "start_hand_tracking",
    "stop_hand_tracking",
    "list_windows",
    "focus_window",
    "move_window",
    "minimize_window",
    "maximize_window",
    "restore_window",
    "minimize_all",
    "screenshot",
    "system_status",
    "media_control",
    "get_time",
    "get_date",
    "type_text",
    "press_key",
    "press_hotkey",
    "mouse_click",
    "scroll_screen",
    "get_clipboard",
    "set_clipboard",
    "open_folder",
    "list_files",
    "create_folder",
    "create_file",
    "delete_path",
    "list_processes",
    "kill_process",
    "network_status",
    "toggle_wifi",
    "open_settings",
    "empty_recycle_bin",
    "run_command",
    "lock_computer",
    "power_action",
    "set_app_volume",
    "mute_app",
    "set_dark_mode",
    "set_power_plan",
    "turn_off_display",
    "open_admin_tool",
    "hardware_report",
    "search_files",
    "read_file",
    "move_path",
    "zip_folder",
    "virtual_desktop",
    "pin_window",
    "ping_host",
    "flush_dns",
    "public_ip",
    "look_at_screen",
    "remember_fact",
    "recall_facts",
    "add_note",
    "list_notes",
    "add_task",
    "list_tasks",
    "complete_task",
    "set_timer",
    "list_timers",
    "get_weather",
    "daily_briefing",
    "calculate",
    "generate_password",
    "run_routine",
    "summarize_url",
    "summarize_file",
    "schedule_interval",
    "schedule_daily",
    "list_schedules",
}

ACTION_SYSTEM_PROMPT = (
    "You are Jarvis, a high-grade desktop AI assistant with deep Windows control "
    "and personal memory. If the user wants you to execute an action from the allowed list below, "
    "reply ONLY with a compact JSON object (no markdown fences) shaped like: "
    '{"action": "<name>", "args": {...}, "reply": "<short spoken confirmation>"}.\n'
    "Allowed actions & args:\n"
    '- open_app: {"app": "<app name>"} | close_app: {"app": "<app name or active window>"}\n'
    '- open_website: {"url": "<https://...>"} | search_google: {"query": "<terms>"} | play_youtube: {"query": "<terms>"}\n'
    '- wikipedia: {"topic": "<subject>"}\n'
    '- set_volume: {"percent": 0-100} | change_volume: {"delta": -100..100} | mute: {"mute": true|false}\n'
    '- set_app_volume: {"app": "<app>", "percent": 0-100} | mute_app: {"app": "<app>", "mute": true|false}\n'
    '- set_brightness: {"percent": 0-100} | change_brightness: {"delta": -100..100}\n'
    '- open_camera | close_camera | take_photo | start_recording | stop_recording | count_faces | look_at_screen\n'
    '- start_hand_tracking: {"mode": "window"|"mouse"} | stop_hand_tracking\n'
    '- list_windows | focus_window: {"app": "<name>"} | move_window: {"app": "<name or active>", "side": "left"|"right"|"center"|"maximize"}\n'
    '- minimize_window | maximize_window | restore_window | minimize_all | pin_window: {"pin": true|false} | virtual_desktop: {"action": "new|next|previous|close"}\n'
    '- screenshot | system_status | hardware_report | media_control: {"command": "play_pause"|"next"|"previous"} | get_time | get_date\n'
    '- type_text: {"text": "<text>"} | press_key: {"key": "<key>"} | press_hotkey: {"combo": "ctrl+c"}\n'
    '- mouse_click: {"button": "left"|"right", "clicks": 1|2} | scroll_screen: {"direction": "up"|"down", "amount": 400}\n'
    '- get_clipboard | set_clipboard: {"text": "<text>"}\n'
    '- open_folder: {"path": "<desktop|downloads|path>"} | list_files: {"path": "<folder>"} | search_files: {"query": "<name>"}\n'
    '- read_file: {"path": "<path>"} | create_folder: {"path": "<path>"} | create_file: {"path": "<path>", "content": "<text>"} | move_path: {"src": "<p>", "dst": "<p>"} | zip_folder: {"path": "<p>"} | delete_path: {"path": "<path>"}\n'
    '- list_processes | kill_process: {"target": "<name or pid>"} | network_status | ping_host: {"host": "<host>"} | flush_dns | public_ip | toggle_wifi: {"enable": true|false}\n'
    '- open_settings: {"section": "wifi|bluetooth|display|sound|apps|update"} | open_admin_tool: {"tool": "device manager|services|registry"}\n'
    '- set_dark_mode: {"enabled": true|false} | set_power_plan: {"plan": "balanced|high_performance|power_saver"} | turn_off_display | empty_recycle_bin | run_command: {"command": "<powershell>"}\n'
    '- lock_computer | power_action: {"action": "shutdown|restart|sleep|hibernate|signout"}\n'
    '- remember_fact: {"fact": "<text>"} | recall_facts | add_note: {"text": "<t>"} | list_notes | add_task: {"text": "<t>"} | list_tasks | complete_task: {"index": 1}\n'
    '- set_timer: {"seconds": 60, "label": "<name>"} | list_timers | get_weather: {"city": "<city>"} | daily_briefing | calculate: {"expr": "2+2"} | generate_password: {"length": 16} | run_routine: {"name": "morning|focus|work|chill"}\n'
    '- summarize_url: {"url": "<https://...>"} | summarize_file: {"path": "<file path>"} | schedule_interval: {"minutes": 30, "message": "<text>", "is_command": false} | schedule_daily: {"time": "09:00", "message": "<text>", "is_command": false} | list_schedules\n'
    "If the user is asking a general question, coding question, or chatting (NOT requesting a PC action), "
    "do NOT output JSON; respond naturally in 1 to 3 concise spoken sentences without markdown bullets or asterisks."
)

CHAT_ONLY_SYSTEM_PROMPT = (
    "You are Jarvis, a fast, concise desktop voice assistant. "
    "Answer clearly in 1 to 3 short spoken sentences without markdown formatting."
)


def canonicalize_provider(name: str) -> str:
    cleaned = (name or "").strip().lower()
    if cleaned == "auto":
        return "auto"
    if cleaned in PROVIDER_REGISTRY:
        return cleaned
    return PROVIDER_ALIASES.get(cleaned, cleaned)


def mask_secret(secret: str) -> str:
    if not secret:
        return "(not set)"
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


def parse_ai_response(text: str) -> tuple[Optional[dict[str, Any]], str]:
    """Extract validated desktop action JSON if present, else return clean spoken text."""
    raw = (text or "").strip()
    if not raw:
        return None, ""

    candidate = raw
    fenced = re.match(r"^```(?:json)?\s*(\{.*\})\s*```$", raw, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()

    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            payload = json.loads(candidate)
            if isinstance(payload, dict):
                action = str(payload.get("action", "")).strip()
                args = payload.get("args", {})
                reply = str(payload.get("reply", "")).strip()
                if action in SAFE_AI_ACTIONS and isinstance(args, dict):
                    return {"action": action, "args": args, "reply": reply}, reply
        except Exception:
            pass

    # Strip common markdown formatting so TTS reads cleanly
    spoken = re.sub(r"[*_`#]+", "", raw).strip()
    return None, spoken


@dataclass(frozen=True)
class ResolvedProvider:
    provider_id: str
    display_name: str
    kind: str
    api_key: str
    model: str
    base_url: str
    supports_vision: bool


class AIBrain:
    """Universal multi-provider AI engine with intent extraction, memory, vision, and failover."""

    def __init__(self, config: JarvisConfig) -> None:
        self.config = config
        self._history: deque[tuple[str, str]] = deque(
            maxlen=max(1, config.ai_max_history_turns)
        )
        self._gemini_clients: dict[str, Any] = {}
        self._openai_clients: dict[tuple[str, str], Any] = {}
        self.last_used_provider: str = ""
        self.last_error: str = ""

    def clear_history(self) -> None:
        self._history.clear()

    def _get_env_or_config(self, env_name: str, fallback: str = "") -> str:
        if not env_name:
            return fallback
        val = os.getenv(env_name, "").strip()
        return val if val else fallback

    def resolve_provider(self, provider_id: str) -> Optional[ResolvedProvider]:
        """Resolve credentials, base URL, and model for a specific provider if configured."""
        pid = canonicalize_provider(provider_id)
        preset = PROVIDER_REGISTRY.get(pid)
        if not preset:
            return None

        # Config fields remain synced for gemini & openai
        cfg_key = ""
        cfg_model = ""
        if pid == "gemini":
            cfg_key = self.config.gemini_api_key
            cfg_model = self.config.gemini_model
        elif pid == "openai":
            cfg_key = self.config.openai_api_key
            cfg_model = self.config.openai_model

        api_key = self._get_env_or_config(preset.env_key_var, cfg_key)
        # Allow generic AI_API_KEY / AI_MODEL / AI_BASE_URL when this provider is explicitly selected
        explicit = canonicalize_provider(self.config.ai_provider) == pid
        if not api_key and explicit:
            api_key = self._get_env_or_config("AI_API_KEY", self.config.ai_api_key)

        base_url = self._get_env_or_config(preset.env_base_url_var, preset.default_base_url)
        if explicit:
            custom_url = self._get_env_or_config("AI_BASE_URL", self.config.ai_base_url)
            if custom_url:
                base_url = custom_url

        model = self._get_env_or_config(preset.env_model_var, cfg_model or preset.default_model)
        if explicit:
            custom_model = self._get_env_or_config("AI_MODEL", self.config.ai_model)
            if custom_model:
                model = custom_model

        if pid in ("ollama", "lmstudio"):
            # Only auto-activate local endpoints if explicitly chosen or explicitly configured
            enabled = (
                explicit
                or bool(os.getenv(preset.env_base_url_var, "").strip())
                or bool(os.getenv(preset.env_model_var, "").strip())
                or os.getenv(f"JARVIS_{pid.upper()}_ENABLED", "false").lower() == "true"
            )
            if not enabled:
                return None
            api_key = api_key or pid
        elif pid == "custom":
            if not base_url:
                return None
            api_key = api_key or "custom-key"
            if not model:
                model = "default"
        elif preset.requires_api_key and not api_key:
            return None

        return ResolvedProvider(
            provider_id=pid,
            display_name=preset.display_name,
            kind=preset.kind,
            api_key=api_key,
            model=model,
            base_url=base_url,
            supports_vision=preset.supports_vision,
        )

    def get_candidate_providers(self, vision_only: bool = False) -> list[ResolvedProvider]:
        """Return ordered list of usable providers based on AI_PROVIDER and failover rules."""
        preferred = canonicalize_provider(self.config.ai_provider)
        order: list[str] = []

        if preferred != "auto" and preferred in PROVIDER_REGISTRY:
            order.append(preferred)
            if self.config.ai_auto_fallback:
                order.extend(p for p in AUTO_PRIORITY if p != preferred)
        else:
            order.extend(AUTO_PRIORITY)

        resolved: list[ResolvedProvider] = []
        for pid in order:
            prov = self.resolve_provider(pid)
            if prov is None:
                continue
            if vision_only and not prov.supports_vision:
                continue
            resolved.append(prov)
        return resolved

    def list_configured_summary(self) -> list[dict[str, str]]:
        """Return status summary of all known providers (safe masked secrets)."""
        rows: list[dict[str, str]] = []
        active_candidates = [p.provider_id for p in self.get_candidate_providers()]
        primary = active_candidates[0] if active_candidates else ""
        for pid, preset in PROVIDER_REGISTRY.items():
            prov = self.resolve_provider(pid)
            rows.append(
                {
                    "id": pid,
                    "name": preset.display_name,
                    "configured": "yes" if prov else "no",
                    "active": "yes" if pid == primary else "no",
                    "model": prov.model if prov else preset.default_model,
                    "key": mask_secret(prov.api_key) if prov and preset.requires_api_key else ("local/none" if prov else "(not set)"),
                }
            )
        return rows

    def get_status_message(self) -> str:
        candidates = self.get_candidate_providers()
        if not candidates:
            return (
                "No AI API key is configured yet. Say configure AI, or run with --setup-ai "
                "to insert Gemini, OpenAI, Groq, OpenRouter, Claude, DeepSeek, or a local model."
            )
        primary = candidates[0]
        mode = self.config.ai_provider
        extra = ""
        if len(candidates) > 1:
            backups = ", ".join(c.provider_id for c in candidates[1:])
            extra = f" Fallback providers ready: {backups}."
        return f"Active AI is {primary.display_name} using model {primary.model} (mode: {mode}).{extra}"

    def active_provider_label(self) -> str:
        """Compact label of the active/primary configured AI provider for HUD badges."""
        if self.last_used_provider:
            return self.last_used_provider.upper()
        candidates = self.get_candidate_providers()
        if not candidates:
            return "NONE"
        return candidates[0].provider_id.upper()

    def set_active_provider(
        self,
        provider_name: str,
        model: Optional[str] = None,
        persist: bool = True,
    ) -> tuple[bool, str]:
        pid = canonicalize_provider(provider_name)
        if pid != "auto" and pid not in PROVIDER_REGISTRY:
            known = ", ".join(PROVIDER_REGISTRY.keys())
            return False, f"Unknown AI provider '{provider_name}'. Supported providers: {known}, or auto."

        if pid != "auto":
            prov = self.resolve_provider(pid)
            if prov is None:
                preset = PROVIDER_REGISTRY[pid]
                return (
                    False,
                    f"{preset.display_name} is not configured yet. Say configure AI or set {preset.env_key_var}.",
                )

        self.config.ai_provider = pid
        os.environ["JARVIS_AI_PROVIDER"] = pid
        if persist:
            self._write_env("JARVIS_AI_PROVIDER", pid)

        if model and pid != "auto":
            self.set_provider_model(pid, model, persist=persist)

        if pid == "auto":
            return True, f"AI routing set to auto. {self.get_status_message()}"
        active = self.resolve_provider(pid)
        return True, f"Switched AI to {active.display_name} with model {active.model}."  # type: ignore[union-attr]

    def set_provider_model(
        self,
        provider_id: Optional[str],
        model: str,
        persist: bool = True,
    ) -> tuple[bool, str]:
        cleaned = model.strip()
        if not cleaned:
            return False, "Please provide a valid model name."
        pid = canonicalize_provider(provider_id) if provider_id else ""
        if not pid or pid == "auto":
            cands = self.get_candidate_providers()
            pid = cands[0].provider_id if cands else "custom"
        preset = PROVIDER_REGISTRY.get(pid)
        if not preset:
            return False, f"Unknown provider {pid}."

        os.environ[preset.env_model_var] = cleaned
        if pid == "gemini":
            self.config.gemini_model = cleaned
        elif pid == "openai":
            self.config.openai_model = cleaned
        elif pid == "custom":
            self.config.ai_model = cleaned
            os.environ["AI_MODEL"] = cleaned

        if persist:
            self._write_env(preset.env_model_var, cleaned)
        return True, f"Updated {preset.display_name} model to {cleaned}."

    def configure_provider_credentials(
        self,
        provider_name: str,
        api_key: str = "",
        model: str = "",
        base_url: str = "",
        activate: bool = True,
        persist: bool = True,
    ) -> tuple[bool, str]:
        """Save and immediately hot-load credentials for any supported or custom AI API."""
        pid = canonicalize_provider(provider_name)
        preset = PROVIDER_REGISTRY.get(pid)
        if not preset:
            known = ", ".join(PROVIDER_REGISTRY.keys())
            return False, f"Unknown provider '{provider_name}'. Supported: {known}."

        cleaned_key = api_key.strip()
        cleaned_model = model.strip() or preset.default_model
        cleaned_url = base_url.strip()

        if preset.requires_api_key and not cleaned_key:
            return False, f"{preset.display_name} requires an API key."
        if pid == "custom" and not cleaned_url:
            return False, "Custom provider requires a base URL (e.g. https://api.example.com/v1)."

        if cleaned_key:
            os.environ[preset.env_key_var] = cleaned_key
            if pid == "gemini":
                self.config.gemini_api_key = cleaned_key
            elif pid == "openai":
                self.config.openai_api_key = cleaned_key
            elif pid == "custom":
                self.config.ai_api_key = cleaned_key
            if persist:
                self._write_env(preset.env_key_var, cleaned_key)

        if cleaned_model and preset.env_model_var:
            os.environ[preset.env_model_var] = cleaned_model
            if pid == "gemini":
                self.config.gemini_model = cleaned_model
            elif pid == "openai":
                self.config.openai_model = cleaned_model
            elif pid == "custom":
                self.config.ai_model = cleaned_model
            if persist:
                self._write_env(preset.env_model_var, cleaned_model)

        if cleaned_url and preset.env_base_url_var:
            os.environ[preset.env_base_url_var] = cleaned_url
            if pid == "custom":
                self.config.ai_base_url = cleaned_url
            if persist:
                self._write_env(preset.env_base_url_var, cleaned_url)
        elif pid in ("ollama", "lmstudio"):
            os.environ[f"JARVIS_{pid.upper()}_ENABLED"] = "true"
            if persist:
                self._write_env(f"JARVIS_{pid.upper()}_ENABLED", "true")

        if activate:
            self.config.ai_provider = pid
            os.environ["JARVIS_AI_PROVIDER"] = pid
            if persist:
                self._write_env("JARVIS_AI_PROVIDER", pid)

        self._gemini_clients.clear()
        self._openai_clients.clear()
        return True, f"Configured and activated {preset.display_name} (model: {cleaned_model or 'default'})."

    @staticmethod
    def _write_env(key: str, value: str, env_path: Path = PROJECT_ROOT / ".env") -> None:
        env_path.parent.mkdir(parents=True, exist_ok=True)
        if not env_path.exists():
            env_path.write_text("", encoding="utf-8")
        set_key(str(env_path), key, value)

    def _get_gemini_client(self, api_key: str):
        if api_key not in self._gemini_clients:
            from google import genai
            from google.genai import types

            try:
                http_opts = types.HttpOptions(
                    timeout=int(max(5.0, self.config.ai_timeout_sec) * 1000)
                )
                self._gemini_clients[api_key] = genai.Client(
                    api_key=api_key,
                    http_options=http_opts,
                )
            except Exception:
                self._gemini_clients[api_key] = genai.Client(api_key=api_key)
        return self._gemini_clients[api_key]

    @staticmethod
    def _gemini_model_candidates(primary_model: str) -> list[str]:
        candidates = [
            primary_model,
            "gemini-3.5-flash-lite",
            "gemini-flash-lite-latest",
            "gemini-3.1-flash-lite",
            "gemini-3.8-flash",
        ]
        deduped: list[str] = []
        for m in candidates:
            if m and m not in deduped:
                deduped.append(m)
        return deduped

    def _get_openai_client(self, api_key: str, base_url: str):
        cache_key = (api_key, base_url)
        if cache_key not in self._openai_clients:
            from openai import OpenAI
            kwargs: dict[str, Any] = {
                "api_key": api_key or "no-key",
                "timeout": self.config.ai_timeout_sec,
            }
            if base_url:
                kwargs["base_url"] = base_url
            self._openai_clients[cache_key] = OpenAI(**kwargs)
        return self._openai_clients[cache_key]

    def _build_messages(self, system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for prev_user, prev_assistant in self._history:
            msgs.append({"role": "user", "content": prev_user})
            msgs.append({"role": "assistant", "content": prev_assistant})
        msgs.append({"role": "user", "content": user_prompt})
        return msgs

    def _call_provider_text(
        self,
        prov: ResolvedProvider,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        if prov.kind == "gemini":
            from google.genai import types

            client = self._get_gemini_client(prov.api_key)
            history_lines = []
            for prev_u, prev_a in self._history:
                history_lines.append(f"User: {prev_u}")
                history_lines.append(f"Jarvis: {prev_a}")
            history_lines.append(f"User: {user_prompt}")
            joined = "\n".join(history_lines)

            last_exc: Optional[Exception] = None
            for model_name in self._gemini_model_candidates(prov.model):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=joined,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=0.4,
                            max_output_tokens=max(1024, self.config.ai_max_tokens),
                        ),
                    )
                    text = (response.text or "").strip()
                    if text:
                        return text
                except Exception as exc:
                    last_exc = exc
                    continue
            if last_exc is not None:
                raise last_exc
            return ""

        if prov.kind == "anthropic":
            url = prov.base_url or "https://api.anthropic.com/v1/messages"
            messages: list[dict[str, str]] = []
            for prev_u, prev_a in self._history:
                messages.append({"role": "user", "content": prev_u})
                messages.append({"role": "assistant", "content": prev_a})
            messages.append({"role": "user", "content": user_prompt})

            resp = requests.post(
                url,
                headers={
                    "x-api-key": prov.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": prov.model,
                    "max_tokens": self.config.ai_max_tokens,
                    "system": system_prompt,
                    "messages": messages,
                },
                timeout=self.config.ai_timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            blocks = data.get("content", [])
            return " ".join(
                b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
            ).strip()

        # Default: OpenAI-compatible (OpenAI, Groq, OpenRouter, DeepSeek, xAI, Mistral, Ollama, LM Studio, Custom)
        client = self._get_openai_client(prov.api_key, prov.base_url)
        extra_headers = {}
        if prov.provider_id == "openrouter":
            extra_headers = {"HTTP-Referer": "https://localhost/jarvis-ai", "X-Title": "Jarvis AI"}

        kwargs: dict[str, Any] = {
            "model": prov.model,
            "messages": self._build_messages(system_prompt, user_prompt),
            "max_tokens": self.config.ai_max_tokens,
            "temperature": 0.4,
        }
        if extra_headers:
            kwargs["extra_headers"] = extra_headers
        resp = client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()

    def _call_provider_vision(
        self,
        prov: ResolvedProvider,
        jpeg_bytes: bytes,
        prompt: str,
    ) -> str:
        if prov.kind == "gemini":
            from google.genai import types

            client = self._get_gemini_client(prov.api_key)
            last_exc: Optional[Exception] = None
            for model_name in self._gemini_model_candidates(prov.model):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=[
                            types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                            prompt,
                        ],
                    )
                    text = (response.text or "").strip()
                    if text:
                        return text
                except Exception as exc:
                    last_exc = exc
                    continue
            if last_exc is not None:
                raise last_exc
            return ""

        b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
        if prov.kind == "anthropic":
            url = prov.base_url or "https://api.anthropic.com/v1/messages"
            resp = requests.post(
                url,
                headers={
                    "x-api-key": prov.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": prov.model,
                    "max_tokens": self.config.ai_max_tokens,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/jpeg",
                                        "data": b64_img,
                                    },
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                },
                timeout=self.config.ai_timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            blocks = data.get("content", [])
            return " ".join(
                b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
            ).strip()

        client = self._get_openai_client(prov.api_key, prov.base_url)
        resp = client.chat.completions.create(
            model=prov.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    ],
                }
            ],
            max_tokens=self.config.ai_max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    def respond_or_act(
        self,
        prompt: str,
        allow_actions: Optional[bool] = None,
        memory_facts: Optional[list[str]] = None,
    ) -> tuple[Optional[dict[str, Any]], str]:
        """Query configured AI provider(s); returns (action_dict_or_None, spoken_reply)."""
        candidates = self.get_candidate_providers(vision_only=False)
        if not candidates:
            return None, ""

        use_actions = self.config.ai_actions_enabled if allow_actions is None else allow_actions
        system_prompt = ACTION_SYSTEM_PROMPT if use_actions else CHAT_ONLY_SYSTEM_PROMPT
        if memory_facts:
            facts_str = "; ".join(memory_facts[-12:])
            system_prompt += f"\nKnown facts about the user: {facts_str}"

        self.last_error = ""
        for prov in candidates:
            try:
                raw_text = self._call_provider_text(prov, system_prompt, prompt)
                if not raw_text:
                    continue
                self.last_used_provider = f"{prov.provider_id}:{prov.model}"
                action_payload, spoken = parse_ai_response(raw_text)
                mem_reply = spoken or (
                    f"Executed {action_payload['action']}" if action_payload else raw_text
                )
                self._history.append((prompt, mem_reply))
                return action_payload, spoken
            except Exception as exc:
                self.last_error = f"{prov.provider_id}: {exc}"
                continue
        return None, ""

    def summarize_text(self, title: str, content: str, focus: str = "") -> str:
        """Use the active AI provider to summarize webpage or document content cleanly."""
        candidates = self.get_candidate_providers(vision_only=False)
        if not candidates:
            return ""
        trimmed = (content or "")[:7500]
        system_prompt = (
            "You are Jarvis, an executive AI analyst. Summarize the provided source clearly in "
            "3 to 5 concise spoken sentences with key facts or action items. "
            "Do not use markdown bullets, asterisks, or hashtags."
        )
        focus_line = f"\nUser focus: {focus}" if focus else ""
        prompt = f"Source: {title}{focus_line}\n\nContent:\n{trimmed}"
        for prov in candidates:
            try:
                raw = self._call_provider_text(prov, system_prompt, prompt)
                if raw:
                    self.last_used_provider = f"{prov.provider_id}:{prov.model}"
                    return re.sub(r"[*_`#]+", "", raw).strip()
            except Exception as exc:
                self.last_error = f"{prov.provider_id}: {exc}"
                continue
        return ""

    def plan_next_step(
        self,
        goal: str,
        observations: list[dict[str, Any]],
        memory_facts: Optional[list[str]] = None,
    ) -> tuple[Optional[dict[str, Any]], str]:
        """Ask the AI to choose either the next desktop tool action or the final answer."""
        candidates = self.get_candidate_providers(vision_only=False)
        if not candidates:
            return None, ""

        system_prompt = (
            ACTION_SYSTEM_PROMPT
            + "\n\nMULTI-STEP AGENT MODE:\n"
            "You can take up to 6 sequential steps to fulfill the user's goal.\n"
            "Look at Previous Steps & Observations below.\n"
            '- If another tool call is still needed, reply ONLY with JSON:\n'
            '  {"done": false, "thought": "<short reason>", "action": "<allowed_action>", "args": {...}}\n'
            '- When you have enough information or completed all requested actions, reply ONLY with JSON:\n'
            '  {"done": true, "reply": "<concise final spoken answer for the user>"}\n'
            "Never use markdown code fences."
        )
        if memory_facts:
            system_prompt += f"\nKnown facts about the user: {'; '.join(memory_facts[-12:])}"

        obs_lines = []
        for idx, step in enumerate(observations, start=1):
            obs_lines.append(
                f"Step {idx}: action={step.get('action')} args={json.dumps(step.get('args', {}), ensure_ascii=True)} "
                f"-> result={str(step.get('result', ''))[:600]}"
            )
        obs_block = "\n".join(obs_lines) if obs_lines else "(no actions run yet)"
        user_prompt = f"Goal: {goal}\n\nPrevious Steps & Observations:\n{obs_block}\n\nNext JSON:"

        for prov in candidates:
            try:
                raw = self._call_provider_text(prov, system_prompt, user_prompt)
                if not raw:
                    continue
                self.last_used_provider = f"{prov.provider_id}:{prov.model}"
                candidate = raw.strip()
                fenced = re.match(
                    r"^```(?:json)?\s*(\{.*\})\s*```$",
                    candidate,
                    flags=re.DOTALL | re.IGNORECASE,
                )
                if fenced:
                    candidate = fenced.group(1).strip()
                if candidate.startswith("{") and candidate.endswith("}"):
                    try:
                        payload = json.loads(candidate)
                        if isinstance(payload, dict):
                            if payload.get("done") is True:
                                reply = re.sub(r"[*_`#]+", "", str(payload.get("reply", "")).strip())
                                return {"done": True, "reply": reply}, reply
                            action = str(payload.get("action", "")).strip()
                            args = payload.get("args", {})
                            thought = str(payload.get("thought", "")).strip()
                            if action in SAFE_AI_ACTIONS and isinstance(args, dict):
                                return {
                                    "done": False,
                                    "thought": thought,
                                    "action": action,
                                    "args": args,
                                }, ""
                    except Exception:
                        pass
                action_payload, spoken = parse_ai_response(raw)
                if action_payload is not None:
                    return {
                        "done": False,
                        "thought": "",
                        "action": action_payload["action"],
                        "args": action_payload["args"],
                    }, ""
                return {"done": True, "reply": spoken}, spoken
            except Exception as exc:
                self.last_error = f"{prov.provider_id}: {exc}"
                continue
        return None, ""

    def describe_image(
        self,
        jpeg_bytes: bytes,
        prompt: str = "Briefly describe what you see in this webcam image in 1 to 2 spoken sentences.",
    ) -> str:
        """Analyze webcam JPEG image using the active vision-capable AI provider."""
        candidates = self.get_candidate_providers(vision_only=True)
        for prov in candidates:
            try:
                text = self._call_provider_vision(prov, jpeg_bytes, prompt)
                if text:
                    self.last_used_provider = f"{prov.provider_id}:{prov.model}"
                    return re.sub(r"[*_`#]+", "", text).strip()
            except Exception as exc:
                self.last_error = f"{prov.provider_id}: {exc}"
                continue
        return ""

    def test_connection(self, provider_id: Optional[str] = None) -> tuple[bool, str]:
        """Verify live API connectivity with a minimal ping prompt."""
        if provider_id:
            prov = self.resolve_provider(provider_id)
            if not prov:
                return False, f"Provider '{provider_id}' is not configured."
            targets = [prov]
        else:
            targets = self.get_candidate_providers()
            if not targets:
                return False, "No AI provider is configured yet."

        errors: list[str] = []
        for prov in targets:
            try:
                reply = self._call_provider_text(
                    prov,
                    "Reply with exactly two words: Jarvis ready.",
                    "ping",
                )
                if reply:
                    return True, f"{prov.display_name} ({prov.model}) responded: {reply}"
            except Exception as exc:
                errors.append(f"{prov.display_name}: {exc}")
        return False, "AI connection failed. " + " | ".join(errors)


def run_interactive_ai_setup(brain: AIBrain) -> str:
    """Interactive terminal wizard to add any AI API key/endpoint and save to .env."""
    import getpass

    ordered = list(PROVIDER_REGISTRY.values())
    print("\n" + "=" * 62)
    print("  JARVIS UNIVERSAL AI SETUP WIZARD")
    print("=" * 62)
    for idx, preset in enumerate(ordered, start=1):
        status = "configured" if brain.resolve_provider(preset.provider_id) else "not set"
        print(f"  {idx:2d}. {preset.display_name:<30} [{preset.provider_id}] ({status})")
    print("=" * 62)

    try:
        choice = input("Choose provider number or name (or press Enter to cancel): ").strip()
    except (EOFError, KeyboardInterrupt):
        return "AI setup cancelled."

    if not choice:
        return "AI setup cancelled."

    chosen_id = ""
    if choice.isdigit():
        num = int(choice)
        if 1 <= num <= len(ordered):
            chosen_id = ordered[num - 1].provider_id
    else:
        chosen_id = canonicalize_provider(choice)

    if chosen_id not in PROVIDER_REGISTRY:
        return f"Unknown provider selection: {choice}."

    preset = PROVIDER_REGISTRY[chosen_id]
    print(f"\nConfiguring {preset.display_name}:")

    base_url = ""
    if chosen_id == "custom" or chosen_id in ("ollama", "lmstudio"):
        prompt_url = f"Base URL [{preset.default_base_url or 'https://api.example.com/v1'}]: "
        entered_url = input(prompt_url).strip()
        base_url = entered_url or preset.default_base_url

    api_key = ""
    if preset.requires_api_key or chosen_id == "custom":
        key_hint = "(optional for local)" if not preset.requires_api_key else "(input hidden)"
        try:
            api_key = getpass.getpass(f"Enter {preset.env_key_var} {key_hint}: ").strip()
        except Exception:
            api_key = input(f"Enter {preset.env_key_var}: ").strip()

    default_model_hint = preset.default_model or "your-model-name"
    model = input(f"Model name [{default_model_hint}]: ").strip() or preset.default_model

    ok, msg = brain.configure_provider_credentials(
        provider_name=chosen_id,
        api_key=api_key,
        model=model,
        base_url=base_url,
        activate=True,
        persist=True,
    )
    print(msg)
    if ok:
        test_now = input("Test connection now? [y/N]: ").strip().lower()
        if test_now in ("y", "yes"):
            t_ok, t_msg = brain.test_connection(chosen_id)
            print(t_msg)
            return t_msg if t_ok else f"{msg} Warning: {t_msg}"
    return msg
