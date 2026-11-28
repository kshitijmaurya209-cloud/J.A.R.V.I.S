"""Unit tests for universal multi-AI provider support, failover, vision, and smart action routing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from jarvis.ai_brain import AIBrain, canonicalize_provider, parse_ai_response
from jarvis.commands import CommandRouter
from jarvis.config import JarvisConfig


def _clear_ai_env(monkeypatch) -> None:
    env_vars = [
        "JARVIS_AI_PROVIDER", "AI_PROVIDER", "AI_API_KEY", "AI_BASE_URL", "AI_MODEL",
        "GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "XAI_API_KEY", "MISTRAL_API_KEY",
        "PERPLEXITY_API_KEY", "TOGETHER_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_MODEL",
        "JARVIS_OLLAMA_ENABLED", "LMSTUDIO_BASE_URL", "JARVIS_LMSTUDIO_ENABLED",
    ]
    for name in env_vars:
        monkeypatch.delenv(name, raising=False)


def test_canonicalize_provider_aliases() -> None:
    assert canonicalize_provider("Claude") == "anthropic"
    assert canonicalize_provider("Grok") == "xai"
    assert canonicalize_provider("ChatGPT") == "openai"
    assert canonicalize_provider("Google") == "gemini"
    assert canonicalize_provider("Local") == "ollama"
    assert canonicalize_provider("AUTO") == "auto"


def test_parse_ai_response_actions_and_safety() -> None:
    action, reply = parse_ai_response('{"action": "set_volume", "args": {"percent": 40}, "reply": "Done."}')
    assert action == {"action": "set_volume", "args": {"percent": 40}, "reply": "Done."}
    assert reply == "Done."

    fenced_action, _ = parse_ai_response('```json\n{"action": "take_photo", "args": {}}\n```')
    assert fenced_action == {"action": "take_photo", "args": {}, "reply": ""}

    # Unknown/disallowed actions must never pass action allowlist
    blocked, _ = parse_ai_response('{"action": "format_c_drive", "args": {}}')
    assert blocked is None

    plain_action, spoken = parse_ai_response("**Python** is a `high-level` language.")
    assert plain_action is None
    assert spoken == "Python is a high-level language."


def test_configure_any_provider_and_custom_endpoint(monkeypatch, tmp_path: Path) -> None:
    _clear_ai_env(monkeypatch)
    cfg = JarvisConfig(gemini_api_key="", openai_api_key="", ai_provider="auto")
    brain = AIBrain(cfg)
    # Test real _write_env into isolated temp file
    env_file = tmp_path / ".env"
    AIBrain._write_env("TEST_KEY", "abc123", env_path=env_file)
    assert "TEST_KEY=" in env_file.read_text(encoding="utf-8")

    ok, msg = brain.configure_provider_credentials(
        "groq", api_key="gsk_test_123456", model="llama-3.3-70b-versatile", persist=False
    )
    assert ok is True
    assert "Groq" in msg

    ok_custom, msg_custom = brain.configure_provider_credentials(
        "custom",
        api_key="sk_custom_999",
        model="my-fast-model",
        base_url="https://llm.local.test/v1",
        activate=True,
        persist=False,
    )
    assert ok_custom is True
    assert "Custom" in msg_custom
    cands = brain.get_candidate_providers()
    assert [c.provider_id for c in cands] == ["custom", "groq"]


def test_failover_history_and_vision_selection(monkeypatch) -> None:
    _clear_ai_env(monkeypatch)
    cfg = JarvisConfig(gemini_api_key="gem_key", openai_api_key="oai_key", ai_provider="auto", ai_auto_fallback=True)
    brain = AIBrain(cfg)
    brain.configure_provider_credentials("groq", api_key="groq_key", activate=False, persist=False)

    calls: list[str] = []

    def fake_text(prov, _sys, _user):
        calls.append(prov.provider_id)
        if prov.provider_id == "groq":
            raise RuntimeError("429 rate limit")
        return "Here is the answer."

    monkeypatch.setattr(brain, "_call_provider_text", fake_text)
    action, spoken = brain.respond_or_act("Explain gravity briefly")
    assert action is None
    assert spoken == "Here is the answer."
    assert calls == ["groq", "gemini"]
    assert brain.last_used_provider.startswith("gemini:")
    assert len(brain._history) == 1

    # Vision skips text-only groq automatically
    vision_calls: list[str] = []

    def fake_vision(prov, _img, _prompt):
        vision_calls.append(prov.provider_id)
        return "I see a person at a desk."

    monkeypatch.setattr(brain, "_call_provider_vision", fake_vision)
    desc = brain.describe_image(b"fake_jpeg")
    assert desc == "I see a person at a desk."
    assert vision_calls == ["gemini"]

    brain.clear_history()
    assert len(brain._history) == 0


def test_command_router_inline_ai_setup_and_smart_actions(monkeypatch) -> None:
    _clear_ai_env(monkeypatch)
    cfg = JarvisConfig(gemini_api_key="", openai_api_key="", ai_provider="auto")
    brain = AIBrain(cfg)
    monkeypatch.setattr(AIBrain, "_write_env", staticmethod(lambda k, v, env_path=None: None))

    vision = MagicMock()
    spoken: list[str] = []
    answers = iter(["no"])
    router = CommandRouter(
        config=cfg,
        vision=vision,
        speak_fn=spoken.append,
        listen_fn=lambda: next(answers, "no"),
        ai_brain=brain,
    )

    # Inline key insertion must preserve exact case of key & model
    res = router.handle("set api key groq gsk_CaseSensitiveKey99 llama-3.1-8b-instant")
    assert "Groq" in res
    assert brain.resolve_provider("groq").api_key == "gsk_CaseSensitiveKey99"
    assert brain.resolve_provider("groq").model == "llama-3.1-8b-instant"

    # Everyday AI smart actions run immediately in default high_risk_only mode
    monkeypatch.setattr(
        brain,
        "respond_or_act",
        lambda prompt, **kwargs: ({"action": "set_brightness", "args": {"percent": 35}, "reply": ""}, ""),
    )
    monkeypatch.setattr("jarvis.commands.system_control.set_brightness", lambda p: f"Brightness set to {p} percent.")
    out = router.handle("could you dim my display down to thirty five")
    assert out == "Brightness set to 35 percent."

    # High-risk AI actions still require confirmation
    monkeypatch.setattr(
        brain,
        "respond_or_act",
        lambda prompt, **kwargs: ({"action": "delete_path", "args": {"path": "C:/temp/test.txt"}, "reply": ""}, ""),
    )
    denied = router.handle("delete test.txt")
    assert denied == "Action cancelled."

    assert "Groq" in router.handle("ai status")
    assert "Cleared AI conversation history" in router.handle("clear chat")
