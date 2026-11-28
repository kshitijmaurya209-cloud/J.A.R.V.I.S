"""Central configuration for Jarvis AI Desktop Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

ASSETS_DIR = PROJECT_ROOT / "assets"
MODELS_DIR = ASSETS_DIR / "models"
CAPTURES_DIR = PROJECT_ROOT / "captures"
HAND_LANDMARKER_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass
class JarvisConfig:
    """Runtime settings for Jarvis voice, AI, camera, system, and finger tracking."""

    assistant_name: str = "Jarvis"
    user_title: str = "Sir"
    speech_language: str = os.getenv("JARVIS_LANGUAGE", "en-in")
    voice_index: int = int(os.getenv("JARVIS_VOICE_INDEX", "0"))
    voice_profile: str = os.getenv("JARVIS_VOICE_PROFILE", "david")
    speech_rate: int = int(os.getenv("JARVIS_SPEECH_RATE", "185"))
    speech_pitch: int = int(os.getenv("JARVIS_SPEECH_PITCH", "0"))
    speech_volume: float = float(os.getenv("JARVIS_SPEECH_VOLUME", "1.0"))
    tts_enabled: bool = os.getenv("JARVIS_TTS_ENABLED", "true").lower() == "true"
    show_body_gui: bool = os.getenv("JARVIS_BODY_GUI", "true").lower() == "true"
    permission_mode: str = os.getenv("JARVIS_PERMISSION_MODE", "high_risk_only")

    # Wake word mode (False matches CodeWithHarry's direct command loop)
    wake_word_enabled: bool = os.getenv("JARVIS_WAKE_WORD", "false").lower() == "true"
    wake_words: tuple[str, ...] = ("jarvis", "hey jarvis", "ok jarvis")

    # Audio capture
    listen_timeout: float = 5.0
    phrase_time_limit: float = 10.0
    pause_threshold: float = 0.8
    sample_rate: int = 16000
    input_device_index: Optional[int] = (
        int(os.getenv("JARVIS_MIC_INDEX"))
        if os.getenv("JARVIS_MIC_INDEX", "").lstrip("-").isdigit()
        else None
    )
    mic_sensitivity: float = float(os.getenv("JARVIS_MIC_SENSITIVITY", "1.0"))
    prefer_offline_whisper: bool = (
        os.getenv("JARVIS_OFFLINE_WHISPER", "false").lower() == "true"
    )

    # Universal AI provider settings (supports Gemini, OpenAI, Groq, OpenRouter, Claude, DeepSeek, Ollama, Custom)
    ai_provider: str = os.getenv("JARVIS_AI_PROVIDER", os.getenv("AI_PROVIDER", "auto"))
    ai_api_key: str = os.getenv("AI_API_KEY", "")
    ai_base_url: str = os.getenv("AI_BASE_URL", "")
    ai_model: str = os.getenv("AI_MODEL", "")
    ai_actions_enabled: bool = os.getenv("JARVIS_AI_ACTIONS", "true").lower() == "true"
    ai_auto_fallback: bool = os.getenv("JARVIS_AI_AUTO_FALLBACK", "true").lower() == "true"
    ai_max_history_turns: int = int(os.getenv("JARVIS_AI_HISTORY", "8"))
    ai_max_tokens: int = int(os.getenv("JARVIS_AI_MAX_TOKENS", "220"))
    ai_timeout_sec: float = float(os.getenv("JARVIS_AI_TIMEOUT", "20"))

    # Legacy/convenience direct AI keys (also used by AIBrain)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    gemini_model: str = os.getenv("JARVIS_GEMINI_MODEL", "gemini-3.5-flash-lite")
    openai_model: str = os.getenv("JARVIS_OPENAI_MODEL", "gpt-4o-mini")

    # Local media & email (CodeWithHarry features)
    music_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("JARVIS_MUSIC_DIR", str(Path.home() / "Music"))
        )
    )
    email_sender: str = os.getenv("JARVIS_EMAIL_SENDER", "")
    email_password: str = os.getenv("JARVIS_EMAIL_PASSWORD", "")
    smtp_server: str = os.getenv("JARVIS_SMTP_SERVER", "smtp.gmail.com")
    smtp_port: int = int(os.getenv("JARVIS_SMTP_PORT", "587"))
    email_contacts: dict[str, str] = field(
        default_factory=lambda: {
            "myself": os.getenv("JARVIS_EMAIL_SENDER", ""),
        }
    )

    # Camera & Hand Tracking settings
    camera_index: int = int(os.getenv("JARVIS_CAMERA_INDEX", "0"))
    camera_width: int = 1280
    camera_height: int = 720
    mirror_camera: bool = True

    # Finger tracking calibration & smoothing
    tracking_margin_x: float = 0.14
    tracking_margin_top: float = 0.12
    tracking_margin_bottom: float = 0.22
    cursor_smoothing: float = 0.52
    cursor_deadzone_px: float = 2.5
    pinch_ratio_threshold: float = 0.46
    pinch_release_ratio: float = 0.58
    scroll_sensitivity: int = 45
    mode_switch_hold_sec: float = 0.75
    mode_switch_cooldown_sec: float = 1.5
    aero_edge_snap_px: int = 18

    def ensure_dirs(self) -> None:
        """Create captures and model directories if missing."""
        CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
