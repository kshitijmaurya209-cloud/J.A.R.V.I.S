"""CodeWithHarry-style Jarvis entrypoint exposing speak(), wishMe(), and takeCommand()."""

from __future__ import annotations

from jarvis.camera_vision import CameraVisionEngine
from jarvis.commands import CommandRouter
from jarvis.config import JarvisConfig
from jarvis.permissions import PermissionManager
from jarvis.speech import CommandListener, SpeechEngine, wish_me
from jarvis import window_manager

_config = JarvisConfig()
_config.ensure_dirs()
window_manager.enable_dpi_awareness()

_vision = CameraVisionEngine(config=_config)
_speech = SpeechEngine(
    voice_index=_config.voice_index,
    rate=_config.speech_rate,
    volume=_config.speech_volume,
    enabled=_config.tts_enabled,
    on_utterance=lambda text: _vision.set_hud_status(f"Jarvis: {text}"),
)
_vision.on_announce = lambda msg: _speech.speak(msg, block=False)
_listener = CommandListener(config=_config)
_permissions = PermissionManager(
    speak_fn=lambda msg: _speech.speak(msg, block=True),
    listen_fn=lambda: takeCommand(),
    mode=_config.permission_mode,
)


def speak(audio: str) -> None:
    """Convert text to speech (CodeWithHarry tutorial interface)."""
    _speech.speak(audio, block=True)


def wishMe() -> None:
    """Greet the user based on time of day (CodeWithHarry tutorial interface)."""
    wish_me(_speech, _config)


def takeCommand() -> str:
    """Listen to microphone (with text fallback if no mic) and return recognized query."""
    use_text = not _listener.has_microphone()
    return _listener.take_command(text_mode=use_text)


if __name__ == "__main__":
    router = CommandRouter(
        config=_config,
        vision=_vision,
        speak_fn=speak,
        listen_fn=takeCommand,
        toggle_voice_fn=_speech.toggle_voice,
        set_voice_fn=_speech.set_voice,
        permissions=_permissions,
        speech_engine=_speech,
    )
    wishMe()
    try:
        while not router.should_exit:
            query = takeCommand().lower()
            if query == "none":
                continue
            router.handle(query)
    finally:
        _vision.close_camera()
        _speech.shutdown()
