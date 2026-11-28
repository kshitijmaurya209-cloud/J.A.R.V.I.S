"""CLI entry point for Jarvis AI Desktop Assistant."""

from __future__ import annotations

import argparse
import sys

from jarvis.ai_brain import AIBrain, run_interactive_ai_setup
from jarvis.config import JarvisConfig
from jarvis.controller import JarvisApp
from jarvis.hand_gestures import TrackingMode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jarvis AI Assistant (Talking Body + Multi-AI + Voice Studio + Full System Control + Finger Tracking)"
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Run in text input mode (type commands in GUI or terminal).",
    )
    parser.add_argument(
        "--cli",
        "--no-body",
        dest="cli",
        action="store_true",
        help="Run in terminal-only mode without launching the holographic talking body window.",
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Open the camera HUD immediately on startup.",
    )
    parser.add_argument(
        "--gestures",
        action="store_true",
        help="Start finger-tracking application movement immediately on startup.",
    )
    parser.add_argument(
        "--mouse",
        action="store_true",
        help="With --gestures, start in Air Mouse mode instead of Window Move mode.",
    )
    parser.add_argument(
        "--wake-word",
        action="store_true",
        help="Require saying 'Jarvis' before voice commands.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Prefer offline Faster-Whisper speech recognition instead of Google STT.",
    )
    parser.add_argument(
        "--no-greet",
        action="store_true",
        help="Skip startup greeting.",
    )
    parser.add_argument(
        "--setup-ai",
        action="store_true",
        help="Launch interactive AI API setup wizard to configure any AI provider and exit.",
    )
    parser.add_argument(
        "--ai-provider",
        type=str,
        default="",
        help="Select AI provider for this session (e.g. auto, gemini, openai, groq, openrouter, anthropic, deepseek, ollama, custom).",
    )
    parser.add_argument(
        "--ai-model",
        type=str,
        default="",
        help="Override AI model name for this session.",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default="",
        help="Select starting voice profile (e.g. david, jarvis_deep, zira, neural_ryan, neural_aria).",
    )
    parser.add_argument(
        "--no-ai-actions",
        action="store_true",
        help="Disable AI natural-language PC action routing (chat replies only).",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable text-to-speech voice output.",
    )
    parser.add_argument(
        "--strict-permissions",
        action="store_true",
        help="Ask permission before every action (default asks only for destructive high-risk actions).",
    )
    parser.add_argument(
        "--no-permissions",
        action="store_true",
        help="Disable all permission confirmation prompts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = JarvisConfig()
    if args.wake_word:
        config.wake_word_enabled = True
    if args.offline:
        config.prefer_offline_whisper = True
    if args.ai_provider:
        config.ai_provider = args.ai_provider.strip().lower()
    if args.ai_model:
        config.ai_model = args.ai_model.strip()
    if args.voice:
        config.voice_profile = args.voice.strip().lower()
    if args.no_ai_actions:
        config.ai_actions_enabled = False
    if args.no_tts:
        config.tts_enabled = False
    if args.strict_permissions:
        config.permission_mode = "always_ask"
    elif args.no_permissions:
        config.permission_mode = "trusted"

    # Disable Tkinter GUI automatically if CLI flag passed or stdin is piped in automation
    show_gui = not args.cli and (sys.stdin is None or sys.stdin.isatty())
    if args.cli:
        config.show_body_gui = False

    if args.setup_ai:
        brain = AIBrain(config)
        run_interactive_ai_setup(brain)
        return

    app = JarvisApp(config=config)
    if args.ai_model and args.ai_provider:
        app.ai_brain.set_provider_model(args.ai_provider, args.ai_model, persist=False)
    app.run(
        text_mode=args.text,
        start_camera=args.camera,
        start_gestures=args.gestures,
        gesture_mode=TrackingMode.AIR_MOUSE if args.mouse else TrackingMode.WINDOW_MOVE,
        skip_greeting=args.no_greet,
        show_gui=show_gui,
    )


if __name__ == "__main__":
    main()
