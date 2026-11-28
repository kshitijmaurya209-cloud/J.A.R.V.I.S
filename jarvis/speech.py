"""Thread-safe Voice Studio TTS (SAPI5 + pitch + Neural HD edge-tts) and Speech Recognition."""

from __future__ import annotations

import asyncio
import ctypes
import datetime
import html
import io
import os
import queue
import subprocess
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import speech_recognition as sr

from jarvis.config import JarvisConfig

try:
    import pyttsx3
except ImportError:  # pragma: no cover
    pyttsx3 = None  # type: ignore[assignment]

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover
    sd = None  # type: ignore[assignment]

try:
    import pythoncom
    import win32com.client
    WIN32_SAPI_AVAILABLE = True
except ImportError:  # pragma: no cover
    pythoncom = None  # type: ignore[assignment]
    win32com = None  # type: ignore[assignment]
    WIN32_SAPI_AVAILABLE = False

try:
    import edge_tts
    NEURAL_TTS_AVAILABLE = True
except Exception:  # pragma: no cover
    edge_tts = None  # type: ignore[assignment]
    NEURAL_TTS_AVAILABLE = False


@dataclass(frozen=True)
class VoiceProfile:
    """Selectable voice persona (offline SAPI5 or online Neural HD)."""

    profile_id: str
    display_name: str
    backend: str  # "sapi5" | "neural"
    sapi_index: int = 0
    default_pitch: int = 0
    edge_voice: str = ""


VOICE_PROFILES: dict[str, VoiceProfile] = {
    "david": VoiceProfile("david", "David (Offline Male)", "sapi5", sapi_index=0, default_pitch=0),
    "jarvis_deep": VoiceProfile("jarvis_deep", "Jarvis Deep (Offline Male)", "sapi5", sapi_index=0, default_pitch=-4),
    "zira": VoiceProfile("zira", "Zira (Offline Female)", "sapi5", sapi_index=1, default_pitch=0),
    "friday_soft": VoiceProfile("friday_soft", "Friday Soft (Offline Female)", "sapi5", sapi_index=1, default_pitch=-2),
    "neural_ryan": VoiceProfile("neural_ryan", "Jarvis HD (UK Male - Ryan)", "neural", sapi_index=0, edge_voice="en-GB-RyanNeural"),
    "neural_guy": VoiceProfile("neural_guy", "Atlas HD (US Male - Guy)", "neural", sapi_index=0, edge_voice="en-US-GuyNeural"),
    "neural_sonia": VoiceProfile("neural_sonia", "Friday HD (UK Female - Sonia)", "neural", sapi_index=1, edge_voice="en-GB-SoniaNeural"),
    "neural_aria": VoiceProfile("neural_aria", "Nova HD (US Female - Aria)", "neural", sapi_index=1, edge_voice="en-US-AriaNeural"),
    "neural_prabhat": VoiceProfile("neural_prabhat", "Arjun HD (IN Male - Prabhat)", "neural", sapi_index=0, edge_voice="en-IN-PrabhatNeural"),
    "neural_neerja": VoiceProfile("neural_neerja", "Neerja HD (IN Female - Neerja)", "neural", sapi_index=1, edge_voice="en-IN-NeerjaNeural"),
}


class SpeechEngine:
    """Dedicated TTS worker supporting offline SAPI5 (+ pitch) and Neural HD edge-tts."""

    def __init__(
        self,
        voice_index: int | JarvisConfig = 0,
        voice_profile: str = "david",
        rate: int = 185,
        pitch: int = 0,
        volume: float = 1.0,
        enabled: bool = True,
        on_utterance: Optional[Callable[[str], None]] = None,
        on_state_change: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        if isinstance(voice_index, JarvisConfig):
            cfg = voice_index
            voice_index = cfg.voice_index
            voice_profile = cfg.voice_profile
            rate = cfg.speech_rate
            pitch = cfg.speech_pitch
            volume = cfg.speech_volume
            enabled = cfg.tts_enabled
        self.voice_index = int(voice_index)
        self.voice_profile = voice_profile if voice_profile in VOICE_PROFILES else ("zira" if voice_index == 1 else "david")
        self.rate = rate
        self.pitch = max(-8, min(8, int(pitch)))
        self.volume = max(0.0, min(1.0, float(volume)))
        self.enabled = enabled
        self.on_utterance = on_utterance
        self.on_state_change = on_state_change

        self._queue: queue.Queue[Optional[dict]] = queue.Queue()
        self._ready = threading.Event()
        self._stop_event = threading.Event()
        self._speaking_active = threading.Event()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._voices_count = 0
        self.backend_name = "none"
        self._worker = threading.Thread(target=self._run_worker, daemon=True, name="JarvisTTS")
        self._worker.start()
        self._ready.wait(timeout=3.0)

    @property
    def is_speaking(self) -> bool:
        return self._speaking_active.is_set() or not self._queue.empty()

    def wait_until_idle(self, timeout: float = 20.0) -> bool:
        """Wait until queued TTS playback finishes before opening microphone capture."""
        if not self.is_speaking:
            return True
        return self._idle_event.wait(timeout=max(0.1, float(timeout)))

    def _emit_state(self, state: str, text: str = "") -> None:
        if self.on_state_change:
            try:
                self.on_state_change(state, text)
            except Exception:
                pass

    def _wpm_to_sapi_rate(self, wpm: int) -> int:
        return max(-10, min(10, int(round((wpm - 180) / 18.0))))

    def _init_sapi_com(self):
        if not WIN32_SAPI_AVAILABLE:
            return None
        try:
            sp = win32com.client.Dispatch("SAPI.SpVoice")
            voices = sp.GetVoices()
            self._voices_count = voices.Count
            if voices.Count > 0:
                idx = max(0, min(self.voice_index, voices.Count - 1))
                sp.Voice = voices.Item(idx)
                self.voice_index = idx
            sp.Rate = self._wpm_to_sapi_rate(self.rate)
            sp.Volume = max(0, min(100, int(round(self.volume * 100))))
            self.backend_name = "sapi5_com"
            return sp
        except Exception as exc:
            print(f"[TTS Warning] SAPI5 COM init failed: {exc}")
            return None

    def _init_pyttsx3(self):
        if pyttsx3 is None:
            return None
        try:
            engine = pyttsx3.init("sapi5")
        except Exception:
            try:
                engine = pyttsx3.init()
            except Exception as exc:
                print(f"[TTS Warning] pyttsx3 init failed: {exc}")
                return None
        try:
            voices = engine.getProperty("voices") or []
            self._voices_count = max(self._voices_count, len(voices))
            if voices:
                idx = max(0, min(self.voice_index, len(voices) - 1))
                engine.setProperty("voice", voices[idx].id)
                self.voice_index = idx
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            self.backend_name = "pyttsx3"
            return engine
        except Exception as exc:
            print(f"[TTS Warning] pyttsx3 config failed: {exc}")
            return None

    @staticmethod
    def _play_mp3_winmm(mp3_bytes: bytes, volume: float) -> bool:
        """Play MP3 audio via built-in Windows winmm.dll (no external SDL/pygame DLLs needed)."""
        tmp_path = ""
        alias = f"jarvis_tts_{threading.get_ident()}"
        winmm = ctypes.windll.winmm
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                tf.write(mp3_bytes)
                tmp_path = tf.name
            winmm.mciSendStringW(f"close {alias}", None, 0, None)
            err = winmm.mciSendStringW(f'open "{tmp_path}" type mpegvideo alias {alias}', None, 0, None)
            if err != 0:
                return False
            vol_1000 = max(0, min(1000, int(round(volume * 1000))))
            winmm.mciSendStringW(f"setaudio {alias} volume to {vol_1000}", None, 0, None)
            play_err = winmm.mciSendStringW(f"play {alias} wait", None, 0, None)
            winmm.mciSendStringW(f"close {alias}", None, 0, None)
            return play_err == 0
        except Exception:
            try:
                winmm.mciSendStringW(f"close {alias}", None, 0, None)
            except Exception:
                pass
            return False
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

    def _speak_neural(self, text: str, edge_voice: str) -> bool:
        if not NEURAL_TTS_AVAILABLE or not edge_voice:
            return False
        rate_pct = int(round(((self.rate - 180) / 180.0) * 60.0))
        rate_pct = max(-50, min(80, rate_pct))
        rate_str = f"{rate_pct:+d}%"
        pitch_hz = max(-30, min(30, self.pitch * 3))
        pitch_str = f"{pitch_hz:+d}Hz"

        async def _synth() -> bytes:
            comm = edge_tts.Communicate(text, voice=edge_voice, rate=rate_str, pitch=pitch_str)
            chunks: list[bytes] = []
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    chunks.append(chunk["data"])
            return b"".join(chunks)

        try:
            mp3_bytes = asyncio.run(_synth())
            if not mp3_bytes:
                return False
            if self._play_mp3_winmm(mp3_bytes, self.volume):
                self.backend_name = "edge_neural"
                return True
            return False
        except Exception:
            return False

    def _speak_sapi_with_pitch(self, sapi, text: str) -> None:
        if self.pitch == 0:
            sapi.Speak(text)
            return
        try:
            escaped = html.escape(text)
            xml_text = f'<pitch absmiddle="{self.pitch}">{escaped}</pitch>'
            sapi.Speak(xml_text, 8)  # SVSFIsXML = 8
        except Exception:
            sapi.Speak(text)

    def _speak_powershell_fallback(self, text: str) -> None:
        safe = text.replace("'", "''")
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Speak('{safe}')"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            timeout=25,
            check=False,
        )

    def _run_worker(self) -> None:
        if pythoncom is not None:
            try:
                pythoncom.CoInitialize()
            except Exception:
                pass

        sapi = self._init_sapi_com()
        pyt_engine = None if sapi is not None else self._init_pyttsx3()
        self._ready.set()

        try:
            while not self._stop_event.is_set():
                try:
                    item = self._queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                if item is None:
                    break

                done_event: Optional[threading.Event] = item.get("done")
                try:
                    if "rate" in item:
                        self.rate = max(90, min(320, int(item["rate"])))
                        if sapi is not None:
                            sapi.Rate = self._wpm_to_sapi_rate(self.rate)
                        elif pyt_engine is not None:
                            pyt_engine.setProperty("rate", self.rate)

                    if "pitch" in item:
                        self.pitch = max(-8, min(8, int(item["pitch"])))

                    if "volume" in item:
                        self.volume = max(0.0, min(1.0, float(item["volume"])))
                        if sapi is not None:
                            sapi.Volume = max(0, min(100, int(round(self.volume * 100))))
                        elif pyt_engine is not None:
                            pyt_engine.setProperty("volume", self.volume)

                    if "profile" in item:
                        pid = str(item["profile"])
                        if pid in VOICE_PROFILES:
                            prof = VOICE_PROFILES[pid]
                            self.voice_profile = pid
                            self.voice_index = prof.sapi_index
                            if prof.backend == "sapi5":
                                self.pitch = prof.default_pitch
                            item["voice_index"] = prof.sapi_index

                    if "voice_index" in item:
                        req_idx = int(item["voice_index"])
                        if sapi is not None:
                            voices = sapi.GetVoices()
                            if voices.Count > 0:
                                idx = max(0, min(req_idx, voices.Count - 1))
                                sapi.Voice = voices.Item(idx)
                                self.voice_index = idx
                        elif pyt_engine is not None:
                            voices = pyt_engine.getProperty("voices") or []
                            if voices:
                                idx = max(0, min(req_idx, len(voices) - 1))
                                pyt_engine.setProperty("voice", voices[idx].id)
                                self.voice_index = idx

                    text = str(item.get("text") or "")
                    if text and self.enabled:
                        self._idle_event.clear()
                        self._speaking_active.set()
                        self._emit_state("speaking_start", text)
                        try:
                            spoken_ok = False
                            prof = VOICE_PROFILES.get(self.voice_profile)
                            if prof and prof.backend == "neural":
                                spoken_ok = self._speak_neural(text, prof.edge_voice)

                            if not spoken_ok and sapi is not None:
                                try:
                                    self._speak_sapi_with_pitch(sapi, text)
                                    self.backend_name = "sapi5_com"
                                    spoken_ok = True
                                except Exception as exc:
                                    print(f"[TTS Warning] SAPI Speak failed ({exc}); reinitializing...")
                                    sapi = self._init_sapi_com()
                                    if sapi is not None:
                                        try:
                                            self._speak_sapi_with_pitch(sapi, text)
                                            spoken_ok = True
                                        except Exception:
                                            pass
                            if not spoken_ok:
                                if pyt_engine is None:
                                    pyt_engine = self._init_pyttsx3()
                                if pyt_engine is not None:
                                    try:
                                        pyt_engine.say(text)
                                        pyt_engine.runAndWait()
                                        spoken_ok = True
                                    except Exception as exc:
                                        print(f"[TTS Warning] pyttsx3 failed ({exc}); using PowerShell TTS fallback.")
                                        pyt_engine = None
                            if not spoken_ok:
                                try:
                                    self._speak_powershell_fallback(text)
                                except Exception as exc:
                                    print(f"[TTS Error] All speech backends failed: {exc}")
                        finally:
                            self._speaking_active.clear()
                            if self._queue.empty():
                                self._idle_event.set()
                            self._emit_state("speaking_end", text)
                finally:
                    if done_event is not None:
                        done_event.set()
                    if not self._speaking_active.is_set() and self._queue.empty():
                        self._idle_event.set()
        finally:
            if pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def speak(self, text: str, block: bool = True) -> None:
        """Speak text aloud and print it cleanly to the terminal."""
        cleaned = (text or "").strip()
        if not cleaned:
            return
        print(f"Jarvis: {cleaned}")
        if self.on_utterance:
            try:
                self.on_utterance(cleaned)
            except Exception:
                pass
        if not self.enabled:
            return
        self._idle_event.clear()
        done_event = threading.Event() if block else None
        self._queue.put({"text": cleaned, "done": done_event})
        if done_event is not None:
            done_event.wait(timeout=45.0)

    def set_voice(self, index: int) -> int:
        """Switch SAPI voice index (0=male, 1=female on standard Windows)."""
        done_event = threading.Event()
        self._queue.put({"voice_index": index, "done": done_event})
        done_event.wait(timeout=2.0)
        return self.voice_index

    def set_voice_profile(self, profile_id: str) -> tuple[bool, str]:
        """Switch to a named offline or neural voice persona."""
        key = profile_id.strip().lower()
        if key not in VOICE_PROFILES:
            for pid, prof in VOICE_PROFILES.items():
                if key in prof.display_name.lower() or key == pid:
                    key = pid
                    break
        if key not in VOICE_PROFILES:
            return False, f"Unknown voice profile '{profile_id}'."
        done_event = threading.Event()
        self._queue.put({"profile": key, "done": done_event})
        done_event.wait(timeout=2.0)
        prof = VOICE_PROFILES[key]
        return True, f"Voice changed to {prof.display_name}."

    def set_rate(self, rate_wpm: int) -> int:
        """Adjust TTS speech rate in words per minute (90..320)."""
        done_event = threading.Event()
        self._queue.put({"rate": rate_wpm, "done": done_event})
        done_event.wait(timeout=2.0)
        return self.rate

    def set_pitch(self, pitch_steps: int) -> int:
        """Adjust TTS pitch (-8 to +8)."""
        done_event = threading.Event()
        self._queue.put({"pitch": pitch_steps, "done": done_event})
        done_event.wait(timeout=2.0)
        return self.pitch

    def set_volume(self, volume: float) -> float:
        """Adjust TTS volume (0.0 to 1.0)."""
        done_event = threading.Event()
        self._queue.put({"volume": volume, "done": done_event})
        done_event.wait(timeout=2.0)
        return self.volume

    def toggle_voice(self) -> int:
        """Cycle through available system TTS voices."""
        count = max(2, self._voices_count)
        next_idx = (self.voice_index + 1) % count
        return self.set_voice(next_idx)

    @staticmethod
    def list_profiles() -> list[VoiceProfile]:
        return list(VOICE_PROFILES.values())

    def shutdown(self) -> None:
        self._stop_event.set()
        self._queue.put(None)
        self._worker.join(timeout=2.0)


def wish_me(speaker: SpeechEngine, config: JarvisConfig) -> None:
    """CodeWithHarry-style time-aware startup greeting."""
    hour = datetime.datetime.now().hour
    if 0 <= hour < 12:
        greeting = "Good Morning!"
    elif 12 <= hour < 18:
        greeting = "Good Afternoon!"
    else:
        greeting = "Good Evening!"

    speaker.speak(greeting)
    speaker.speak(
        f"I am {config.assistant_name}, {config.user_title}. Please tell me how may I help you?"
    )


class CommandListener:
    """Voice command listener supporting PyAudio, sounddevice (adaptive mic & resample), Whisper, and text mode."""

    def __init__(
        self,
        config: JarvisConfig,
        on_state_change: Optional[Callable[[str, str], None]] = None,
        on_audio_level: Optional[Callable[[float], None]] = None,
        on_diagnostic: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self.on_state_change = on_state_change
        self.on_audio_level = on_audio_level
        self.on_diagnostic = on_diagnostic
        self.recognizer = sr.Recognizer()
        self.recognizer.pause_threshold = config.pause_threshold
        self.recognizer.dynamic_energy_threshold = True
        self._pyaudio_available = self._check_pyaudio()
        self._whisper_model = None
        self._ambient_rms = 24.0
        self._calibrated = False
        self.device_index: Optional[int] = getattr(config, "input_device_index", None)
        self.sensitivity: float = max(0.4, min(3.5, float(getattr(config, "mic_sensitivity", 1.0))))
        self._abort_event = threading.Event()
        self._last_diag_at = 0.0

    def abort_capture(self) -> None:
        """Interrupt any in-progress microphone capture immediately."""
        self._abort_event.set()

    def _emit_diag(self, message: str, min_interval_sec: float = 8.0) -> None:
        now = time.monotonic()
        if now - self._last_diag_at < min_interval_sec:
            return
        self._last_diag_at = now
        if self.on_diagnostic:
            try:
                self.on_diagnostic(message)
            except Exception:
                pass

    def _emit_state(self, state: str, text: str = "") -> None:
        if self.on_state_change:
            try:
                self.on_state_change(state, text)
            except Exception:
                pass

    @staticmethod
    def _check_pyaudio() -> bool:
        try:
            import pyaudio  # noqa: F401
            return True
        except Exception:
            return False

    def list_input_devices(self) -> list[tuple[Optional[int], str]]:
        """List available microphone input devices as (device_index_or_None, label)."""
        out: list[tuple[Optional[int], str]] = [(None, "System Default Mic")]
        if sd is None:
            return out
        try:
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
            mme_idx = 0
            for idx, ha in enumerate(hostapis):
                if "mme" in str(ha.get("name", "")).lower():
                    mme_idx = idx
                    break
            seen_names: set[str] = set()
            for idx, dev in enumerate(devices):
                if int(dev.get("max_input_channels", 0)) <= 0:
                    continue
                name = str(dev.get("name", "")).strip()
                low = name.lower()
                if any(skip in low for skip in ("sound mapper", "primary sound capture", "stereo mix")):
                    continue
                # Prefer MME entries to avoid duplicate DirectSound/WDM aliases
                if int(dev.get("hostapi", 0)) != mme_idx:
                    continue
                if name in seen_names:
                    continue
                seen_names.add(name)
                out.append((idx, f"[{idx}] {name}"))
        except Exception:
            pass
        return out

    def set_input_device(self, device_or_name: Optional[int | str]) -> str:
        """Select active microphone input device by index, name substring, or None (default)."""
        if device_or_name is None or (isinstance(device_or_name, str) and device_or_name.strip().lower() in ("default", "system default", "auto", "none")):
            self.device_index = None
            self._calibrated = False
            return "Microphone switched to System Default Mic."

        target_idx: Optional[int] = None
        if isinstance(device_or_name, int):
            target_idx = device_or_name
        else:
            raw = str(device_or_name).strip()
            if raw.isdigit():
                target_idx = int(raw)
            else:
                low = raw.lower()
                for idx, label in self.list_input_devices():
                    if idx is not None and low in label.lower():
                        target_idx = idx
                        break

        if target_idx is None:
            return f"Could not find microphone matching '{device_or_name}'."

        if sd is not None:
            try:
                info = sd.query_devices(target_idx, "input")
                name = str(info.get("name", f"Device {target_idx}"))
                self.device_index = int(target_idx)
                self._calibrated = False
                return f"Microphone switched to {name} (device {target_idx})."
            except Exception as exc:
                return f"Microphone device {target_idx} could not be opened: {exc}"

        self.device_index = int(target_idx)
        self._calibrated = False
        return f"Microphone switched to device {target_idx}."

    def set_sensitivity(self, sensitivity: float) -> float:
        """Adjust speech trigger sensitivity multiplier (0.4 to 3.5; higher picks up softer speech)."""
        self.sensitivity = max(0.4, min(3.5, float(sensitivity)))
        return self.sensitivity

    def probe_mic_level(self, duration_sec: float = 0.6) -> tuple[bool, float, str]:
        """Briefly sample the active microphone and report RMS energy."""
        if sd is None:
            return False, 0.0, "sounddevice backend is not installed."
        try:
            dev = self.device_index
            info = sd.query_devices(dev, "input") if dev is not None else sd.query_devices(kind="input")
            sr_rate, ch = self._pick_stream_params(dev, info)
            samples = max(400, int(sr_rate * max(0.2, duration_sec)))
            rec = sd.rec(samples, samplerate=sr_rate, channels=ch, dtype="int16", device=dev)
            sd.wait()
            mono = rec[:, 0] if rec.ndim > 1 else rec
            rms = float(np.sqrt(np.mean(mono.astype(np.float32) ** 2)))
            name = str(info.get("name", "Default Mic"))
            return True, rms, f"Mic '{name}' active (idle/signal RMS {rms:.1f})."
        except Exception as exc:
            return False, 0.0, f"Mic test failed: {exc}"

    def _pick_stream_params(self, dev: Optional[int], info: dict) -> tuple[int, int]:
        max_ch = max(1, int(info.get("max_input_channels", 1)))
        preferred_sr = int(self.config.sample_rate)
        native_sr = int(round(float(info.get("default_samplerate", 44100) or 44100)))
        for sr_try in (preferred_sr, native_sr, 44100, 48000):
            for ch_try in (1, min(2, max_ch)):
                try:
                    sd.check_input_settings(device=dev, samplerate=sr_try, channels=ch_try, dtype="int16")
                    return sr_try, ch_try
                except Exception:
                    continue
        return preferred_sr, 1

    def has_microphone(self) -> bool:
        """Return True if at least one input audio device can be accessed."""
        if sd is not None:
            try:
                info = (
                    sd.query_devices(self.device_index, "input")
                    if self.device_index is not None
                    else sd.query_devices(kind="input")
                )
                if info and info.get("max_input_channels", 0) > 0:
                    return True
            except Exception:
                if self.device_index is not None:
                    try:
                        info = sd.query_devices(kind="input")
                        if info and info.get("max_input_channels", 0) > 0:
                            self.device_index = None
                            return True
                    except Exception:
                        pass
        if self._pyaudio_available:
            try:
                names = sr.Microphone.list_microphone_names()
                if names:
                    return True
            except Exception:
                pass
        return False

    def _capture_with_pyaudio(self) -> Optional[sr.AudioData]:
        with sr.Microphone() as source:
            print("Listening...")
            if not self._calibrated:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                self._calibrated = True
            return self.recognizer.listen(
                source,
                timeout=self.config.listen_timeout,
                phrase_time_limit=self.config.phrase_time_limit,
            )

    @staticmethod
    def _downsample_to_16k(mono_i16: np.ndarray, src_rate: int, target_rate: int = 16000) -> np.ndarray:
        if src_rate == target_rate or len(mono_i16) == 0:
            return mono_i16.astype(np.int16, copy=False)
        out_len = max(1, int(round(len(mono_i16) * float(target_rate) / float(src_rate))))
        x_old = np.linspace(0.0, 1.0, num=len(mono_i16), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        interp = np.interp(x_new, x_old, mono_i16.astype(np.float32))
        return np.clip(interp, -32768.0, 32767.0).astype(np.int16)

    def _capture_with_sounddevice(self) -> Optional[sr.AudioData]:
        if sd is None:
            raise RuntimeError("Neither sounddevice nor PyAudio is available.")

        dev = self.device_index
        try:
            info = sd.query_devices(dev, "input") if dev is not None else sd.query_devices(kind="input")
        except Exception:
            dev = None
            self.device_index = None
            info = sd.query_devices(kind="input")

        sr_rate, channels = self._pick_stream_params(dev, info)
        block_dur = 0.08
        block_samples = max(256, int(sr_rate * block_dur))

        print(f"Listening ({info.get('name', 'Default Mic')})...")
        frames: list[np.ndarray] = []
        speech_started = False
        silence_sec = 0.0
        elapsed_sec = 0.0
        cal_rmss: list[float] = []

        with sd.InputStream(
            samplerate=sr_rate,
            channels=channels,
            dtype="int16",
            blocksize=block_samples,
            device=dev,
        ) as stream:
            try:
                # Quick 0.24s non-blocking calibration on initial blocks
                if not self._calibrated:
                    for _ in range(3):
                        if self._abort_event.is_set():
                            return None
                        chunk, _ = stream.read(block_samples)
                        mono = chunk.mean(axis=1) if chunk.ndim > 1 and chunk.shape[1] > 1 else chunk.reshape(-1)
                        cal_rmss.append(float(np.sqrt(np.mean(mono.astype(np.float32) ** 2))))
                    if cal_rmss:
                        base_rms = float(np.percentile(cal_rmss, 40))
                        self._ambient_rms = max(18.0, min(420.0, base_rms * 2.2))
                        self._calibrated = True

                while elapsed_sec < self.config.phrase_time_limit + self.config.listen_timeout:
                    if self._abort_event.is_set():
                        return None
                    chunk, _ = stream.read(block_samples)
                    elapsed_sec += block_dur
                    mono = chunk.mean(axis=1) if chunk.ndim > 1 and chunk.shape[1] > 1 else chunk.reshape(-1)
                    rms = float(np.sqrt(np.mean(mono.astype(np.float32) ** 2)))

                    eff_thresh = max(14.0, self._ambient_rms / max(0.4, self.sensitivity))

                    if self.on_audio_level is not None:
                        norm_lvl = max(
                            0.0,
                            min(1.0, (rms - eff_thresh * 0.25) / max(180.0, eff_thresh * 5.0)),
                        )
                        try:
                            self.on_audio_level(norm_lvl)
                        except Exception:
                            pass

                    if rms > eff_thresh:
                        if not speech_started:
                            speech_started = True
                        silence_sec = 0.0
                        frames.append(mono.astype(np.int16, copy=True))
                    elif speech_started:
                        frames.append(mono.astype(np.int16, copy=True))
                        silence_sec += block_dur
                        if silence_sec >= self.config.pause_threshold:
                            break
                    else:
                        # Gradually relax threshold downward when room is quieter than initial calibration
                        if rms * 2.2 < self._ambient_rms:
                            self._ambient_rms = max(18.0, self._ambient_rms * 0.92 + (rms * 2.2) * 0.08)
                        if elapsed_sec >= self.config.listen_timeout:
                            return None
            finally:
                if self.on_audio_level is not None:
                    try:
                        self.on_audio_level(0.0)
                    except Exception:
                        pass

        if not frames or not speech_started or self._abort_event.is_set():
            return None

        pcm_mono = np.concatenate(frames, axis=0)
        target_sr = 16000
        pcm_16k = self._downsample_to_16k(pcm_mono, sr_rate, target_sr)

        # Normalize quiet mics gently before speech recognition so normal speaking carries cleanly
        peak = float(np.max(np.abs(pcm_16k))) if len(pcm_16k) else 0.0
        if 80.0 < peak < 4500.0:
            gain = min(7.0, 14000.0 / peak)
            pcm_16k = np.clip(pcm_16k.astype(np.float32) * gain, -32768.0, 32767.0).astype(np.int16)

        return sr.AudioData(pcm_16k.tobytes(), target_sr, 2)

    def _transcribe_whisper(self, audio: sr.AudioData) -> str:
        from faster_whisper import WhisperModel

        if self._whisper_model is None:
            self._whisper_model = WhisperModel("base.en", device="cpu", compute_type="int8")

        wav_bytes = audio.get_wav_data(convert_rate=16000, convert_width=2)
        buf = io.BytesIO(wav_bytes)
        with wave.open(buf, "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self._whisper_model.transcribe(pcm, beam_size=1)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def take_command(self, text_mode: bool = False) -> str:
        """Capture microphone audio (or console input in text mode) and recognize speech."""
        if text_mode:
            try:
                query = input("\nYou (text): ").strip()
                return query if query else "None"
            except (EOFError, KeyboardInterrupt):
                return "exit"

        self._abort_event.clear()
        self._emit_state("listening_start", "")
        try:
            if sd is not None:
                audio = self._capture_with_sounddevice()
            elif self._pyaudio_available:
                audio = self._capture_with_pyaudio()
            else:
                raise RuntimeError("No audio capture backend is available.")
        except sr.WaitTimeoutError:
            self._emit_state("listening_end", "")
            return "None"
        except Exception as exc:
            msg = f"Microphone capture error: {exc}"
            print(f"[Audio Warning]: {exc}")
            self._emit_diag(msg, min_interval_sec=12.0)
            self._emit_state("listening_end", "")
            return "None"

        if audio is None or self._abort_event.is_set():
            self._emit_state("listening_end", "")
            return "None"

        try:
            self._emit_state("thinking", "Recognizing speech...")
            print("Recognizing...")
            if self.config.prefer_offline_whisper:
                query = self._transcribe_whisper(audio)
            else:
                query = self.recognizer.recognize_google(audio, language=self.config.speech_language)
            print(f"User said: {query}\n")
            return query
        except sr.UnknownValueError:
            print("Say that again please...")
            return "None"
        except sr.RequestError as exc:
            try:
                query = self._transcribe_whisper(audio)
                if query:
                    print(f"User said (offline whisper): {query}\n")
                    return query
            except Exception:
                pass
            print("Speech service unavailable; say that again please...")
            self._emit_diag(
                f"Speech recognition service unavailable ({exc}); check internet or select a different mic.",
                min_interval_sec=15.0,
            )
            return "None"
        except Exception as exc:
            print(f"Say that again please... ({exc})")
            return "None"
        finally:
            self._emit_state("listening_end", "")


def strip_wake_word(query: str, wake_words: tuple[str, ...]) -> Optional[str]:
    """Return command without wake word if query starts with or contains wake word, else None."""
    lower = query.lower().strip()
    for word in sorted(wake_words, key=len, reverse=True):
        if lower == word:
            return ""
        if lower.startswith(f"{word} "):
            return lower[len(word):].strip()
        if lower.startswith(f"{word}, "):
            return lower[len(word) + 2:].strip()
    return None
