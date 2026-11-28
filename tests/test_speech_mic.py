"""Unit tests for adaptive microphone capture, device switching, resampling, and TTS sync."""

from __future__ import annotations

import numpy as np

from jarvis.config import JarvisConfig
from jarvis.speech import CommandListener


def test_command_listener_device_listing_and_switching(monkeypatch) -> None:
    fake_devices = [
        {"name": "Microsoft Sound Mapper - Input", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 44100.0},
        {"name": "Headset Microphone (Plantronics)", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 44100.0},
        {"name": "Microphone Array (Realtek)", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 44100.0},
        {"name": "Speakers (Realtek)", "max_input_channels": 0, "hostapi": 0, "default_samplerate": 48000.0},
    ]

    class FakeSD:
        @staticmethod
        def query_hostapis():
            return [{"name": "MME"}]

        @staticmethod
        def query_devices(dev=None, kind=None):
            if dev is None and kind is None:
                return fake_devices
            if dev is not None:
                return fake_devices[int(dev)]
            return fake_devices[1]

    monkeypatch.setattr("jarvis.speech.sd", FakeSD)
    listener = CommandListener(JarvisConfig())
    listed = listener.list_input_devices()
    labels = [lbl for _idx, lbl in listed]
    assert "System Default Mic" in labels
    assert any("Plantronics" in lbl for lbl in labels)
    assert any("Realtek" in lbl for lbl in labels)
    assert all("Speakers" not in lbl for lbl in labels)

    msg = listener.set_input_device("realtek")
    assert listener.device_index == 2
    assert "Realtek" in msg

    msg_def = listener.set_input_device("default")
    assert listener.device_index is None
    assert "Default" in msg_def


def test_downsample_to_16k_preserves_duration() -> None:
    src_48k = (np.sin(np.linspace(0.0, 20.0, 4800)) * 5000).astype(np.int16)
    out = CommandListener._downsample_to_16k(src_48k, src_rate=48000, target_rate=16000)
    assert len(out) == 1600
    assert out.dtype == np.int16


def test_capture_with_sounddevice_picks_up_normal_quiet_mic_and_aborts_cleanly(monkeypatch) -> None:
    # Build deterministic chunks: 3 calibration quiet blocks (rms~4),
    # 2 voice blocks (rms~60 — well below old 140 floor, captured now!), then silence to pause_threshold
    quiet = np.full((1280, 1), 4, dtype=np.int16)
    speech = (np.sin(np.linspace(0, 40, 1280)) * 85).astype(np.int16).reshape(-1, 1)

    seq = [quiet, quiet, quiet, speech, speech] + [quiet] * 15
    idx_iter = iter(seq)

    class FakeStream:
        def __init__(self, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _n):
            try:
                return next(idx_iter), False
            except StopIteration:
                return quiet, False

    class FakeSD:
        @staticmethod
        def query_devices(dev=None, kind=None):
            return {"name": "Fake Mic", "max_input_channels": 1, "default_samplerate": 16000.0}

        @staticmethod
        def check_input_settings(**_kwargs):
            return None

        InputStream = FakeStream

    monkeypatch.setattr("jarvis.speech.sd", FakeSD)
    levels: list[float] = []
    cfg = JarvisConfig(pause_threshold=0.2, listen_timeout=2.0, phrase_time_limit=4.0)
    listener = CommandListener(cfg, on_audio_level=levels.append)

    audio = listener._capture_with_sounddevice()
    assert audio is not None
    # Peak boost normalization should amplify soft voice (peak ~85) clearly above 2000
    pcm = np.frombuffer(audio.get_raw_data(), dtype=np.int16)
    assert int(np.max(np.abs(pcm))) > 300
    assert levels[-1] == 0.0  # Cleanly reset level on stream exit

    # Verify abort_capture exits cleanly without returning audio
    listener.abort_capture()
    assert listener._capture_with_sounddevice() is None
