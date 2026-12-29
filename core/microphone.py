"""Opt-in microphone level. Never retain the callback's sample buffer."""
from contextlib import contextmanager
from time import monotonic_ns

from .hand_state import AudioLevel


@contextmanager
def microphone():
    try:
        import numpy as np
        import sounddevice as sd
    except (ImportError, OSError) as error:
        raise RuntimeError("Microphone unavailable. Install requirements-camera.txt.") from error

    level = None

    def receive(samples, frames, timing, status):
        nonlocal level
        if status or not frames:
            level = None
            return
        rms = float(np.sqrt(np.mean(np.square(samples))))
        level = AudioLevel(monotonic_ns() // 1_000_000, rms) if np.isfinite(rms) else None

    def latest():
        value = level
        if value is not None and monotonic_ns() // 1_000_000 - value.timestamp_ms <= 250:
            return value
        return None

    try:
        rate = int(sd.query_devices(kind="input")["default_samplerate"])
        with sd.InputStream(channels=1, dtype="float32", samplerate=rate,
                            blocksize=round(rate / 20), callback=receive):
            yield latest
    except sd.PortAudioError as error:
        raise RuntimeError("Microphone unavailable. Check input device and permissions.") from error
