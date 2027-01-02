"""Short, locally synthesized key click. Called on the preview's audio worker."""
from functools import lru_cache
from io import BytesIO
from math import exp, sin
from random import Random
from struct import pack
import wave


@lru_cache(maxsize=1)
def click_wav():
    rate = 22050
    noise = Random(42)
    samples = bytearray()
    for i in range(rate * 35 // 1000):
        t = i / rate
        # A brief noisy impact and a quieter, rapidly damped case resonance.
        impact = noise.uniform(-1, 1) * exp(-800 * t)
        body = sin(4600 * t) * exp(-210 * t)
        samples.extend(pack("<h", round(9500 * impact + 4300 * body)))
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(samples)
    return buffer.getvalue()


def play_click():
    try:
        import winsound
        winsound.PlaySound(click_wav(), winsound.SND_MEMORY | winsound.SND_NODEFAULT)
    except (ImportError, RuntimeError, OSError):
        # Audio may be unavailable. Keyboard input must still work.
        pass
