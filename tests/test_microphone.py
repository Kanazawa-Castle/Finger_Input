import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from core.hand_state import AudioLevel, HandFrame
from core.microphone import microphone
from examples import camera_preview as preview


class MicrophoneTests(unittest.TestCase):
    def test_default_does_not_open_microphone(self):
        self.assertIsNone(HandFrame(1, 1, None, None).audio)
        with (patch("core.microphone.microphone") as mic,
              patch.object(preview, "detector"), patch.object(preview, "cv2"),
              patch.object(preview, "_configure_capture"), patch.object(preview, "LatestFrame"),
              patch.object(preview, "_preview") as loop):
            preview.run(0, 1)
            mic.assert_not_called()
            self.assertIsNone(loop.call_args.args[-1])

    def test_synthetic_level_expiry_and_cleanup(self):
        sd = MagicMock()
        sd.query_devices.return_value = {"default_samplerate": 48000}
        with (patch.dict("sys.modules", sounddevice=sd),
              patch("core.microphone.monotonic_ns", return_value=1000000) as clock):
            with microphone() as latest:
                self.assertIsNone(latest())
                options = sd.InputStream.call_args.kwargs
                self.assertEqual(options["blocksize"], 2400)
                receive = options["callback"]
                samples = np.array([[.5], [-.5]], dtype=np.float32)
                receive(samples, 2, None, False)
                samples.fill(0)
                self.assertEqual(latest(), AudioLevel(1, .5))
                receive(samples, 2, None, True)
                self.assertIsNone(latest())
                receive(samples, 2, None, False)
                self.assertEqual(latest().rms, 0)
                clock.return_value = 252000000
                self.assertIsNone(latest())
            sd.InputStream.return_value.__exit__.assert_called_once()
