"""Single-reader camera buffer. The producer never queues old images."""
from threading import Condition, Thread
from time import monotonic_ns


class LatestFrame:
    def __init__(self, camera, exposure=None):
        self._camera = camera
        self._exposure = exposure
        self._condition = Condition()
        self._pending = None
        self._error = None
        self._closed = False
        self.dropped = 0
        self._first_ms = self._last_ms = None
        self._received = 0
        self._thread = Thread(target=self._capture, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        self._thread.join(timeout=2)

    def stop(self):
        """Wake a pending reader before waiting for the inference worker."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def capture_fps(self):
        """Actual delivery rate, including frames overwritten before inference."""
        with self._condition:
            if self._received < 2 or self._last_ms == self._first_ms:
                return None
            return 1000 * (self._received - 1) / (self._last_ms - self._first_ms)

    def _capture(self):
        try:
            while True:
                with self._condition:
                    if self._closed:
                        break
                ok, image = self._camera.read()
                timestamp = monotonic_ns() // 1_000_000
                if not ok or image is None:
                    raise RuntimeError("Camera disconnected or frame unavailable.")
                if self._exposure is not None:
                    self._exposure.update(timestamp, image)
                with self._condition:
                    if self._closed:
                        break
                    if not self._received:
                        self._first_ms = timestamp
                    self._last_ms = timestamp
                    self._received += 1
                    if self._pending is not None:
                        self.dropped += 1
                    self._pending = timestamp, image
                    self._condition.notify()
        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()
        finally:
            try:
                if self._exposure is not None:
                    self._exposure.close()
            finally:
                self._camera.release()

    def take(self):
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._pending is not None or self._error or self._closed, timeout=5
            ):
                raise RuntimeError("Camera timed out.")
            if self._error:
                raise RuntimeError(str(self._error)) from self._error
            if self._closed:
                raise RuntimeError("Camera closed.")
            frame, self._pending = self._pending, None
            return frame
