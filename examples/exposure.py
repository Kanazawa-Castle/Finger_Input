"""Temporary DirectShow exposure control for slow camera delivery on Windows."""
import ctypes as ct
from contextlib import ExitStack, contextmanager
from uuid import UUID
import warnings


def _guid(value):
    return ct.create_string_buffer(UUID(value).bytes_le)


def _check(hr):
    if hr < 0:
        raise OSError(f"DirectShow HRESULT {hr & 0xffffffff:#x}")
    return hr


def _call(obj, slot, *args):
    # IUnknown vtable. These methods take only pointers and 32-bit LONGs.
    ptr = ct.c_void_p
    address = ct.cast(obj, ct.POINTER(ct.POINTER(ptr))).contents[slot]
    types = [ct.c_long if isinstance(arg, int) else ptr for arg in args]
    return _check(ct.WINFUNCTYPE(ct.c_long, ptr, *types)(address)(obj, *args))


@contextmanager
def _camera_control(index):
    """Bind IAMCameraControl in the same device order as CAP_DSHOW."""
    ole = ct.windll.ole32
    ref = ct.byref
    with ExitStack() as stack:
        hr = ole.CoInitializeEx(None, 0)
        if hr >= 0:
            stack.callback(ole.CoUninitialize)
        elif hr != -2147417850:  # RPC_E_CHANGED_MODE means COM is already initialized.
            _check(hr)
        dev, enum, mon, source, control = (ct.c_void_p() for _ in range(5))
        _check(ole.CoCreateInstance(_guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86"),
                                     None, 1, _guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), ref(dev)))
        stack.callback(_call, dev, 2)
        category = _guid("860BB310-5D01-11D0-BD3B-00A0C911CE86")
        if _call(dev, 3, category, ref(enum), 0) != 0:
            raise OSError("No video devices")
        stack.callback(_call, enum, 2)
        if index and _call(enum, 4, index) != 0:
            raise OSError("Camera not found")
        if _call(enum, 3, 1, ref(mon), None) != 0:
            raise OSError("Camera not found")
        stack.callback(_call, mon, 2)
        _call(mon, 8, None, None, _guid("56A86895-0AD4-11CE-B03A-0020AF0BA770"), ref(source))
        stack.callback(_call, source, 2)
        _call(source, 0, _guid("C6E13370-30AC-11D0-A18C-00A0C9118956"), ref(control))
        stack.callback(_call, control, 2)
        yield control


def _read(control):
    value, mode = ct.c_long(), ct.c_long()
    _call(control, 5, 4, ct.byref(value), ct.byref(mode))
    return value.value, mode.value


@contextmanager
def short_exposure(index):
    with _camera_control(index) as control:
        original, mode = _read(control)
        bounds = [ct.c_long() for _ in range(5)]
        _call(control, 3, 4, *map(ct.byref, bounds))
        low, high, step, _, flags = (x.value for x in bounds)
        if (mode != 1 or flags & 3 != 3 or not low <= -6 <= high
                or step <= 0 or (-6 - low) % step):
            raise OSError("Automatic exposure cannot be adjusted safely")
        try:
            _call(control, 4, 4, -6, 2)
            if _read(control) != (-6, 2):
                raise OSError("Manual exposure unavailable")
            yield
        finally:
            # Some cameras ignore the value when switching directly to auto.
            try:
                _call(control, 4, 4, original, 2)
            finally:
                _call(control, 4, 4, original, mode)
                if _read(control)[1] != mode:
                    raise RuntimeError("Camera exposure did not return to auto")


class ExposureGuard:
    def __init__(self, index):
        self.index = index
        self.active = ExitStack()
        self.start = None
        self.count = self.slow = self.bright = 0
        self.last_restore = None
        self.manual = False
        self.disabled = False

    def update(self, now, image):
        if self.disabled:
            return
        if self.start is None:
            self.start = now
            return
        self.count += 1
        elapsed = now - self.start
        if elapsed < 500:
            return
        fps = 1000 * self.count / elapsed
        self.start, self.count = now, 0
        if self.manual:
            # Use raw pixels, before the software brightness correction.
            light = image[::32, ::32].mean()
            self.bright = self.bright + 1 if light >= 20 else 0
            if self.bright >= 2:
                self.close()
                self.last_restore = now
            return
        self.slow = self.slow + 1 if 10 <= fps < 27 else 0
        if self.slow >= 2:
            # Avoid oscillation if returning to auto immediately slows capture.
            if self.last_restore is not None and now - self.last_restore < 3000:
                self.disabled = True
                return
            try:
                self.active.enter_context(short_exposure(self.index))
            except OSError as exc:
                self.disabled = True
                warnings.warn(f"Exposure control unavailable: {exc}")
                return
            self.manual = True
            self.slow = 0

    def close(self):
        self.active.close()
        self.manual = False
        self.bright = 0
