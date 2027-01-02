"""Temporary DirectShow recovery for near-black camera frames on Windows."""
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


# The old low-FPS workaround could leave DirectShow in this exact mode.
# Never force a shorter exposure to chase a frame-rate target.
LEGACY_EXPOSURE = (-6, 2)
AUTO = 1


def _restore(control, original):
    _call(control, 4, 4, *original)
    if _read(control) != original:
        raise RuntimeError("Camera exposure was not restored")


class ExposureGuard:
    """Recover a near-black image once, keeping the change local to capture."""

    def __init__(self, index):
        self.index = index
        self.active = ExitStack()
        self.dark_since = None
        self.checked = False

    def update(self, now, image):
        if self.checked:
            return
        # Sample raw frames, before the software brightness correction.
        if image[::32, ::32].mean() >= 10:
            self.dark_since = None
            return
        if self.dark_since is None:
            self.dark_since = now
        if now - self.dark_since < 250:
            return
        self.checked = True
        try:
            with ExitStack() as stack:
                control = stack.enter_context(_camera_control(self.index))
                original = _read(control)
                if original != LEGACY_EXPOSURE:
                    return
                stack.callback(_restore, control, original)
                _call(control, 4, 4, original[0], AUTO)
                if _read(control)[1] != AUTO:
                    raise OSError("Automatic exposure unavailable")
                self.active = stack.pop_all()
        except OSError as exc:
            warnings.warn(f"Exposure recovery unavailable: {exc}")

    def close(self):
        self.active.close()
