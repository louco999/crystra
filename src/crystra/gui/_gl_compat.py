"""Windows OpenGL compatibility helpers to prevent AMD ICD (`atio6axx.dll`) deadlocks."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys


_DISPLAY_DEVICE_ATTACHED_TO_DESKTOP = 0x1
_DISPLAY_DEVICE_PRIMARY_DEVICE = 0x4
_AMD_TOKENS = ("amd", "ati", "radeon")
_VIRTUAL_DISPLAY_TOKENS = (
    "gameviewer",
    "virtual display",
    "virtual",
    "microsoft basic display",
    "microsoft remote",
    "rdp",
    "qemu",
    "vmware",
    "vbox",
    "citrix",
    "parsec",
    "spacedesk",
    "indirect display",
)


if sys.platform == "win32":

    class _DISPLAY_DEVICEW(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("DeviceName", ctypes.c_wchar * 32),
            ("DeviceString", ctypes.c_wchar * 128),
            ("StateFlags", ctypes.c_ulong),
            ("DeviceID", ctypes.c_wchar * 128),
            ("DeviceKey", ctypes.c_wchar * 128),
        ]


def _has_attached_amd_adapter() -> bool:
    """Return True if Windows reports an attached AMD/ATI/Radeon display adapter."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        enum_fn = user32.EnumDisplayDevicesW
        enum_fn.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_ulong,
            ctypes.POINTER(_DISPLAY_DEVICEW),
            ctypes.c_ulong,
        ]
        enum_fn.restype = ctypes.c_int
    except Exception:
        return False

    for idx in range(32):
        dd = _DISPLAY_DEVICEW()
        dd.cb = ctypes.sizeof(_DISPLAY_DEVICEW)
        if not enum_fn(None, idx, ctypes.byref(dd), 0):
            break
        if dd.StateFlags & _DISPLAY_DEVICE_ATTACHED_TO_DESKTOP:
            desc = (dd.DeviceString or "").lower()
            if any(tok in desc for tok in _AMD_TOKENS):
                return True
    return False


def _should_use_software_opengl_for_adapters() -> bool:
    """Return True if Windows adapters require software OpenGL (AMD attached, virtual primary, or unattached AMD fallback)."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        enum_fn = user32.EnumDisplayDevicesW
        enum_fn.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_ulong,
            ctypes.POINTER(_DISPLAY_DEVICEW),
            ctypes.c_ulong,
        ]
        enum_fn.restype = ctypes.c_int
    except Exception:
        return False

    has_attached_amd = False
    has_any_amd = False
    has_attached_virtual = False
    virtual_primary = False
    has_attached_physical = False

    for idx in range(32):
        dd = _DISPLAY_DEVICEW()
        dd.cb = ctypes.sizeof(_DISPLAY_DEVICEW)
        if not enum_fn(None, idx, ctypes.byref(dd), 0):
            break
        desc = (dd.DeviceString or "").lower()
        is_amd = any(tok in desc for tok in _AMD_TOKENS)
        is_virtual = any(tok in desc for tok in _VIRTUAL_DISPLAY_TOKENS)
        is_attached = bool(dd.StateFlags & _DISPLAY_DEVICE_ATTACHED_TO_DESKTOP)
        is_primary = bool(dd.StateFlags & _DISPLAY_DEVICE_PRIMARY_DEVICE)

        if is_amd:
            has_any_amd = True
            if is_attached:
                has_attached_amd = True
        if is_attached:
            if is_virtual:
                has_attached_virtual = True
                if is_primary:
                    virtual_primary = True
            else:
                has_attached_physical = True

    return (
        has_attached_amd
        or virtual_primary
        or (has_attached_virtual and not has_attached_physical)
        or (has_any_amd and not has_attached_physical)
    )


def _find_opengl32sw_dll() -> Path | None:
    """Return path to Qt6's bundled `opengl32sw.dll` if present on disk."""
    try:
        import PyQt6
    except Exception:
        return None
    cand = Path(PyQt6.__file__).resolve().parent / "Qt6" / "bin" / "opengl32sw.dll"
    return cand if cand.is_file() else None


def _is_opengl32sw_loaded() -> bool:
    """Return True if `opengl32sw.dll` is already mapped in the current process."""
    if sys.platform != "win32":
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        get_mod = kernel32.GetModuleHandleW
        get_mod.argtypes = [ctypes.c_wchar_p]
        get_mod.restype = ctypes.c_void_p
        return bool(get_mod("opengl32sw.dll"))
    except Exception:
        return False


def configure_windows_opengl() -> bool:
    """Enable `AA_UseSoftwareOpenGL` on Windows AMD/ATI GPUs before QApplication creation."""
    if sys.platform != "win32":
        return False
    if os.environ.get("NEWTOPAS_GL_HARDWARE", "").strip() == "1":
        return False
    qt_opengl = os.environ.get("QT_OPENGL", "").strip().lower()
    if qt_opengl in ("desktop", "angle"):
        return False

    try:
        from PyQt6.QtCore import QCoreApplication, Qt
    except Exception:
        return False

    if QCoreApplication.instance() is not None:
        return bool(QCoreApplication.testAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL))

    if qt_opengl != "software" and not _should_use_software_opengl_for_adapters():
        return False

    if _find_opengl32sw_dll() is None:
        return False

    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL, True)
    return True


def is_software_opengl_active() -> bool:
    """Return True when Qt software OpenGL (`opengl32sw.dll`) is active on Windows."""
    if sys.platform != "win32":
        return False
    if _is_opengl32sw_loaded():
        return True
    if os.environ.get("NEWTOPAS_GL_HARDWARE", "").strip() == "1":
        return False
    qt_opengl = os.environ.get("QT_OPENGL", "").strip().lower()
    if qt_opengl == "software":
        return True
    if qt_opengl in ("desktop", "angle"):
        return False
    try:
        from PyQt6.QtCore import QCoreApplication, Qt

        if QCoreApplication.testAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL):
            return True
    except Exception:
        pass
    return False


def bind_pyopengl_if_software() -> bool:
    """Bind PyOpenGL's Win32 platform DLL handles to `opengl32sw.dll` when software GL is active."""
    if sys.platform != "win32":
        return False
    if not is_software_opengl_active():
        return False
    sw_dll = _find_opengl32sw_dll()
    if sw_dll is None:
        return False

    try:
        dll_handle = ctypes.WinDLL(str(sw_dll))
        import OpenGL.platform as gl_platform
    except Exception:
        return False

    plat = getattr(gl_platform, "PLATFORM", None)
    if plat is None:
        return False

    plat.__dict__["GL"] = dll_handle
    plat.__dict__["OpenGL"] = dll_handle
    for cached_attr in ("WGL", "getExtensionProcedure", "GetCurrentContext", "CurrentContextIsValid"):
        plat.__dict__.pop(cached_attr, None)
    if hasattr(plat, "install"):
        plat.install(gl_platform.__dict__)
    return True


__all__ = [
    "bind_pyopengl_if_software",
    "configure_windows_opengl",
    "is_software_opengl_active",
]
