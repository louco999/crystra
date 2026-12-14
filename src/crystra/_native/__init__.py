"""Self-contained lazy loader and capability bridge for ``crystra._native``."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
import threading
from types import ModuleType
from typing import Any

__all__ = [
    "capabilities",
    "get_core",
    "is_available",
    "is_disabled_by_env",
    "unavailable_reason",
]

_NATIVE_DIR: Path = Path(__file__).resolve().parent
_DISABLE_ENV_VAR: str = "CRYSTRA_DISABLE_NATIVE"
_LEGACY_DISABLE_ENV_VAR: str = "NEWTOPAS_DISABLE_NATIVE"
_DISABLE_TRUTHY: frozenset[str] = frozenset({"1", "true", "yes", "on"})

_LOAD_LOCK = threading.Lock()
_DLL_DIR_HANDLES: list[Any] = []
_LOAD_ATTEMPTED: bool = False
_CORE_MOD: ModuleType | None = None
_LOAD_ERROR: str | None = None


_ENV_DATA: dict[str, str] | None = getattr(os.environ, "_data", None)


def _get_disable_native_raw() -> str | None:
    val = os.environ.get(_DISABLE_ENV_VAR)
    return val if val is not None else os.environ.get(_LEGACY_DISABLE_ENV_VAR)


def is_disabled_by_env() -> bool:
    """Return True if ``CRYSTRA_DISABLE_NATIVE`` is set to a truthy flag."""
    raw = _get_disable_native_raw()
    if not raw:
        return False
    return raw.strip().lower() in _DISABLE_TRUTHY


def _ensure_loaded() -> ModuleType | None:
    """Lazily register bundled DLL directory and import ``crystra._native._core``."""
    global _LOAD_ATTEMPTED, _CORE_MOD, _LOAD_ERROR

    with _LOAD_LOCK:
        if _LOAD_ATTEMPTED:
            return _CORE_MOD

        try:
            if (
                sys.platform == "win32"
                and hasattr(os, "add_dll_directory")
                and not _DLL_DIR_HANDLES
            ):
                dll_candidates: list[Path] = [_NATIVE_DIR]
                meipass = getattr(sys, "_MEIPASS", None)
                if meipass:
                    mp = Path(meipass)
                    dll_candidates.extend([mp / "crystra" / "_native", mp])
                seen_dirs: set[str] = set()
                for cand in dll_candidates:
                    key = str(cand).lower()
                    if cand.is_dir() and key not in seen_dirs:
                        seen_dirs.add(key)
                        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(cand)))

            _CORE_MOD = importlib.import_module("crystra._native._core")
            _LOAD_ERROR = None
        except (ImportError, OSError) as exc:
            _CORE_MOD = None
            _LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        finally:
            _LOAD_ATTEMPTED = True

        return _CORE_MOD


def is_available() -> bool:
    """Return True when native acceleration is enabled and ``_core`` is loadable."""
    if _LOAD_ATTEMPTED:
        raw = _get_disable_native_raw()
        if raw and raw.strip().lower() in _DISABLE_TRUTHY:
            return False
        return _CORE_MOD is not None
    if is_disabled_by_env():
        return False
    return _ensure_loaded() is not None


def get_core() -> ModuleType | None:
    """Return the loaded ``crystra._native._core`` module, or ``None`` if disabled/unavailable."""
    if _LOAD_ATTEMPTED:
        raw = _get_disable_native_raw()
        if raw and raw.strip().lower() in _DISABLE_TRUTHY:
            return None
        return _CORE_MOD
    if is_disabled_by_env():
        return None
    return _ensure_loaded()


def unavailable_reason() -> str | None:
    """Return human-readable reason why native acceleration is unavailable, or ``None``."""
    if is_disabled_by_env():
        return f"disabled by {_DISABLE_ENV_VAR}"
    if _ensure_loaded() is not None:
        return None
    return _LOAD_ERROR or "native extension unavailable"


def capabilities() -> dict[str, Any]:
    """Return runtime capability and packaging metadata for ``crystra._native``."""
    bundled_dlls = (
        sorted(p.name for p in _NATIVE_DIR.glob("*.dll"))
        if _NATIVE_DIR.is_dir()
        else []
    )
    disabled = is_disabled_by_env()
    core = None if disabled else _ensure_loaded()

    if core is None:
        return {
            "available": False,
            "disabled_by_env": disabled,
            "reason": unavailable_reason(),
            "abi_version": None,
            "compiler": None,
            "eigen_version": None,
            "openmp": False,
            "omp_max_threads": None,
            "submodules": (),
            "kernels": (),
            "bundled_dlls": bundled_dlls,
        }

    raw = dict(core.capabilities())
    return {
        "available": True,
        "disabled_by_env": False,
        "reason": None,
        "abi_version": raw.get("abi_version"),
        "compiler": raw.get("compiler"),
        "eigen_version": raw.get("eigen_version"),
        "openmp": bool(raw.get("openmp", False)),
        "omp_max_threads": raw.get("omp_max_threads"),
        "submodules": tuple(str(x) for x in raw.get("submodules", ())),
        "kernels": tuple(str(x) for x in raw.get("kernels", ())),
        "bundled_dlls": bundled_dlls,
    }
