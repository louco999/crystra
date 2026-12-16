"""Standalone Windows GUI launcher for Crystra (PyInstaller / Desktop entry point)."""

from __future__ import annotations

import ctypes
import multiprocessing
import os
from pathlib import Path
import sys


def _set_windows_app_id() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "Crystra.RefinementWorkbench.0.3.0"
            )
        except Exception:
            pass


def _find_icon_path() -> Path | None:
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "crystra_icon.ico")
        candidates.append(Path(meipass) / "packaging" / "windows" / "crystra_icon.ico")
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "crystra_icon.ico")
    candidates.append(Path(__file__).resolve().parent / "crystra_icon.ico")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def main() -> int:
    multiprocessing.freeze_support()
    _set_windows_app_id()

    # Keep OpenMP responsive without oversubscribing desktop systems
    os.environ.setdefault("OMP_NUM_THREADS", str(min(8, max(2, os.cpu_count() or 4))))

    from PyQt6.QtGui import QIcon
    from crystra.gui.app import create_app

    app, window = create_app()
    icon_path = _find_icon_path()
    if icon_path is not None:
        icon = QIcon(str(icon_path))
        app.setWindowIcon(icon)
        window.setWindowIcon(icon)

    loaded_file = False
    for arg in sys.argv[1:]:
        if not arg.startswith("-"):
            cand = Path(arg)
            if cand.is_file():
                suf = cand.suffix.lower()
                if suf in (".inp", ".out"):
                    window.load_inp(cand)
                elif suf == ".cif":
                    window.import_cif(cand)
                else:
                    window.load_scan(cand)
                loaded_file = True
                break

    if not loaded_file:
        window.statusBar().showMessage(
            "Ready — Use File -> Open Example to try a bundled refinement, or File -> Open INP"
        )

    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
