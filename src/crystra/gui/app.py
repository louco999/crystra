"""Application factory and CLI entry point for Crystra PyQt6 GUI."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

from PyQt6.QtWidgets import QApplication

from crystra.gui.main_window import MainWindow


def create_app() -> tuple[QApplication, MainWindow]:
    """Create or reuse the QApplication singleton and construct MainWindow without showing it."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        app = existing
    else:
        app = QApplication(sys.argv[:1])

    app.setApplicationName("Crystra")
    app.setApplicationVersion("0.3.0")
    app.setOrganizationName("Crystra")

    window = MainWindow()
    return app, window


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `crystra-gui`."""
    args = list(sys.argv[1:] if argv is None else argv)
    app, window = create_app()

    for arg in args:
        if not arg.startswith("-"):
            cand = Path(arg)
            if cand.is_file():
                if cand.suffix.lower() in (".inp", ".out"):
                    window.load_inp(cand)
                elif cand.suffix.lower() == ".cif":
                    window.import_cif(cand)
                else:
                    window.load_scan(cand)
            break

    window.show()
    return int(app.exec())


__all__ = ["create_app", "main"]
