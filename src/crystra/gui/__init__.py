"""PyQt6 desktop workbench package for Crystra."""

from __future__ import annotations

from crystra.gui._gl_compat import configure_windows_opengl

configure_windows_opengl()

from crystra.gui.app import create_app, main
from crystra.gui.main_window import MainWindow

__all__ = ["MainWindow", "create_app", "main"]
