"""Headless command-line interface package for Crystra."""

from __future__ import annotations

from typing import Sequence

__all__ = ["app", "main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Delegate to `crystra.cli.main:main` without pre-importing `crystra.cli.main`."""
    from crystra.cli.main import main as _cli_main

    return _cli_main(argv)


app = main
