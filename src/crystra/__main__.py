"""Allow invoking Crystra via `python -m crystra`."""
from __future__ import annotations

from crystra.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
