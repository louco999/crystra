"""Synchronize the Crystra AI Edition (`ai` branch / `AI-X.Y.Z`) from Classic (`main` / `vX.Y.Z`).

Usage:
    python tools/sync_ai_from_main.py --check
    python tools/sync_ai_from_main.py --merge main --tag AI-0.3.1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(REPO_ROOT), text=True, capture_output=False, check=check)


def _read_pyproject_version() -> str:
    txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', txt)
    if not m:
        raise RuntimeError("Could not find version in pyproject.toml")
    return m.group(1)


def _sync_init_version(version: str) -> None:
    init_p = REPO_ROOT / "src" / "crystra" / "__init__.py"
    txt = init_p.read_text(encoding="utf-8")
    txt = re.sub(r'__version__\s*=\s*"[^"]+"', f'__version__ = "{version}"', txt)
    if '__edition__ = "AI"' not in txt:
        txt = (
            '"""Crystra: Open-source crystallographic refinement engine and desktop workbench."""\n\n'
            "from __future__ import annotations\n\n"
            f'__version__ = "{version}"\n'
            '__edition__ = "AI"\n'
            '__release_tag__ = f"AI-{__version__}"\n'
            '__all__ = ["__version__", "__edition__", "__release_tag__"]\n'
        )
    init_p.write_text(txt, encoding="utf-8")


def _refresh_external_skill() -> None:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from crystra.ai.skill_registry import export_external_skill

    out = export_external_skill(REPO_ROOT / "skills" / "crystra")
    print(f"Refreshed standalone external skill pack: {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Synchronize Crystra AI Edition branch with Classic main.")
    ap.add_argument("--merge", default="", help="Source branch/tag to merge into current `ai` branch (e.g. main or origin/main).")
    ap.add_argument("--check", action="store_true", help="Verify version/edition consistency and refresh exported SKILL.md.")
    ap.add_argument("--tag", default="", help="Optional AI release tag to create after verification (e.g. AI-0.3.1).")
    args = ap.parse_args()

    branch = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(REPO_ROOT), text=True
    ).strip()
    if branch != "ai":
        print(f"Warning: current git branch is '{branch}' (expected 'ai').", file=sys.stderr)

    if args.merge:
        res = _run(["git", "merge", "--no-ff", args.merge], check=False)
        if res.returncode != 0:
            print(
                "\nMerge conflicts detected (expected only in small hook files such as `__init__.py` or `README.md`).\n"
                "Resolve conflicts keeping AI hooks intact, then re-run `python tools/sync_ai_from_main.py --check`.",
                file=sys.stderr,
            )
            return res.returncode

    ver = _read_pyproject_version()
    _sync_init_version(ver)
    _refresh_external_skill()
    print(f"Verified dual-edition sync: core={ver}, release_tag=AI-{ver}, branch={branch}")

    if args.tag:
        expected = f"AI-{ver}"
        if args.tag != expected:
            print(f"Warning: tag '{args.tag}' differs from expected '{expected}'.", file=sys.stderr)
        _run(["git", "tag", "-a", args.tag, "-m", f"Crystra {args.tag} (AI Edition)"])
        print(f"Created annotated tag {args.tag}. Push with: git push origin ai && git push origin {args.tag}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
