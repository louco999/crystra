# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec building standalone Windows Crystra.exe (GUI) + crystra-cli.exe (CLI)."""

from __future__ import annotations

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent.parent
SRC_DIR = REPO_ROOT / "src"

datas = []
datas += collect_data_files("crystra", includes=["data/**/*", "ai/skills/**/*"])
datas.append((str(REPO_ROOT / "examples"), "examples"))
datas.append((str(REPO_ROOT / "LICENSE"), "."))
datas.append((str(REPO_ROOT / "THIRD_PARTY_NOTICES.md"), "."))
if (REPO_ROOT / "docs" / "USER_MANUAL.md").is_file():
    datas.append((str(REPO_ROOT / "docs" / "USER_MANUAL.md"), "docs"))
if (REPO_ROOT / "docs" / "AI_COACH_GUIDE.md").is_file():
    datas.append((str(REPO_ROOT / "docs" / "AI_COACH_GUIDE.md"), "docs"))
if (REPO_ROOT / "skills" / "crystra").is_dir():
    datas.append((str(REPO_ROOT / "skills" / "crystra"), "skills/crystra"))
if (SPEC_DIR / "crystra_icon.ico").is_file():
    datas.append((str(SPEC_DIR / "crystra_icon.ico"), "."))

# Native C++20/OpenMP extension + runtime DLLs (from CRYSTRA_NATIVE_DIR or src/crystra/_native)
binaries = []
native_dirs = []
env_native = os.environ.get("CRYSTRA_NATIVE_DIR", "").strip()
if env_native:
    native_dirs.append(Path(env_native))
native_dirs.append(SRC_DIR / "crystra" / "_native")

seen_native = set()
for ndir in native_dirs:
    if not ndir.is_dir():
        continue
    for pat in ("_core*.pyd", "*.dll"):
        for fpath in sorted(ndir.glob(pat)):
            key = fpath.name.lower()
            if key not in seen_native:
                seen_native.add(key)
                binaries.append((str(fpath), "crystra/_native"))

hiddenimports = [
    "crystra._native._core",
    "PyQt6.QtCore",
    "PyQt6.QtGui",
    "PyQt6.QtWidgets",
    "PyQt6.QtOpenGL",
    "PyQt6.QtOpenGLWidgets",
    "PyQt6.QtSvg",
    "PyQt6.QtPrintSupport",
    "pyqtgraph",
    "OpenGL.GL",
    "OpenGL.GLU",
    "OpenGL.platform.win32",
    "OpenGL.arrays.numpymodule",
    "matplotlib.backends.backend_agg",
    "matplotlib.backends.backend_pdf",
    "matplotlib.backends.backend_svg",
    "PIL._tkinter_finder",
]
hiddenimports += collect_submodules("crystra")

excludes = [
    "tkinter",
    "_tkinter",
    "pytest",
    "_pytest",
    "IPython",
    "jupyter",
    "notebook",
    "PyQt6.QtWebEngine",
    "PyQt6.QtWebEngineCore",
    "PyQt6.QtWebEngineWidgets",
    "PyQt6.QtMultimedia",
    "PyQt6.QtMultimediaWidgets",
    "PyQt6.QtQuick",
    "PyQt6.QtQuickWidgets",
    "PyQt6.QtQml",
    "PyQt6.Qt3DCore",
    "PyQt6.Qt3DRender",
    "PyQt6.QtBluetooth",
    "PyQt6.QtDesigner",
    "PyQt6.QtHelp",
    "PyQt6.QtLocation",
    "PyQt6.QtNfc",
    "PyQt6.QtPositioning",
    "PyQt6.QtRemoteObjects",
    "PyQt6.QtSensors",
    "PyQt6.QtSerialPort",
    "PyQt6.QtSql",
    "PyQt6.QtTest",
    "PyQt6.QtTextToSpeech",
    "PyQt6.QtWebChannel",
    "PyQt6.QtWebSockets",
    "PyQt6.QtXml",
]

a_gui = Analysis(
    [str(SPEC_DIR / "crystra_launcher.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

a_cli = Analysis(
    [str(SPEC_DIR / "crystra_cli_launcher.py")],
    pathex=[str(SRC_DIR)],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

MERGE(
    (a_gui, "Crystra", "Crystra"),
    (a_cli, "crystra-cli", "crystra-cli"),
)

pyz_gui = PYZ(a_gui.pure)
pyz_cli = PYZ(a_cli.pure)

icon_file = str(SPEC_DIR / "crystra_icon.ico") if (SPEC_DIR / "crystra_icon.ico").is_file() else None
version_file = str(SPEC_DIR / "version_info.txt") if (SPEC_DIR / "version_info.txt").is_file() else None

exe_gui = EXE(
    pyz_gui,
    a_gui.scripts,
    [],
    exclude_binaries=True,
    name="Crystra",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_file,
    version=version_file,
)

exe_cli = EXE(
    pyz_cli,
    a_cli.scripts,
    [],
    exclude_binaries=True,
    name="crystra-cli",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_file,
)

coll = COLLECT(
    exe_gui,
    a_gui.binaries,
    a_gui.datas,
    exe_cli,
    a_cli.binaries,
    a_cli.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Crystra",
)
