"""Cross-platform CMake builder for Crystra's optional C++20 native extension.

Works on Windows (MSYS2 Clang64 or MSVC), macOS (AppleClang + Homebrew Eigen/libomp),
and Linux (GCC or Clang + system Eigen3/OpenMP).

Usage:
    python tools/build_native.py --verify
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_SRC_DIR = REPO_ROOT / "src" / "crystra" / "_native"
DEFAULT_BUILD_DIR = REPO_ROOT / "build" / "native"

MSYS2_CLANG64_BIN = Path(r"C:\msys64\clang64\bin")
MSYS2_EIGEN3_DIR = Path(r"C:\msys64\clang64\share\eigen3\cmake")
MSYS2_RUNTIME_DLLS = ("libc++.dll", "libomp.dll", "libunwind.dll")


def _find_msys2_clang64_bin() -> Path | None:
    which_cxx = shutil.which("clang++")
    if which_cxx:
        cand = Path(which_cxx).resolve().parent
        if cand.name.lower() == "bin" and cand.parent.name.lower() == "clang64":
            return cand
    if MSYS2_CLANG64_BIN.is_dir() and (MSYS2_CLANG64_BIN / "clang++.exe").is_file():
        return MSYS2_CLANG64_BIN
    return None


def _run(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env, cwd=cwd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")


def _nanobind_cmake_dir() -> Path:
    try:
        import nanobind
    except ImportError as exc:
        raise RuntimeError(
            "nanobind is required to compile native kernels. "
            'Install it first: pip install "crystra[native]" or pip install nanobind'
        ) from exc
    return Path(nanobind.cmake_dir()).resolve()


def _detect_cmake_args(args: argparse.Namespace) -> tuple[list[str], dict[str, str], Path | None]:
    env = dict(os.environ)
    nb_dir = _nanobind_cmake_dir()
    cmake_args: list[str] = [
        "-S", str(NATIVE_SRC_DIR),
        "-B", str(args.build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-Dnanobind_DIR={nb_dir}",
    ]

    if args.no_avx2:
        cmake_args.append("-DCRYSTRA_ENABLE_AVX2=OFF")
    if args.no_openmp:
        cmake_args.append("-DCRYSTRA_ENABLE_OPENMP=OFF")

    msys_bin: Path | None = None
    system = platform.system()

    if system == "Windows":
        if args.eigen_dir:
            cmake_args.append(f"-DEigen3_DIR={args.eigen_dir}")
        detected_msys = None if args.msvc else _find_msys2_clang64_bin()
        if detected_msys is not None:
            msys_bin = detected_msys
            env["PATH"] = f"{msys_bin}{os.pathsep}{env.get('PATH', '')}"
            cmake_args.extend([
                "-G", "Ninja",
                f"-DCMAKE_MAKE_PROGRAM={msys_bin / 'ninja.exe'}",
                f"-DCMAKE_C_COMPILER={msys_bin / 'clang.exe'}",
                f"-DCMAKE_CXX_COMPILER={msys_bin / 'clang++.exe'}",
            ])
            eigen_cand = msys_bin.parent / "share" / "eigen3" / "cmake"
            if not args.eigen_dir and eigen_cand.is_dir():
                cmake_args.append(f"-DEigen3_DIR={eigen_cand}")
    else:
        if shutil.which("ninja"):
            cmake_args.extend(["-G", "Ninja"])
        if args.eigen_dir:
            cmake_args.append(f"-DEigen3_DIR={args.eigen_dir}")
        elif system == "Darwin":
            for prefix in ("/opt/homebrew", "/usr/local"):
                eigen_cand = Path(prefix) / "share" / "eigen3" / "cmake"
                if eigen_cand.is_dir():
                    cmake_args.append(f"-DEigen3_DIR={eigen_cand}")
                    break

    return cmake_args, env, msys_bin


def _stage_binaries(build_dir: Path, msys_bin: Path | None) -> list[Path]:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if os.name == "nt" else ".so")
    candidates = list(build_dir.rglob(f"_core*{ext_suffix}"))
    if not candidates:
        candidates = list(build_dir.rglob("_core*.pyd")) + list(build_dir.rglob("_core*.so"))
    if not candidates:
        raise FileNotFoundError(f"Compiled _core extension not found under {build_dir}")

    built_ext = max(candidates, key=lambda p: p.stat().st_mtime)
    dst_ext = NATIVE_SRC_DIR / built_ext.name
    shutil.copy2(built_ext, dst_ext)
    staged = [dst_ext]

    if msys_bin is not None:
        for dll in MSYS2_RUNTIME_DLLS:
            src_dll = msys_bin / dll
            if src_dll.is_file():
                dst_dll = NATIVE_SRC_DIR / dll
                shutil.copy2(src_dll, dst_dll)
                staged.append(dst_dll)

    print("[stage] Staged native binaries:", ", ".join(p.name for p in staged))
    return staged


def _verify_native() -> None:
    env_on = dict(os.environ)
    env_on.pop("CRYSTRA_DISABLE_NATIVE", None)
    env_on.pop("NEWTOPAS_DISABLE_NATIVE", None)
    env_on["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env_on.get("PYTHONPATH", "")
    _run(
        [
            sys.executable,
            "-c",
            (
                "import numpy as np; from crystra._native import is_available, capabilities, get_core; "
                "assert is_available(), 'native not loaded'; "
                "caps = capabilities(); core = get_core(); "
                "s = core.ping_sum(np.arange(100, dtype=np.float64)); "
                "assert abs(s - 4950.0) < 1e-12; "
                "print('[verify] native OK:', caps['compiler'], 'Eigen', caps['eigen_version'], 'threads=', caps['omp_max_threads'])"
            ),
        ],
        env=env_on,
    )

    env_off = dict(env_on)
    env_off["CRYSTRA_DISABLE_NATIVE"] = "1"
    _run(
        [
            sys.executable,
            "-c",
            (
                "from crystra._native import is_available; "
                "assert not is_available(), 'CRYSTRA_DISABLE_NATIVE=1 failed'; "
                "print('[verify] pure-Python fallback OK')"
            ),
        ],
        env=env_off,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Crystra C++20 native kernels.")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    parser.add_argument("--eigen-dir", type=Path, default=None, help="Path to Eigen3 CMake config dir.")
    parser.add_argument("--msvc", action="store_true", help="Force MSVC instead of MSYS2 Clang64 on Windows.")
    parser.add_argument("--no-avx2", action="store_true", help="Disable -mavx2 (portable x86_64 build).")
    parser.add_argument("--no-openmp", action="store_true", help="Disable OpenMP.")
    parser.add_argument("--verify", action="store_true", help="Run smoke verification after staging.")
    args = parser.parse_args()

    cmake_bin = shutil.which("cmake")
    if cmake_bin is None and platform.system() == "Windows" and (MSYS2_CLANG64_BIN / "cmake.exe").is_file():
        cmake_bin = str(MSYS2_CLANG64_BIN / "cmake.exe")
    if cmake_bin is None:
        raise FileNotFoundError("cmake not found in PATH. Install CMake >= 3.20 first.")

    cmake_args, env, msys_bin = _detect_cmake_args(args)
    _run([cmake_bin, *cmake_args], env=env)
    _run([cmake_bin, "--build", str(args.build_dir), "--config", "Release", "--parallel", str(args.jobs)], env=env)
    _stage_binaries(args.build_dir, msys_bin)
    if args.verify:
        _verify_native()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
