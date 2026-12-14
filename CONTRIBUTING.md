# Contributing to Crystra

Thank you for your interest in contributing to **Crystra**!

## Reporting Bugs
Please open a GitHub Issue including:
1. Output of `crystra info`
2. Minimal reproducible `.inp` script (and synthetic or public diffraction data)
3. Expected vs. observed behavior (and console log if using `crystra-gui`)

## Development Setup
```bash
git clone https://github.com/louco999/crystra.git
cd crystra
python -m venv .venv
# Activate .venv, then:
pip install -e ".[dev,native]"
# Optional: compile C++20 native kernels
python tools/build_native.py --verify
pytest -v
```

## Pull Request Guidelines
- Keep pure-Python fallback (`CRYSTRA_DISABLE_NATIVE=1`) and C++20 native paths numerically consistent.
- Add unit or smoke tests for every bug fix or new feature.
- Do not include proprietary diffraction data or third-party commercial binaries in commits.
