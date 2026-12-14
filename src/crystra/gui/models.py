"""Project state, `.inp` parsing helpers, and multi-range scan loaders for Crystra GUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from crystra.crystal.io_formats import PatternData, _read_raw_binary_all, parse_inline_xdd, read_xdd
from crystra.inp.ast_nodes import InpDocument, XddNode
from crystra.inp.parser import parse_inp
from crystra.inp.preprocessor import PreprocessedInp, preprocess_inp
from crystra.solver.runner import RefinementResult


@dataclass
class LoadedScan:
    """One loaded 1D diffraction scan (or single range of a multi-range scan file)."""

    xdd_idx: int
    filename: str
    range_idx: int = 1
    pattern: PatternData | None = None
    error: str | None = None

    @property
    def label(self) -> str:
        name = Path(self.filename).name if self.filename not in ("<inline>", "") else "<inline>"
        if self.range_idx > 1 or (self.pattern is not None and len(self.pattern.ranges) > 1):
            return f"{name} [range {self.range_idx}]"
        return name

    @property
    def x(self) -> np.ndarray:
        if self.pattern is None:
            return np.zeros(0, dtype=np.float64)
        return self.pattern.x

    @property
    def y(self) -> np.ndarray:
        if self.pattern is None:
            return np.zeros(0, dtype=np.float64)
        return self.pattern.y

    @property
    def sigma(self) -> np.ndarray | None:
        if self.pattern is None:
            return None
        return self.pattern.sigma


@dataclass
class ProjectState:
    """Mutable GUI project state shared across workbench panels."""

    current_inp_path: Path | None = None
    inp_text: str = ""
    doc: InpDocument | None = None
    preprocessed: PreprocessedInp | None = None
    loaded_scans: list[LoadedScan] = field(default_factory=list)
    last_result: RefinementResult | None = None
    rwp_history: list[tuple[int, float]] = field(default_factory=list)
    last_error: str | None = None


def parse_inp_text(
    text: str,
    inp_path: Path | None = None,
) -> tuple[PreprocessedInp | None, InpDocument | None, str | None]:
    """Preprocess and parse `.inp` text cleanly without raising uncaught exceptions."""
    try:
        effective_path = Path(inp_path) if inp_path is not None else None
        prep = preprocess_inp(effective_path, text_override=text)
        source_name = str(inp_path) if inp_path is not None else "<inline>"
        doc = parse_inp(prep, source_name=source_name)
        return prep, doc, None
    except Exception as exc:
        return None, None, str(exc)


def _resolve_scan_path(raw_path: str, base_dir: Path | None) -> Path:
    fpath = Path(raw_path)
    if not fpath.is_absolute() and base_dir is not None:
        return base_dir / fpath
    return fpath


def _load_inline_points(raw_points: Sequence[Any]) -> PatternData:
    arr = np.asarray(raw_points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] not in (2, 3):
        raise ValueError("Inline data_points must be an Nx2 or Nx3 numeric array.")
    sigma = arr[:, 2] if arr.shape[1] == 3 else None
    return PatternData(
        x=arr[:, 0],
        y=arr[:, 1],
        sigma=sigma,
        x_unit="2theta",
        format_name="inline_points",
    )


def load_scan_file(
    path: Path | str,
    *,
    fmt: str | None = None,
    range_idx: int | None = None,
    xdd_idx: int = 0,
) -> list[LoadedScan]:
    """Load one scan file, eagerly expanding multi-range files when `range_idx` is None."""
    fpath = Path(path)
    scans: list[LoadedScan] = []
    try:
        pd = read_xdd(fpath, fmt=fmt, range_idx=range_idx)
        scans.append(
            LoadedScan(
                xdd_idx=xdd_idx,
                filename=str(fpath),
                range_idx=pd.selected_range,
                pattern=pd,
                error=None,
            )
        )
        if range_idx is None and len(pd.ranges) > 1:
            for r_i in range(1, len(pd.ranges) + 1):
                if r_i == pd.selected_range:
                    continue
                try:
                    pd_r = read_xdd(fpath, fmt=fmt, range_idx=r_i)
                    scans.append(
                        LoadedScan(
                            xdd_idx=xdd_idx,
                            filename=str(fpath),
                            range_idx=pd_r.selected_range,
                            pattern=pd_r,
                            error=None,
                        )
                    )
                except Exception as exc:
                    scans.append(
                        LoadedScan(
                            xdd_idx=xdd_idx,
                            filename=str(fpath),
                            range_idx=r_i,
                            pattern=None,
                            error=str(exc),
                        )
                    )
    except Exception as exc:
        scans.append(
            LoadedScan(
                xdd_idx=xdd_idx,
                filename=str(fpath),
                range_idx=range_idx if range_idx is not None else 1,
                pattern=None,
                error=str(exc),
            )
        )
    return scans


def load_scans_from_doc(
    doc: InpDocument | None,
    base_dir: Path | None = None,
) -> list[LoadedScan]:
    """Walk `doc.xdds` and load scan patterns (including multi-range and inline xdds)."""
    if doc is None:
        return []

    eff_dir = base_dir
    if eff_dir is None and doc.source_name and doc.source_name not in ("<inline>", "<lam>"):
        cand_dir = Path(doc.source_name).parent
        if cand_dir.exists():
            eff_dir = cand_dir
    if eff_dir is None:
        eff_dir = Path.cwd()

    scans: list[LoadedScan] = []
    raw_all_cache: dict[Path, dict[int, PatternData]] = {}
    missing_paths: set[Path] = set()
    for xdd_idx, node in enumerate(doc.xdds):
        if not isinstance(node, XddNode):
            continue

        inline_data = getattr(node, "inline_data", None)
        data_points = getattr(node, "data_points", None)
        if inline_data is not None:
            try:
                pd = parse_inline_xdd(
                    inline_data,
                    fmt=node.data_format,
                    range_idx=node.range_idx,
                )
                scans.append(
                    LoadedScan(
                        xdd_idx=xdd_idx,
                        filename=node.file_path or "<inline>",
                        range_idx=pd.selected_range,
                        pattern=pd,
                        error=None,
                    )
                )
            except Exception as exc:
                scans.append(
                    LoadedScan(
                        xdd_idx=xdd_idx,
                        filename=node.file_path or "<inline>",
                        range_idx=node.range_idx or 1,
                        pattern=None,
                        error=str(exc),
                    )
                )
            continue

        if data_points is not None:
            try:
                pd = _load_inline_points(data_points)
                scans.append(
                    LoadedScan(
                        xdd_idx=xdd_idx,
                        filename=node.file_path or "<inline>",
                        range_idx=1,
                        pattern=pd,
                        error=None,
                    )
                )
            except Exception as exc:
                scans.append(
                    LoadedScan(
                        xdd_idx=xdd_idx,
                        filename=node.file_path or "<inline>",
                        range_idx=1,
                        pattern=None,
                        error=str(exc),
                    )
                )
            continue

        if node.file_path:
            fpath = _resolve_scan_path(node.file_path, eff_dir)
            fmt_norm = node.data_format.strip().lower() if node.data_format is not None else None
            if fmt_norm in ("raw", "raw_v1", "raw_v2", "raw_v3", "raw_v4") or fpath.suffix.lower() == ".raw":
                if fpath in missing_paths:
                    scans.append(
                        LoadedScan(
                            xdd_idx=xdd_idx,
                            filename=str(fpath),
                            range_idx=node.range_idx if node.range_idx is not None else 1,
                            pattern=None,
                            error=f"Diffraction data file not found: {fpath}",
                        )
                    )
                    continue
                all_pds = raw_all_cache.get(fpath)
                if all_pds is None:
                    if not fpath.is_file():
                        missing_paths.add(fpath)
                        scans.append(
                            LoadedScan(
                                xdd_idx=xdd_idx,
                                filename=str(fpath),
                                range_idx=node.range_idx if node.range_idx is not None else 1,
                                pattern=None,
                                error=f"Diffraction data file not found: {fpath}",
                            )
                        )
                        continue
                    try:
                        all_pds = _read_raw_binary_all(fpath.read_bytes(), context=str(fpath))
                    except Exception as exc:
                        scans.append(
                            LoadedScan(
                                xdd_idx=xdd_idx,
                                filename=str(fpath),
                                range_idx=node.range_idx if node.range_idx is not None else 1,
                                pattern=None,
                                error=str(exc),
                            )
                        )
                        continue
                    raw_all_cache[fpath] = all_pds
                if node.range_idx is None:
                    for r_i, pd_r in all_pds.items():
                        scans.append(
                            LoadedScan(
                                xdd_idx=xdd_idx,
                                filename=str(fpath),
                                range_idx=r_i,
                                pattern=pd_r,
                                error=None,
                            )
                        )
                else:
                    sel_r = int(node.range_idx)
                    pd = all_pds.get(sel_r)
                    if pd is not None:
                        scans.append(
                            LoadedScan(
                                xdd_idx=xdd_idx,
                                filename=str(fpath),
                                range_idx=pd.selected_range,
                                pattern=pd,
                                error=None,
                            )
                        )
                    else:
                        scans.append(
                            LoadedScan(
                                xdd_idx=xdd_idx,
                                filename=str(fpath),
                                range_idx=sel_r,
                                pattern=None,
                                error=f"Range {sel_r} out of bounds (1..{len(all_pds)}) in {fpath}",
                            )
                        )
                continue
            scans.extend(
                load_scan_file(
                    fpath,
                    fmt=node.data_format,
                    range_idx=node.range_idx,
                    xdd_idx=xdd_idx,
                )
            )
    return scans


__all__ = [
    "LoadedScan",
    "ProjectState",
    "load_scan_file",
    "load_scans_from_doc",
    "parse_inp_text",
]
