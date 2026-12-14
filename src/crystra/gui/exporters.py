"""Publication-grade figure and crystallographic data exporters (SVG, PDF, PNG, DOCX, CSV, CIF, FCF)."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

import docx
from docx.shared import Inches
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from crystra.crystal.hkl import UnitCell
from crystra.crystal.io_formats import SiteModel, write_cif_str
from crystra.crystal.symmetry import SpaceGroup
from crystra.gui.models import ProjectState
from crystra.inp.ast_nodes import AstNode, ParamDef, SiteNode, StrNode
from crystra.solver.runner import (
    PatternResult,
    RefinementResult,
    StructureResult,
    export_phase_cif,
    export_phase_fcf,
)


_PLOT_PHASE_COLORS: tuple[str, ...] = (
    "#1f77b4",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
)


def _finite_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _format_val_esd(val: float | None, esd: float | None, fmt: str = ".4f") -> str:
    if val is None or not math.isfinite(float(val)):
        return "--"
    base = format(float(val), fmt)
    if esd is not None and math.isfinite(float(esd)) and float(esd) > 0.0:
        return f"{base} ({format(float(esd), fmt)})"
    return base


def _build_rietveld_figure(state: ProjectState, *, dpi: int = 300) -> Figure:
    """Create a publication-quality non-GUI Matplotlib Rietveld figure."""
    fig = Figure(figsize=(8.0, 5.0), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    res: RefinementResult | None = state.last_result
    pat: PatternResult | None = res.patterns[0] if (res is not None and res.patterns) else None

    if pat is not None and pat.x.size > 0:
        x = np.asarray(pat.x, dtype=np.float64)
        y_obs = np.where(np.isfinite(pat.y_obs), pat.y_obs, 0.0)
        y_calc = np.where(np.isfinite(pat.y_calc), pat.y_calc, 0.0) if pat.y_calc.size == x.size else None
        y_diff = np.where(np.isfinite(pat.y_diff), pat.y_diff, 0.0) if pat.y_diff.size == x.size else None
        bkg = np.where(np.isfinite(pat.bkg), pat.bkg, 0.0) if pat.bkg.size == x.size else None

        ax.plot(x, y_obs, linestyle="none", marker="o", markersize=2.0, color="#1f77b4", alpha=0.75, label="Yobs")
        if y_calc is not None:
            ax.plot(x, y_calc, color="#d62728", linewidth=1.3, label="Ycalc")
        if bkg is not None:
            ax.plot(x, bkg, color="#2ca02c", linestyle="--", linewidth=1.0, label="Bkg")

        y_min = float(np.min(y_obs))
        y_max = float(np.max(y_obs))
        if y_calc is not None:
            y_min = min(y_min, float(np.min(y_calc)))
            y_max = max(y_max, float(np.max(y_calc)))
        span = max(y_max - y_min, 1.0)

        # Draw hkl ticks per phase in the band below main pattern
        struct_names = {
            st.phase_idx: (st.phase_name or f"Phase {st.phase_idx}")
            for st in (res.structures if res is not None else [])
        }
        tick_cursor = y_min - 0.06 * span
        tick_step = 0.045 * span
        if pat.hkl_ticks:
            for idx_t, (p_idx, ticks_arr) in enumerate(sorted(pat.hkl_ticks.items())):
                arr = np.asarray(ticks_arr, dtype=np.float64)
                arr = arr[np.isfinite(arr) & (arr >= float(np.min(x))) & (arr <= float(np.max(x)))]
                if arr.size > 0:
                    col = _PLOT_PHASE_COLORS[idx_t % len(_PLOT_PHASE_COLORS)]
                    lbl = f"hkl ({struct_names.get(int(p_idx), f'Phase {p_idx}')})"
                    ax.vlines(
                        arr,
                        tick_cursor - 0.03 * span,
                        tick_cursor,
                        colors=col,
                        linewidth=0.9,
                        label=lbl,
                    )
                tick_cursor -= tick_step

        if y_diff is not None:
            diff_max = float(np.max(y_diff))
            diff_offset = tick_cursor - 0.05 * span - diff_max
            ax.axhline(diff_offset, color="#aaaaaa", linestyle=":", linewidth=0.8)
            ax.plot(x, y_diff + diff_offset, color="#555555", linewidth=0.95, label="Ydiff")

        ax.set_xlim(float(np.min(x)), float(np.max(x)))
        ax.set_xlabel("2theta (deg)", fontsize=10)
        ax.set_ylabel("Intensity (counts)", fontsize=10)

        title_name = state.current_inp_path.name if state.current_inp_path is not None else "Refinement"
        ax.set_title(f"Rietveld Diffraction Fit — {title_name}", fontsize=11, fontweight="bold")

        stats_lines = [
            f"Rwp = {res.r_wp:.3f}%",
            f"Rp  = {res.r_p:.3f}%",
            f"Rexp = {res.r_exp:.3f}%",
            f"GoF = {res.gof:.3f}",
        ]
        if res.weighted_dw:
            stats_lines.append(f"DW  = {res.weighted_dw:.3f}")
        ax.text(
            0.98,
            0.96,
            "\n".join(stats_lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#cccccc"},
        )
        ax.legend(loc="upper left", fontsize=8, frameon=True)
    elif state.loaded_scans and any(sc.pattern is not None and sc.x.size > 0 for sc in state.loaded_scans):
        valid_scans = [sc for sc in state.loaded_scans if sc.pattern is not None and sc.x.size > 0]
        sc0 = valid_scans[0]
        ax.plot(sc0.x, sc0.y, color="#1f77b4", linewidth=1.1, label=sc0.label or "Yobs")
        ax.set_xlabel("2theta (deg)", fontsize=10)
        ax.set_ylabel("Intensity (counts)", fontsize=10)
        ax.set_title(f"Diffraction Pattern — {sc0.label}", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5)
    else:
        ax.plot([0.0, 1.0], [0.0, 0.0], color="#cccccc", linewidth=0.8)
        ax.text(
            0.5,
            0.5,
            "No diffraction pattern loaded",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=11,
            color="#666666",
        )
        ax.set_xlabel("2theta (deg)", fontsize=10)
        ax.set_ylabel("Intensity (counts)", fontsize=10)
        ax.set_title("Crystra Diffraction Report", fontsize=11, fontweight="bold")

    ax.grid(True, linestyle=":", alpha=0.35)
    fig.tight_layout()
    return fig


def export_svg(state: ProjectState, path: str | Path) -> Path:
    """Export publication-quality vector SVG Rietveld plot."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig = _build_rietveld_figure(state, dpi=150)
    try:
        fig.savefig(p, format="svg", bbox_inches="tight")
    finally:
        fig.clear()
    return p


def export_pdf(state: ProjectState, path: str | Path) -> Path:
    """Export publication-quality vector PDF Rietveld plot."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig = _build_rietveld_figure(state, dpi=300)
    try:
        fig.savefig(p, format="pdf", bbox_inches="tight")
    finally:
        fig.clear()
    return p


def export_png(state: ProjectState, path: str | Path) -> Path:
    """Export high-DPI PNG Rietveld plot (`2400x1500` at 300 DPI)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig = _build_rietveld_figure(state, dpi=300)
    try:
        fig.savefig(p, format="png", dpi=300)
    finally:
        fig.clear()
    return p


def _extract_phase_wt_map(res: RefinementResult | None) -> dict[int, tuple[float | None, float | None]]:
    wt_map: dict[int, tuple[float | None, float | None]] = {}
    if res is None:
        return wt_map
    qs = res.quant_summary
    phases = getattr(qs, "phases", None) if qs is not None else None
    if phases is None and isinstance(qs, dict):
        phases = qs.get("phases")
    if phases:
        for pq in phases:
            if isinstance(pq, dict):
                idx = int(pq.get("phase_idx", len(wt_map)))
                wt = pq.get("weight_percent")
                esd = pq.get("weight_percent_esd")
            else:
                idx = int(getattr(pq, "phase_idx", len(wt_map)))
                wt = getattr(pq, "weight_percent", None)
                esd = getattr(pq, "weight_percent_esd", None)
            wt_map[idx] = (
                float(wt) if wt is not None else None,
                float(esd) if esd is not None else None,
            )
    for st in res.structures:
        if st.phase_idx not in wt_map and st.weight_percent is not None:
            wt_map[st.phase_idx] = (float(st.weight_percent), st.weight_percent_esd)
    return wt_map


def export_docx(state: ProjectState, path: str | Path) -> Path:
    """Export a formatted Word (.docx) crystallographic report with tables & embedded figure."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    doc_word = docx.Document()
    doc_word.add_heading("Crystra Refinement Report", level=1)

    inp_name = str(state.current_inp_path) if state.current_inp_path is not None else "<unsaved>"
    doc_word.add_paragraph(f"Project File: {inp_name}")

    res = state.last_result
    if res is not None:
        doc_word.add_paragraph(
            f"Mode: {res.mode} | Converged: {res.converged} | "
            f"Iterations: {res.iters_run} | Cycles: {res.cycles_run}"
        )
        if res.stop_reason:
            doc_word.add_paragraph(f"Stop Reason: {res.stop_reason}")

        doc_word.add_heading("Fit Quality Metrics", level=2)
        stats_rows = [
            ("Rwp (%)", f"{res.r_wp:.4f}"),
            ("Rp (%)", f"{res.r_p:.4f}"),
            ("Rexp (%)", f"{res.r_exp:.4f}"),
            ("GoF", f"{res.gof:.4f}"),
            ("Weighted Durbin-Watson", f"{res.weighted_dw:.4f}"),
            ("Chi2", f"{res.chi2:.4f}"),
            ("Iterations", str(res.iters_run)),
        ]
        tbl = doc_word.add_table(rows=1, cols=2)
        tbl.style = "Table Grid"
        tbl.rows[0].cells[0].text = "Metric"
        tbl.rows[0].cells[1].text = "Value"
        for k, v in stats_rows:
            row_c = tbl.add_row().cells
            row_c[0].text = k
            row_c[1].text = v

        wt_map = _extract_phase_wt_map(res)
        non_dummy = [st for st in res.structures if not st.is_dummy]
        if non_dummy:
            doc_word.add_heading("Phase & Unit-Cell Parameters", level=2)
            p_tbl = doc_word.add_table(rows=1, cols=10)
            p_tbl.style = "Table Grid"
            headers = ["Phase", "Space Group", "a (A)", "b (A)", "c (A)", "alpha", "beta", "gamma", "R_Bragg (%)", "wt%"]
            for ci, htxt in enumerate(headers):
                p_tbl.rows[0].cells[ci].text = htxt
            for st in non_dummy:
                wt_v, wt_e = wt_map.get(st.phase_idx, (st.weight_percent, st.weight_percent_esd))
                rc = p_tbl.add_row().cells
                rc[0].text = st.phase_name or f"Phase {st.phase_idx}"
                rc[1].text = st.sp_grp_char or "--"
                rc[2].text = _format_val_esd(st.a, st.esds.get("a"), ".5f")
                rc[3].text = _format_val_esd(st.b, st.esds.get("b"), ".5f")
                rc[4].text = _format_val_esd(st.c, st.esds.get("c"), ".5f")
                rc[5].text = _format_val_esd(st.al, st.esds.get("al"), ".3f")
                rc[6].text = _format_val_esd(st.be, st.esds.get("be"), ".3f")
                rc[7].text = _format_val_esd(st.ga, st.esds.get("ga"), ".3f")
                rc[8].text = f"{st.r_bragg:.3f}" if st.r_bragg is not None else "--"
                rc[9].text = _format_val_esd(wt_v, wt_e, ".2f")

            atom_rows: list[tuple[str, dict[str, Any]]] = []
            for st in non_dummy:
                pname = st.phase_name or f"Phase {st.phase_idx}"
                for at in st.atoms:
                    atom_rows.append((pname, at))
            if atom_rows:
                doc_word.add_heading("Atomic Coordinates", level=2)
                a_tbl = doc_word.add_table(rows=1, cols=8)
                a_tbl.style = "Table Grid"
                for ci, htxt in enumerate(["Phase", "Site", "Atom", "x", "y", "z", "occ", "Beq"]):
                    a_tbl.rows[0].cells[ci].text = htxt
                for pname, at in atom_rows:
                    rc = a_tbl.add_row().cells
                    rc[0].text = pname
                    rc[1].text = str(at.get("site", ""))
                    rc[2].text = str(at.get("atom", ""))
                    rc[3].text = _format_val_esd(at.get("x"), at.get("x_esd"), ".5f")
                    rc[4].text = _format_val_esd(at.get("y"), at.get("y_esd"), ".5f")
                    rc[5].text = _format_val_esd(at.get("z"), at.get("z_esd"), ".5f")
                    rc[6].text = _format_val_esd(at.get("occ"), at.get("occ_esd"), ".4f")
                    rc[7].text = _format_val_esd(at.get("beq"), at.get("beq_esd"), ".4f")
    else:
        doc_word.add_paragraph("No completed refinement result yet; summary reflects current workspace state.")

    doc_word.add_heading("Diffraction Profile Figure", level=2)
    fig = _build_rietveld_figure(state, dpi=220)
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    finally:
        fig.clear()
    buf.seek(0)
    doc_word.add_picture(buf, width=Inches(6.2))

    doc_word.save(str(p))
    return p


def export_csv(state: ProjectState, path: str | Path) -> Path:
    """Export diffraction curve data (or parameter/reflection summary) as CSV with finite floats."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    res = state.last_result

    with p.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if res is not None and res.patterns and res.patterns[0].x.size >= 2:
            pat = res.patterns[0]
            n = int(pat.x.size)
            writer.writerow(["two_theta", "y_obs", "y_calc", "y_diff", "bkg", "sigma"])
            for i in range(n):
                x_v = _finite_float(pat.x[i])
                yo_v = _finite_float(pat.y_obs[i]) if pat.y_obs.size == n else 0.0
                yc_v = _finite_float(pat.y_calc[i]) if pat.y_calc.size == n else 0.0
                yd_v = _finite_float(pat.y_diff[i]) if pat.y_diff.size == n else (yo_v - yc_v)
                bk_v = _finite_float(pat.bkg[i]) if pat.bkg.size == n else 0.0
                sg_v = _finite_float(pat.sigma[i], 1.0) if pat.sigma.size == n else 1.0
                writer.writerow([f"{x_v:.6f}", f"{yo_v:.6f}", f"{yc_v:.6f}", f"{yd_v:.6f}", f"{bk_v:.6f}", f"{sg_v:.6f}"])
        elif state.loaded_scans and any(sc.pattern is not None and sc.x.size >= 2 for sc in state.loaded_scans):
            sc0 = next(sc for sc in state.loaded_scans if sc.pattern is not None and sc.x.size >= 2)
            n = int(sc0.x.size)
            writer.writerow(["two_theta", "y_obs", "sigma"])
            for i in range(n):
                x_v = _finite_float(sc0.x[i])
                yo_v = _finite_float(sc0.y[i])
                sg_v = _finite_float(sc0.sigma[i], 1.0) if (sc0.sigma is not None and sc0.sigma.size == n) else 1.0
                writer.writerow([f"{x_v:.6f}", f"{yo_v:.6f}", f"{sg_v:.6f}"])
        elif res is not None and res.structures and any(len(st.reflections) >= 2 for st in res.structures):
            st0 = next(st for st in res.structures if len(st.reflections) >= 2)
            writer.writerow(["H", "K", "L", "D_spacing", "F2_calc", "F2_meas"])
            for r in st0.reflections:
                writer.writerow(
                    [
                        int(r.get("H", 0)),
                        int(r.get("K", 0)),
                        int(r.get("L", 0)),
                        f"{_finite_float(r.get('D_spacing')):.6f}",
                        f"{_finite_float(r.get('I_no_scale_pks', _finite_float(r.get('Fcalc')) ** 2)):.6f}",
                        f"{_finite_float(r.get('Iobs_no_scale_pks')):.6f}",
                    ]
                )
        elif res is not None and len(res.params) >= 2:
            writer.writerow(["index", "name", "value", "esd"])
            for idx, (pkey, pval) in enumerate(res.params.items()):
                name = getattr(pval, "name", str(pkey))
                val = _finite_float(getattr(pval, "value", pval))
                esd = _finite_float(getattr(pval, "esd", 0.0))
                writer.writerow([idx, name, f"{val:.8g}", f"{esd:.8g}"])
        else:
            writer.writerow(["metric", "value", "esd"])
            r_wp = _finite_float(res.r_wp) if res is not None else 0.0
            r_p = _finite_float(res.r_p) if res is not None else 0.0
            r_exp = _finite_float(res.r_exp) if res is not None else 0.0
            gof = _finite_float(res.gof, 1.0) if res is not None else 1.0
            writer.writerow(["Rwp", f"{r_wp:.6f}", "0.0"])
            writer.writerow(["Rp", f"{r_p:.6f}", "0.0"])
            writer.writerow(["Rexp", f"{r_exp:.6f}", "0.0"])
            writer.writerow(["GoF", f"{gof:.6f}", "0.0"])
    return p


def _eval_node_param(doc: Any, node: AstNode, key: str, default: float) -> float:
    pdef = node.node_params.get(key)
    if not isinstance(pdef, ParamDef):
        raw = node.attrs.get(key)
        if isinstance(raw, (int, float)):
            return float(raw)
        return default
    if pdef.expr is not None and doc is not None:
        try:
            ctx = doc.make_eval_context(scope_node=pdef.owner_node or node)
            return float(pdef.expr.eval_float(ctx))
        except Exception:
            pass
    return float(pdef.initial_value)


def export_cif(state: ProjectState, path: str | Path) -> Path:
    """Export refined structure CIF (`export_phase_cif`), with pre-fit AST `StrNode` fallback."""
    p = Path(path)
    res = state.last_result
    if res is not None and res.structures:
        for st in res.structures:
            if not st.is_dummy and st.cell_obj is not None and st.sg_obj is not None:
                return export_phase_cif(p, st)

    doc = state.doc
    if doc is None:
        raise RuntimeError("No structure loaded to export as CIF.")
    str_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, StrNode) and not n.is_dummy]
    if not str_nodes:
        raise RuntimeError("No crystal structure (`str`) found in project.")
    snode = str_nodes[0]
    a = _eval_node_param(doc, snode, "a", 1.0)
    b = _eval_node_param(doc, snode, "b", a)
    c = _eval_node_param(doc, snode, "c", a)
    al = _eval_node_param(doc, snode, "al", 90.0)
    be = _eval_node_param(doc, snode, "be", 90.0)
    ga = _eval_node_param(doc, snode, "ga", 90.0)
    cell = UnitCell(a=a, b=b, c=c, al=al, be=be, ga=ga)
    sg = SpaceGroup.from_symbol(snode.space_group or "P 1")

    sites: list[SiteModel] = []
    for ch in snode.children:
        if not isinstance(ch, SiteNode):
            continue
        x = _eval_node_param(doc, ch, "x", 0.0)
        y = _eval_node_param(doc, ch, "y", 0.0)
        z = _eval_node_param(doc, ch, "z", 0.0)
        beq = _eval_node_param(doc, ch, "beq", 0.5)
        occs: list[tuple[str, float]] = []
        for sp, occ_p in ch.occupancies:
            occ_val = occ_p.initial_value
            if occ_p.expr is not None:
                try:
                    ctx = doc.make_eval_context(scope_node=occ_p.owner_node or ch)
                    occ_val = float(occ_p.expr.eval_float(ctx))
                except Exception:
                    pass
            occs.append((sp, float(occ_val)))
        if not occs:
            occs.append(("X", 1.0))
        sites.append(SiteModel(xyz=(x, y, z), occupancies=tuple(occs), beq=beq, label=ch.site_name or "site"))
    return write_cif_str(p, cell, sg, sites, phase_name=snode.phase_name)


def export_fcf(state: ProjectState, path: str | Path) -> Path:
    """Export `.fcf` reflection table from refined `StructureResult`."""
    p = Path(path)
    res = state.last_result
    if res is not None and res.structures:
        for st in res.structures:
            if (
                not st.is_dummy
                and st.cell_obj is not None
                and st.sg_obj is not None
                and st.hkl_table is not None
                and st.reflections
            ):
                return export_phase_fcf(p, st)
    raise RuntimeError("No refined structure with reflections available for FCF export.")


__all__ = [
    "export_cif",
    "export_csv",
    "export_docx",
    "export_fcf",
    "export_pdf",
    "export_png",
    "export_svg",
]
