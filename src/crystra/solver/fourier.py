"""3D crystallographic Fourier & difference-Fourier electron-density map synthesis."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import UnitCell, generate_hkls
from crystra.crystal.structure_factor import (
    ScatteringFactorProvider,
    SiteModel,
    compute_structure_factors,
)
from crystra.crystal.symmetry import SpaceGroup
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import (
    AstNode,
    InpDocument,
    ParamDef,
    StrNode,
)
from crystra.inp.expr import EvalContext, ExprEvalError, ExprNode
from crystra.solver.problem import SolverConfigError, build_scoped_eval_context


@dataclass(frozen=True)
class FourierPeak:
    """Single 3D Fourier map electron-density extremum."""

    index: int
    x: float
    y: float
    z: float
    height: float
    multiplicity: int = 1
    cart_x: float = 0.0
    cart_y: float = 0.0
    cart_z: float = 0.0
    distance_to_nearest_atom: float | None = None
    nearest_atom: str | None = None


@dataclass
class FourierMapResult:
    """Computed 3D Fourier electron-density map and located peak list."""

    phase_idx: int
    phase_name: str
    formula: str
    grid_shape: tuple[int, int, int]
    min_grid_spacing: float
    extend_d_min: float | None
    density_grid: np.ndarray
    rho_min: float
    rho_max: float
    rho_rms: float
    peaks: list[FourierPeak] = field(default_factory=list)
    negative_peaks: list[FourierPeak] = field(default_factory=list)
    f_atom_types: dict[str, float] = field(default_factory=dict)
    units: str = "e/A^3"
    n_reflections_used: int = 0


def _eval_node_param_or_attr(
    str_node: StrNode,
    key: str,
    eval_ctx: EvalContext,
) -> float | None:
    raw = str_node.node_params.get(key)
    if raw is None:
        raw = str_node.attrs.get(key)
    if raw is None:
        return None
    if isinstance(raw, ParamDef):
        if raw.expr is not None:
            return float(raw.expr.eval_float(eval_ctx))
        return float(raw.initial_value)
    if isinstance(raw, ExprNode):
        return float(raw.eval_float(eval_ctx))
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.strip())
        except ValueError:
            return None
    return None


def _is_fourier_enabled(str_node: StrNode, eval_ctx: EvalContext) -> bool:
    if bool(str_node.is_dummy):
        return False
    if "fourier_map" not in str_node.attrs and "fourier_map" not in str_node.node_params:
        return False
    raw = str_node.node_params.get("fourier_map", str_node.attrs.get("fourier_map"))
    if isinstance(raw, ParamDef):
        val = float(raw.expr.eval_float(eval_ctx)) if raw.expr is not None else float(raw.initial_value)
        return abs(val) > 1e-12
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return abs(float(raw)) > 1e-12
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return False
        try:
            return abs(float(s)) > 1e-12
        except ValueError:
            return True
    return bool(raw)


def _format_formula_label(formula_raw: Any) -> str:
    if isinstance(formula_raw, ParamDef):
        if formula_raw.expr is not None:
            return _expr_to_readable(formula_raw.expr)
        return str(formula_raw.initial_value)
    if isinstance(formula_raw, ExprNode):
        return _expr_to_readable(formula_raw)
    return "Fobs"


def _expr_to_readable(expr: ExprNode) -> str:
    cls_name = type(expr).__name__
    if cls_name == "VarNode":
        return str(getattr(expr, "name", ""))
    if cls_name == "LiteralNode":
        v = getattr(expr, "value", 0.0)
        return str(int(v)) if isinstance(v, (int, float)) and float(v).is_integer() else str(v)
    if cls_name == "UnaryOpNode":
        return f"{getattr(expr, 'op', '')}{_expr_to_readable(getattr(expr, 'operand'))}"
    if cls_name == "BinaryOpNode":
        op = getattr(expr, "op", "")
        return f"({_expr_to_readable(getattr(expr, 'left'))} {op} {_expr_to_readable(getattr(expr, 'right'))})"
    if cls_name == "CallNode":
        fn = getattr(expr, "func", "")
        args = ", ".join(_expr_to_readable(a) for a in getattr(expr, "args", ()))
        return f"{fn}({args})"
    if cls_name in ("ConstantNode", "ScopedExprNode"):
        return _expr_to_readable(getattr(expr, "inner"))
    return "formula"


def _build_site_models_from_structure(st_result: Any) -> list[SiteModel]:
    models: list[SiteModel] = []
    by_label: dict[str, dict[str, Any]] = {}
    occ_by_label: dict[str, list[tuple[str, float]]] = {}
    order: list[str] = []
    for idx, atom in enumerate(getattr(st_result, "atoms", ()) or ()):
        lbl = str(atom.get("site") or f"site_{idx}")
        sp = str(atom.get("atom") or "C")
        occ = float(atom.get("occ", 1.0))
        if lbl not in by_label:
            by_label[lbl] = atom
            occ_by_label[lbl] = []
            order.append(lbl)
        occ_by_label[lbl].append((sp, occ))

    for lbl in order:
        atom = by_label[lbl]
        xyz = (float(atom["x"]), float(atom["y"]), float(atom["z"]))
        beq = float(atom.get("beq", 0.0))
        u6 = None
        if atom.get("has_adps"):
            u6 = (
                float(atom.get("u11", 0.0)),
                float(atom.get("u22", 0.0)),
                float(atom.get("u33", 0.0)),
                float(atom.get("u12", 0.0)),
                float(atom.get("u13", 0.0)),
                float(atom.get("u23", 0.0)),
            )
        models.append(
            SiteModel(
                xyz=xyz,
                occupancies=tuple(occ_by_label[lbl]),
                beq=beq,
                u6=u6,
                label=lbl,
            )
        )
    return models


def _periodic_min_cart_dist(
    frac_a: np.ndarray,
    frac_b: np.ndarray,
    metric_g: np.ndarray,
) -> float:
    df = (frac_a - frac_b + 0.5) % 1.0 - 0.5
    d2 = float(df @ metric_g @ df)
    return math.sqrt(max(d2, 0.0))


def _is_symmetry_equivalent(
    frac_a: np.ndarray,
    frac_b: np.ndarray,
    ops_r: Sequence[np.ndarray],
    ops_t: Sequence[np.ndarray],
    metric_g: np.ndarray,
    tol_angstrom: float,
) -> bool:
    for r_mat, t_vec in zip(ops_r, ops_t):
        img = (r_mat @ frac_b + t_vec) % 1.0
        if _periodic_min_cart_dist(frac_a, img, metric_g) <= tol_angstrom:
            return True
    return False


def _extract_peaks_from_grid(
    rho: np.ndarray,
    *,
    cell: UnitCell,
    sg: SpaceGroup,
    site_models: Sequence[SiteModel],
    positive: bool = True,
    max_peaks: int = 30,
    min_peak_dist_a: float = 0.45,
) -> list[FourierPeak]:
    field_arr = rho if positive else (-rho)
    nx, ny, nz = field_arr.shape
    from scipy.ndimage import maximum_filter

    local_max = maximum_filter(field_arr, size=3, mode="wrap")
    cand_mask = (field_arr == local_max) & (field_arr > 1e-8)
    coords = np.argwhere(cand_mask)
    if coords.size == 0:
        return []

    raw_cands: list[tuple[float, float, float, float]] = []
    for ix, iy, iz in coords:
        v0 = float(field_arr[ix, iy, iz])
        dx = 0.0
        dy = 0.0
        dz = 0.0

        # Compute per-axis sub-grid shifts cleanly
        vx_m = float(field_arr[(ix - 1) % nx, iy, iz])
        vx_p = float(field_arr[(ix + 1) % nx, iy, iz])
        denom_x = 2.0 * (vx_m - 2.0 * v0 + vx_p)
        if denom_x < -1e-12:
            dx = float(np.clip((vx_m - vx_p) / denom_x, -0.5, 0.5))

        vy_m = float(field_arr[ix, (iy - 1) % ny, iz])
        vy_p = float(field_arr[ix, (iy + 1) % ny, iz])
        denom_y = 2.0 * (vy_m - 2.0 * v0 + vy_p)
        if denom_y < -1e-12:
            dy = float(np.clip((vy_m - vy_p) / denom_y, -0.5, 0.5))

        vz_m = float(field_arr[ix, iy, (iz - 1) % nz])
        vz_p = float(field_arr[ix, iy, (iz + 1) % nz])
        denom_z = 2.0 * (vz_m - 2.0 * v0 + vz_p)
        if denom_z < -1e-12:
            dz = float(np.clip((vz_m - vz_p) / denom_z, -0.5, 0.5))

        h_corr = v0
        for dm, dp, dnm in ((vx_m, vx_p, denom_x), (vy_m, vy_p, denom_y), (vz_m, vz_p, denom_z)):
            if dnm < -1e-12:
                h_corr += -0.125 * ((dm - dp) ** 2) / dnm

        fx = ((ix + dx) / float(nx)) % 1.0
        fy = ((iy + dy) / float(ny)) % 1.0
        fz = ((iz + dz) / float(nz)) % 1.0
        signed_h = h_corr if positive else (-h_corr)
        raw_cands.append((abs(h_corr), signed_h, fx, fy, fz))

    raw_cands.sort(key=lambda item: item[0], reverse=True)

    ops_r = [op.R for op in sg.ops]
    ops_t = [op.t for op in sg.ops]
    metric_g = cell.metric_tensor
    ortho_l = cell.orthogonalization_matrix

    # Pre-expand symmetry images of known atoms for nearest-atom lookup
    atom_images: list[tuple[str, np.ndarray]] = []
    for sm in site_models:
        base_f = np.asarray(sm.xyz, dtype=np.float64) % 1.0
        seen_img: list[np.ndarray] = []
        for r_mat, t_vec in zip(ops_r, ops_t):
            img = (r_mat @ base_f + t_vec) % 1.0
            if not any(_periodic_min_cart_dist(img, prev, metric_g) < 1e-3 for prev in seen_img):
                seen_img.append(img)
                atom_images.append((sm.label or "atom", img))

    selected: list[tuple[np.ndarray, float, int]] = []
    for _mag, signed_h, fx, fy, fz in raw_cands:
        p_vec = np.array([fx, fy, fz], dtype=np.float64)
        merged = False
        for s_idx, (s_vec, s_h, s_mult) in enumerate(selected):
            if _is_symmetry_equivalent(p_vec, s_vec, ops_r, ops_t, metric_g, min_peak_dist_a):
                selected[s_idx] = (s_vec, s_h, s_mult + 1)
                merged = True
                break
        if merged:
            continue
        selected.append((p_vec, signed_h, 1))
        if len(selected) >= max_peaks:
            break

    peaks_out: list[FourierPeak] = []
    for idx, (p_vec, signed_h, mult_est) in enumerate(selected, start=1):
        # Compute Wyckoff multiplicity in unit cell
        unique_imgs: list[np.ndarray] = []
        for r_mat, t_vec in zip(ops_r, ops_t):
            img = (r_mat @ p_vec + t_vec) % 1.0
            if not any(_periodic_min_cart_dist(img, prev, metric_g) < 0.05 for prev in unique_imgs):
                unique_imgs.append(img)
        wyck_mult = max(len(unique_imgs), mult_est) if unique_imgs else mult_est

        cart = ortho_l @ p_vec
        nearest_lbl: str | None = None
        nearest_dist: float | None = None
        for albl, afrac in atom_images:
            d_a = _periodic_min_cart_dist(p_vec, afrac, metric_g)
            if nearest_dist is None or d_a < nearest_dist:
                nearest_dist = d_a
                nearest_lbl = albl

        peaks_out.append(
            FourierPeak(
                index=idx,
                x=float(p_vec[0]),
                y=float(p_vec[1]),
                z=float(p_vec[2]),
                height=float(signed_h),
                multiplicity=int(wyck_mult),
                cart_x=float(cart[0]),
                cart_y=float(cart[1]),
                cart_z=float(cart[2]),
                distance_to_nearest_atom=float(nearest_dist) if nearest_dist is not None else None,
                nearest_atom=nearest_lbl,
            )
        )
    return peaks_out


def compute_fourier_map(
    doc: InpDocument,
    str_node: StrNode,
    st_result: Any,
    *,
    data_reg: DataRegistry | None = None,
    eval_ctx: EvalContext | None = None,
) -> FourierMapResult:
    """Compute a 3D Fourier / difference-Fourier map in `e/A^3` for one `StrNode`."""
    reg = data_reg if data_reg is not None else get_default_registry()
    if eval_ctx is None:
        id_values = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        eval_ctx = build_scoped_eval_context(doc, id_values, scope_node=str_node)

    min_gs = _eval_node_param_or_attr(str_node, "min_grid_spacing", eval_ctx)
    if min_gs is None:
        min_gs = 0.3
    if not math.isfinite(min_gs) or min_gs <= 0.0:
        raise SolverConfigError(
            f"fourier_map min_grid_spacing must be > 0, got {min_gs!r}."
        )

    extend_d_min = _eval_node_param_or_attr(str_node, "extend_calculated_sphere_to", eval_ctx)
    if extend_d_min is not None and (not math.isfinite(extend_d_min) or extend_d_min <= 0.0):
        raise SolverConfigError(
            f"fourier_map extend_calculated_sphere_to must be > 0, got {extend_d_min!r}."
        )

    cell: UnitCell | None = getattr(st_result, "cell_obj", None)
    sg: SpaceGroup | None = getattr(st_result, "sg_obj", None)
    if cell is None or sg is None:
        raise SolverConfigError(
            f"fourier_map for phase {getattr(st_result, 'phase_name', '') or st_result.phase_idx!r} "
            "requires valid unit cell and space group."
        )
    if not sg.ops:
        raise SolverConfigError("No equivalent positions for fourier_map.")

    reflections = list(getattr(st_result, "reflections", ()) or ())
    if not reflections and extend_d_min is None:
        raise SolverConfigError(
            f"No hkls/reflections available for fourier_map on phase {st_result.phase_idx}."
        )

    # Parse optional f_atom_type / f_atom_quantity
    f_atom_types: dict[str, float] = {}
    for sym, qty_p in str_node.attrs.get("f_atom_type", ()):
        if isinstance(qty_p, ParamDef):
            q_val = float(qty_p.expr.eval_float(eval_ctx)) if qty_p.expr is not None else float(qty_p.initial_value)
        else:
            q_val = float(qty_p)
        f_atom_types[str(sym)] = q_val

    corr_f0_val = _eval_node_param_or_attr(str_node, "correct_for_atomic_scattering_factors", eval_ctx)
    correct_for_f0 = bool(corr_f0_val is not None and abs(corr_f0_val) > 1e-12)

    formula_p = str_node.node_params.get("fourier_map_formula") or str_node.attrs.get("fourier_map_formula")
    formula_label = _format_formula_label(formula_p)

    site_models = _build_site_models_from_structure(st_result)
    wavelength = float(getattr(st_result, "wavelength", None) or 1.540596)

    # Determine radiation & merge_friedel from str_node or hkl_table
    hkl_tab = getattr(st_result, "hkl_table", None)
    if hkl_tab is not None:
        merge_friedel = bool(hkl_tab.merge_friedel)
    else:
        dont_merge = (
            "dont_merge_Friedel_pairs" in str_node.attrs
            or "dont_merge_equivalent_reflections" in str_node.attrs
            or (
                str_node.parent is not None
                and (
                    "dont_merge_Friedel_pairs" in str_node.parent.attrs
                    or "dont_merge_equivalent_reflections" in str_node.parent.attrs
                )
            )
        )
        merge_friedel = not dont_merge
    radiation = "neutron" if ("neutron_data" in str_node.attrs or (str_node.parent and "neutron_data" in str_node.parent.attrs)) else "xray"

    # Build normalized unique-reflection records keyed by (h, k, l)
    refl_by_hkl: dict[tuple[int, int, int], dict[str, float]] = {}
    d_min_obs = math.inf
    for r in reflections:
        hv = int(r["H"])
        kv = int(r["K"])
        lv = int(r["L"])
        d_sp = float(r.get("D_spacing", 0.0))
        if d_sp > 0.0:
            d_min_obs = min(d_min_obs, d_sp)
        f_calc = float(r.get("Fcalc", 0.0))
        y_calc_r = float(r.get("Ycalc", 0.0))
        # Unobserved / outside-range reflections fallback to Fobs = Fcalc per TOPAS spec
        f_obs = float(r.get("Fobs", f_calc)) if y_calc_r > 1e-30 else f_calc
        refl_by_hkl[(hv, kv, lv)] = {
            "H": float(hv),
            "K": float(kv),
            "L": float(lv),
            "M": float(r.get("M", 1)),
            "D_spacing": d_sp,
            "Th": float(r.get("Th", 0.0)),
            "Xo": float(r.get("Xo", 0.0)),
            "Lam": float(r.get("Lam", wavelength)),
            "A01": float(r.get("A01", f_calc)),
            "A11": float(r.get("A11", 0.0)),
            "B01": float(r.get("B01", 0.0)),
            "B11": float(r.get("B11", 0.0)),
            "Fcalc": f_calc,
            "Fobs": f_obs,
        }

    # Extend calculated sphere to `extend_calculated_sphere_to` when requested
    if extend_d_min is not None and (extend_d_min < d_min_obs - 1e-6 or not refl_by_hkl):
        ext_hkls = generate_hkls(sg, cell, d_min=float(extend_d_min), merge_friedel=merge_friedel)
        ext_sf = compute_structure_factors(
            ext_hkls,
            site_models,
            cell,
            sg,
            radiation=radiation,
            wavelength=wavelength,
            data_reg=reg,
            ignore_friedel_differences=merge_friedel,
        )
        for i in range(len(ext_hkls)):
            key = (int(ext_hkls.h[i]), int(ext_hkls.k[i]), int(ext_hkls.l[i]))
            if key in refl_by_hkl:
                continue
            d_sp = float(ext_hkls.d_spacing[i])
            f_calc = math.sqrt(max(0.0, float(ext_sf.F2[i])))
            s_th = wavelength / (2.0 * d_sp) if d_sp > 0.0 else 0.0
            th_r = math.asin(s_th) if abs(s_th) <= 1.0 else 0.0
            refl_by_hkl[key] = {
                "H": float(key[0]),
                "K": float(key[1]),
                "L": float(key[2]),
                "M": float(ext_hkls.mult[i]),
                "D_spacing": d_sp,
                "Th": th_r,
                "Xo": 2.0 * math.degrees(th_r),
                "Lam": wavelength,
                "A01": float(ext_sf.A01[i]),
                "A11": float(ext_sf.A11[i]),
                "B01": float(ext_sf.B01[i]),
                "B11": float(ext_sf.B11[i]),
                "Fcalc": f_calc,
                "Fobs": f_calc,  # unmeasured reflection uses Fobs = Fcalc
            }

    if not refl_by_hkl:
        raise SolverConfigError("No hkls for fourier_map.")

    # Optional sharpening by mean atomic scattering factor f0(s)/f0(0)
    sf_provider = ScatteringFactorProvider(data_reg=reg) if correct_for_f0 else None
    sharpen_species: list[tuple[str, float]] = []
    if correct_for_f0:
        if f_atom_types:
            sharpen_species = [(sym, qty) for sym, qty in f_atom_types.items() if qty > 0.0]
        elif site_models:
            counts_sp: dict[str, float] = {}
            for sm in site_models:
                for sp, occ in sm.occupancies:
                    counts_sp[sp] = counts_sp.get(sp, 0.0) + max(occ, 0.0)
            sharpen_species = list(counts_sp.items())

    f0_zero = 0.0
    if correct_for_f0 and sf_provider is not None and sharpen_species:
        for sp, qty in sharpen_species:
            try:
                f0_zero += qty * float(sf_provider.xray_f0(sp, 0.0))
            except Exception:
                pass

    # Evaluate formula per unique reflection & determine required FFT grid bounds
    ops_r = [op.R for op in sg.ops]
    ops_t = [op.t for op in sg.ops]

    expanded_entries: list[tuple[int, int, int, complex]] = []
    covered_hkls: set[tuple[int, int, int]] = set()
    max_abs_h = 1
    max_abs_k = 1
    max_abs_l = 1
    d_min_eff = math.inf

    for (hv, kv, lv), rec in refl_by_hkl.items():
        if rec["D_spacing"] > 0.0:
            d_min_eff = min(d_min_eff, rec["D_spacing"])

        f_real = rec["A01"] - rec["B11"]
        f_imag = rec["A11"] + rec["B01"]
        amp_calc = math.hypot(f_real, f_imag)

        if isinstance(formula_p, ParamDef) and formula_p.expr is not None:
            saved_res = dict(eval_ctx.reserved)
            try:
                eval_ctx.reserved.update(rec)
                f_map_amp = float(formula_p.expr.eval_float(eval_ctx))
            except ExprEvalError as exc:
                raise SolverConfigError(f"Error evaluating fourier_map_formula: {exc}") from exc
            finally:
                eval_ctx.reserved = saved_res
        elif isinstance(formula_p, ExprNode):
            saved_res = dict(eval_ctx.reserved)
            try:
                eval_ctx.reserved.update(rec)
                f_map_amp = float(formula_p.eval_float(eval_ctx))
            except ExprEvalError as exc:
                raise SolverConfigError(f"Error evaluating fourier_map_formula: {exc}") from exc
            finally:
                eval_ctx.reserved = saved_res
        else:
            f_map_amp = rec["Fobs"]

        if correct_for_f0 and sf_provider is not None and f0_zero > 0.0 and rec["D_spacing"] > 0.0:
            s_val = 0.5 / rec["D_spacing"]
            f0_s = 0.0
            for sp, qty in sharpen_species:
                try:
                    f0_s += qty * float(sf_provider.xray_f0(sp, s_val))
                except Exception:
                    pass
            ratio_f0 = max(f0_s / f0_zero, 0.1)
            f_map_amp /= ratio_f0

        if amp_calc > 1e-20 and f_map_amp != 0.0:
            f_map = f_map_amp * complex(f_real / amp_calc, f_imag / amp_calc)
        else:
            f_map = 0j

        h_vec = np.array([hv, kv, lv], dtype=np.int64)
        for r_mat, t_vec in zip(ops_r, ops_t):
            hp = r_mat.T @ h_vec
            hx, ky, lz = int(hp[0]), int(hp[1]), int(hp[2])
            phase = np.exp(-2j * np.pi * float(np.dot(h_vec, t_vec)))
            val = f_map * phase
            max_abs_h = max(max_abs_h, abs(hx))
            max_abs_k = max(max_abs_k, abs(ky))
            max_abs_l = max(max_abs_l, abs(lz))
            expanded_entries.append((hx, ky, lz, val))
            covered_hkls.add((hx, ky, lz))
            if merge_friedel:
                expanded_entries.append((-hx, -ky, -lz, np.conj(val)))

    if not merge_friedel:
        for hx, ky, lz, val in list(expanded_entries):
            if (-hx, -ky, -lz) not in covered_hkls:
                expanded_entries.append((-hx, -ky, -lz, np.conj(val)))
                covered_hkls.add((-hx, -ky, -lz))

    ds = min(min_gs, max(0.05, 0.5 * d_min_eff)) if math.isfinite(d_min_eff) else min_gs
    nx = max(8, int(math.ceil(cell.a / ds)), 2 * max_abs_h + 2)
    ny = max(8, int(math.ceil(cell.b / ds)), 2 * max_abs_k + 2)
    nz = max(8, int(math.ceil(cell.c / ds)), 2 * max_abs_l + 2)

    grid = np.zeros((nx, ny, nz), dtype=np.complex128)
    counts = np.zeros((nx, ny, nz), dtype=np.int32)
    for hx, ky, lz, val in expanded_entries:
        ix = hx % nx
        iy = ky % ny
        iz = lz % nz
        grid[ix, iy, iz] += val
        counts[ix, iy, iz] += 1

    nz_mask = counts > 0
    grid[nz_mask] /= counts[nz_mask]

    # structure_factor.py uses exp(+2pi i h.r), so inverse transform is (1/V) * Re(fftn(grid))
    rho = np.fft.fftn(grid).real / float(cell.volume)

    rho_min = float(np.min(rho))
    rho_max = float(np.max(rho))
    rho_rms = float(np.sqrt(np.mean(rho * rho)))

    pos_peaks = _extract_peaks_from_grid(
        rho, cell=cell, sg=sg, site_models=site_models, positive=True
    )
    neg_peaks = _extract_peaks_from_grid(
        rho, cell=cell, sg=sg, site_models=site_models, positive=False
    )

    return FourierMapResult(
        phase_idx=int(st_result.phase_idx),
        phase_name=str(getattr(st_result, "phase_name", "") or f"phase_{st_result.phase_idx}"),
        formula=formula_label,
        grid_shape=(nx, ny, nz),
        min_grid_spacing=float(min_gs),
        extend_d_min=float(extend_d_min) if extend_d_min is not None else None,
        density_grid=rho,
        rho_min=rho_min,
        rho_max=rho_max,
        rho_rms=rho_rms,
        peaks=pos_peaks,
        negative_peaks=neg_peaks,
        f_atom_types=f_atom_types,
        units="e/A^3",
        n_reflections_used=len(refl_by_hkl),
    )


def apply_fourier_maps(
    doc: InpDocument,
    result: Any,
    *,
    base_dir: Path | None = None,
    data_reg: DataRegistry | None = None,
) -> list[FourierMapResult]:
    """Compute and attach `FourierMapResult`s for every enabled `StrNode` in `doc`."""
    _ = base_dir
    reg = data_reg if data_reg is not None else get_default_registry()

    id_values = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
    for key, pr in getattr(result, "params", {}).items():
        if isinstance(key, int) and hasattr(pr, "value"):
            id_values[key] = float(pr.value)

    all_phases = [
        n
        for n in doc.root.iter_subtree()
        if n.node_type in ("str", "hkl_Is", "d_Is", "xo_Is")
    ]
    struct_by_idx = {int(s.phase_idx): s for s in getattr(result, "structures", ())}

    computed: list[FourierMapResult] = []
    for p_idx, pnode in enumerate(all_phases):
        if not isinstance(pnode, StrNode):
            continue
        eval_ctx = build_scoped_eval_context(doc, id_values, scope_node=pnode)
        if not _is_fourier_enabled(pnode, eval_ctx):
            continue
        st = struct_by_idx.get(p_idx)
        if st is None:
            raise SolverConfigError(
                f"fourier_map requested on phase {p_idx}, but no StructureResult was produced."
            )
        fm = compute_fourier_map(doc, pnode, st, data_reg=reg, eval_ctx=eval_ctx)
        st.fourier_maps.append(fm)
        computed.append(fm)

    if computed:
        result.fourier_maps.extend(computed)
    return computed


def format_fourier_peaks_comment(fm: FourierMapResult, *, max_peaks: int = 20, indent: str = "\t\t") -> str:
    """Format `FourierMapResult` peaks as TOPAS `'` comments safe for `.out` re-input."""
    lines = [
        f"{indent}' fourier_map peaks ({fm.formula}, grid={fm.grid_shape[0]}x{fm.grid_shape[1]}x{fm.grid_shape[2]}, x y z height[{fm.units}]):"
    ]
    if not fm.peaks:
        lines.append(f"{indent}'   (no positive peaks located)")
    else:
        for pk in fm.peaks[:max_peaks]:
            near_str = (
                f"  near {pk.nearest_atom} ({pk.distance_to_nearest_atom:.3f} A)"
                if pk.nearest_atom is not None and pk.distance_to_nearest_atom is not None
                else ""
            )
            lines.append(
                f"{indent}'   Q{pk.index:<3d} {pk.x:9.5f} {pk.y:9.5f} {pk.z:9.5f} {pk.height:11.4f}  mult={pk.multiplicity}{near_str}"
            )
    return "\n".join(lines)


def _run_fourier_session(session_ctx: Any) -> Any:
    from crystra.solver.rietveld import _run_rietveld_session

    res = _run_rietveld_session(session_ctx)
    return res


def _register_fourier_mode() -> None:
    try:
        from crystra.solver import runner as _runner

        if "fourier_map" not in _runner._MODE_REGISTRY:
            _runner.register_mode("fourier_map", _run_fourier_session)
    except Exception:
        pass


_register_fourier_mode()


__all__ = [
    "FourierMapResult",
    "FourierPeak",
    "apply_fourier_maps",
    "compute_fourier_map",
    "format_fourier_peaks_comment",
]
