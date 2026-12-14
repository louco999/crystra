"""Phase 3 TOPAS `.out` structure-preserving writer and custom formatted output engine."""

from __future__ import annotations

import difflib
import fnmatch
import math
import os
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from crystra.inp.ast_nodes import (
    AstNode,
    DIsNode,
    DirectiveNode,
    HklIsNode,
    InpDocument,
    OutNode,
    OutRecordNode,
    ParamDef,
    SiteNode,
    StrNode,
    XddNode,
    XddScrNode,
    XoIsNode,
)
import numpy as np

from crystra.inp.expr import CallNode, EvalContext, ExprEvalError, ExprNode, LiteralNode, VarNode, eval_expr_vectorized
from crystra.inp.lexer import TokenKind, decode_inp_bytes, tokenize_inp
from crystra.inp.preprocessor import strip_comments

__all__ = [
    "OutWriteError",
    "format_value_esd_v",
    "render_inp_text",
    "render_out_text",
    "resolve_out_path",
    "write_custom_outputs",
    "write_out",
    "write_prm_vals",
]


class OutWriteError(Exception):
    """Error raised during `.out` rendering, formatted output evaluation, or file writing."""


# ---------------------------------------------------------------------------
# Keyword Precision Classes
# ---------------------------------------------------------------------------

_FMT_6F_KEYWORDS: frozenset[str] = frozenset({"a", "b", "c"})

_FMT_3F_KEYWORDS: frozenset[str] = frozenset({
    "cell_volume",
    "volume",
    "cell_mass",
    "weight_percent",
    "spiked_phase_measured_weight_percent",
})

_FMT_5F_KEYWORDS: frozenset[str] = frozenset({
    "al",
    "be",
    "ga",
    "x",
    "y",
    "z",
    "occ",
    "beq",
    "u11",
    "u22",
    "u33",
    "u12",
    "u13",
    "u23",
    "CS_L",
    "CS_G",
    "Strain_L",
    "Strain_G",
    "ZE",
    "SD",
    "circles_conv",
    "one_on_x_conv",
    "exp_conv_const",
    "hat",
    "whole_hat",
    "half_hat",
    "hat_height",
    "filament_length",
    "sample_length",
    "receiving_slit_length",
    "primary_soller_angle",
    "secondary_soller_angle",
    "th2_offset",
    "capillary_diameter_mm",
    "capillary_u_cm_inv",
    "lpsd_th2_angular_range_degrees",
    "lpsd_equitorial_divergence_degrees",
    "lpsd_equitorial_sample_length_mm",
    "prm",
    "local",
    "prm_with_error",
    "sh_Cij_prm",
    "Phase_LAC_1_on_cm",
    "Phase_Density_g_on_cm3",
    "Mixture_LAC_1_on_cm",
    "ta",
    "tb",
    "tc",
    "tx",
    "ty",
    "tz",
    "qa",
    "qb",
    "qc",
    "qx",
    "qy",
    "qz",
    "ux",
    "uy",
    "uz",
    "rx",
    "ry",
    "rz",
    "rotate",
    "z_matrix",
    "z_matrix_radius",
    "z_matrix_angle",
    "Flack",
    "march_dollase",
    "Absorption",
    "One_on_X",
    "la",
    "lo",
    "lh",
    "lg",
    "mlx",
    "mly",
    "mlz",
    "mg",
})

_FMT_9G_KEYWORDS: frozenset[str] = frozenset({
    "ymin_on_ymax",
    "scale",
    "scale_pks",
    "bkg",
    "xo",
    "d",
    "lor_fwhm",
    "gauss_fwhm",
    "pv_lor",
    "pv_fwhm",
    "spv_h1",
    "spv_h2",
    "spv_l1",
    "spv_l2",
    "h1",
    "h2",
    "m1",
    "m2",
    "corrected_weight_percent",
    "weight_percent_amorphous",
    "mixture_density_g_on_cm3",
    "mixture_MAC",
    "phase_MAC",
    "degree_of_crystallinity",
    "crystalline_area",
    "amorphous_area",
    "r_wp",
    "r_exp",
    "r_p",
    "gof",
    "r_wp_dash",
    "r_p_dash",
    "r_exp_dash",
    "weighted_Durbin_Watson",
    "r_bragg",
    "out_eqn",
})

_R_FACTOR_ATTR_KEYS: frozenset[str] = frozenset({
    "r_wp",
    "r_p",
    "r_exp",
    "gof",
    "r_wp_dash",
    "r_p_dash",
    "r_exp_dash",
    "weighted_Durbin_Watson",
})

_STRUCT_BLOCK_KEYWORDS: frozenset[str] = frozenset({
    "C_matrix_normalized",
    "C_matrix",
    "A_matrix_normalized",
    "A_matrix",
    "elemental_composition",
    "append_bond_lengths",
    "append_cartesian",
    "append_fractional",
})


def _check_finite(val: float, context: str) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
        raise OutWriteError(f"Non-finite numeric output in {context}: {val!r}")
    return float(val)


def _precision_kind(keyword: str, owner_node: AstNode | None = None) -> str:
    if keyword in _FMT_6F_KEYWORDS:
        return "6f"
    if keyword in _FMT_3F_KEYWORDS:
        return "3f"
    if keyword in _FMT_5F_KEYWORDS:
        return "5f"
    if keyword == "I":
        if owner_node is not None and (
            isinstance(owner_node, HklIsNode) or getattr(owner_node, "node_type", "") == "hkl_Is"
        ):
            return "5f"
        return "9g"
    if keyword.startswith("bkg_") or keyword in _FMT_9G_KEYWORDS:
        return "9g"
    # Named march_dollase parameter has keyword == md_name and owner_node != None
    if owner_node is not None and any(
        isinstance(ch, DirectiveNode) and ch.keyword == "march_dollase" and ch.name == keyword
        for ch in owner_node.children
    ):
        return "5f"
    return "9g"


def _format_number_by_kind(val: float, kind: str, context: str = "value") -> str:
    fval = _check_finite(val, context)
    if fval == 0.0:
        fval = 0.0
    if kind == "6f":
        s = f"{fval:.6f}"
        return "0.000000" if s == "-0.000000" else s
    if kind == "5f":
        s = f"{fval:.5f}"
        return "0.00000" if s == "-0.00000" else s
    if kind == "3f":
        s = f"{fval:.3f}"
        return "0.000" if s == "-0.000" else s
    s = f"{fval:.9g}"
    return "0" if s == "-0" else s


def _format_keyword_number(val: float, keyword: str, owner_node: AstNode | None = None) -> str:
    kind = _precision_kind(keyword, owner_node)
    return _format_number_by_kind(val, kind, keyword)


def format_value_esd_v(value: float, esd: float | None = None) -> str:
    """Format a value and optional ESD using IUCr rule-of-19 for TOPAS ``%V``.

    - When ``esd`` is ``None`` or ``<= 0``, formats ``value`` with ``%.7g``.
    - When ``esd > 0``, keeps 2 significant digits if leading two digits are ``<= 19``,
      otherwise 1 significant digit (padding integer tens+ zeros when needed, e.g. ``650(20)``).
    """
    fval = _check_finite(value, "%V value")
    if fval == 0.0:
        fval = 0.0
    if esd is None or esd <= 0.0:
        if esd is not None:
            _check_finite(esd, "%V esd")
        s = f"{fval:.7g}"
        return "0" if s == "-0" else s

    fesd = _check_finite(esd, "%V esd")
    d_esd = Decimal(f"{fesd:.15g}")
    exp = d_esd.adjusted()
    scaled = d_esd.scaleb(-exp)  # in [1, 10)
    two_dig = int((scaled * Decimal(10)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    p = exp - 1 if two_dig <= 19 else exp
    q = Decimal(1).scaleb(p)

    esd_units = int((d_esd / q).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    d_val = Decimal(f"{fval:.15g}")

    if p >= 0:
        scale_int = 10**p
        esd_str = str(esd_units * scale_int)
        val_units = int((d_val / q).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        val_int = val_units * scale_int
        val_str = "0" if val_int == 0 else str(val_int)
        return f"{val_str}({esd_str})"

    ndec = -p
    esd_str = str(esd_units)
    val_rounded = d_val.quantize(q, rounding=ROUND_HALF_UP)
    if val_rounded == 0:
        val_rounded = Decimal("0").quantize(q)
    val_str = f"{val_rounded:.{ndec}f}"
    return f"{val_str}({esd_str})"


# ---------------------------------------------------------------------------
# Duck-Typed Results Adapter
# ---------------------------------------------------------------------------


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj:
                return obj[name]
        return default
    for name in names:
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


def _has_field(obj: Any, *names: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, Mapping):
        for n in names:
            if n in obj:
                return True
        return False
    for n in names:
        if hasattr(obj, n) and getattr(obj, n) is not None:
            return True
    return False


@dataclass
class _ParamResult:
    value: float | None = None
    esd: float | None = None
    limit_tag: str | None = None
    refined: bool | None = None


def _normalize_limit_tag(raw: Any) -> str | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.startswith("_LIMIT_MIN_") or s.startswith("_LIMIT_MAX_"):
            return s
        if s.startswith("LIMIT_MIN_") or s.startswith("LIMIT_MAX_"):
            return f"_{s}"
        raise OutWriteError(f"Invalid limit tag format: {raw!r}")
    if isinstance(raw, (tuple, list)) and len(raw) == 2:
        kind_raw, bound_raw = raw
        kind_s = str(kind_raw).strip().upper()
        if kind_s in ("MIN", "LIMIT_MIN", "_LIMIT_MIN"):
            kind_s = "MIN"
        elif kind_s in ("MAX", "LIMIT_MAX", "_LIMIT_MAX"):
            kind_s = "MAX"
        else:
            raise OutWriteError(f"Invalid limit kind: {kind_raw!r}")
        bval = _check_finite(float(bound_raw), "limit bound")
        if bval == 0.0:
            bval = 0.0
        if bval.is_integer() and abs(bval) < 1e12:
            bstr = str(int(bval))
        else:
            bstr = f"{bval:.9g}"
        return f"_LIMIT_{kind_s}_{bstr}"
    if isinstance(raw, Mapping):
        kind = _get_field(raw, "kind", "limit_kind")
        val = _get_field(raw, "val", "limit_val", "bound")
        if kind is not None and val is not None:
            return _normalize_limit_tag((kind, val))
    return None


@dataclass
class _ResultView:
    raw: Any
    iters_run: int | None = None
    r_wp: float | None = None
    r_p: float | None = None
    r_exp: float | None = None
    gof: float | None = None
    r_wp_dash: float | None = None
    r_p_dash: float | None = None
    r_exp_dash: float | None = None
    weighted_dw: float | None = None
    params_by_key: dict[str | int, _ParamResult] = field(default_factory=dict)
    r_bragg_by_phase: Any = None
    patterns: list[Any] = field(default_factory=list)
    structures: list[Any] = field(default_factory=list)
    reflections: Any = None
    quant_summary: Any = None
    corr_matrix: Any = None
    corr_labels: list[str] | None = None
    c_matrix: Any = None
    a_matrix: Any = None
    a_matrix_norm: Any = None
    extra_state: dict[str, Any] = field(default_factory=dict)
    callbacks: dict[str, Any] = field(default_factory=dict)
    prm_history: list[Any] = field(default_factory=list)
    rwp_history: list[float] = field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: Any) -> _ResultView:
        if raw is None:
            return cls(raw=None)
        if isinstance(raw, cls):
            return raw
        _raw_d = getattr(raw, "__dict__", None)
        if _raw_d is not None:
            _cv = _raw_d.get("_cached_out_view")
            if _cv is not None and getattr(_cv, "raw", None) is raw:
                return _cv

        view = cls(raw=raw)
        iters_val = _get_field(raw, "iters_run", "iters")
        if iters_val is not None:
            view.iters_run = int(iters_val)

        for attr, aliases in (
            ("r_wp", ("r_wp",)),
            ("r_p", ("r_p",)),
            ("r_exp", ("r_exp",)),
            ("gof", ("gof",)),
            ("r_wp_dash", ("r_wp_dash",)),
            ("r_p_dash", ("r_p_dash",)),
            ("r_exp_dash", ("r_exp_dash",)),
            ("weighted_dw", ("weighted_dw", "weighted_Durbin_Watson")),
        ):
            v = _get_field(raw, *aliases)
            if v is not None:
                setattr(view, attr, _check_finite(float(v), attr))

        raw_params = _get_field(raw, "params")
        if isinstance(raw_params, Mapping):
            for k, v in raw_params.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    view.params_by_key[k] = _ParamResult(value=_check_finite(float(v), f"param {k}"))
                elif v is not None:
                    val_v = _get_field(v, "value", "val", "initial_value")
                    esd_v = _get_field(v, "esd", "err", "sigma")
                    lim_v = _get_field(v, "limit_tag")
                    if lim_v is None and _has_field(v, "limit_kind", "limit_val"):
                        lk = _get_field(v, "limit_kind")
                        lv = _get_field(v, "limit_val")
                        if lk is not None and lv is not None:
                            lim_v = (lk, lv)
                    ref_v = _get_field(v, "refined", "is_refined", "has_backtick")
                    view.params_by_key[k] = _ParamResult(
                        value=_check_finite(float(val_v), f"param {k}") if val_v is not None else None,
                        esd=_check_finite(float(esd_v), f"param {k} esd") if esd_v is not None else None,
                        limit_tag=_normalize_limit_tag(lim_v),
                        refined=bool(ref_v) if ref_v is not None else None,
                    )

        raw_esds = _get_field(raw, "esds", "param_esds")
        if isinstance(raw_esds, Mapping):
            for k, ev in raw_esds.items():
                if ev is None:
                    continue
                f_ev = _check_finite(float(ev), f"esd {k}")
                entry = view.params_by_key.setdefault(k, _ParamResult())
                if entry.esd is None:
                    entry.esd = f_ev

        raw_limits = _get_field(raw, "limits", "param_limits")
        if isinstance(raw_limits, Mapping):
            for k, lv in raw_limits.items():
                if lv is None:
                    continue
                norm_lim = _normalize_limit_tag(lv)
                entry = view.params_by_key.setdefault(k, _ParamResult())
                if entry.limit_tag is None:
                    entry.limit_tag = norm_lim

        view.r_bragg_by_phase = _get_field(raw, "r_bragg_by_phase")
        pats = _get_field(raw, "patterns")
        if pats is not None:
            view.patterns = list(pats)
        structs = _get_field(raw, "structures")
        if structs is not None:
            view.structures = list(structs)
        view.reflections = _get_field(raw, "reflections", "phase_reflections")
        view.quant_summary = _get_field(raw, "quant_summary")
        view.corr_matrix = _get_field(raw, "corr_matrix", "C_matrix_normalized")
        labels = _get_field(raw, "corr_labels", "param_labels")
        if labels is not None:
            view.corr_labels = [str(x) for x in labels]
        view.c_matrix = _get_field(raw, "c_matrix", "C_matrix")
        view.a_matrix = _get_field(raw, "a_matrix", "A_matrix")
        view.a_matrix_norm = _get_field(raw, "a_matrix_normalized", "A_matrix_normalized")

        ex = _get_field(raw, "extra_state", "attrs", "state")
        if isinstance(ex, Mapping):
            view.extra_state = dict(ex)
        cbs = _get_field(raw, "callbacks")
        if isinstance(cbs, Mapping):
            view.callbacks = dict(cbs)
        hist = _get_field(raw, "prm_history", "iteration_history")
        if hist is not None:
            view.prm_history = list(hist)
        rwps = _get_field(raw, "rwp_history")
        if rwps is not None:
            view.rwp_history = [_check_finite(float(x), "rwp_history") for x in rwps]
        try:
            setattr(raw, "_cached_out_view", view)
        except Exception:
            pass
        return view

    def lookup_param(
        self,
        p: ParamDef,
        md_alias_map: dict[int, str] | None = None,
    ) -> _ParamResult | None:
        if p.id in self.params_by_key:
            return self.params_by_key[p.id]
        if not p.is_anonymous and p.name in self.params_by_key:
            return self.params_by_key[p.name]
        if md_alias_map and p.id in md_alias_map:
            alias = md_alias_map[p.id]
            if alias in self.params_by_key:
                return self.params_by_key[alias]
        return None


# ---------------------------------------------------------------------------
# AST Helpers & EvalContext Wrapper
# ---------------------------------------------------------------------------


def _phase_nodes(doc: InpDocument) -> list[AstNode]:
    return [
        n
        for n in doc.root.iter_subtree()
        if isinstance(n, (StrNode, HklIsNode, DIsNode, XoIsNode))
    ]


def _enclosing_phase_and_index(
    node: AstNode | None,
    phases: list[AstNode],
) -> tuple[AstNode | None, int | None]:
    cur = node
    while cur is not None:
        if isinstance(cur, (StrNode, HklIsNode, DIsNode, XoIsNode)):
            for idx, ph in enumerate(phases):
                if ph is cur:
                    return cur, idx
            return cur, None
        cur = cur.parent
    return None, None


def _enclosing_xdd_and_index(
    node: AstNode | None,
    xdds: list[XddNode | XddScrNode],
) -> tuple[XddNode | XddScrNode | None, int | None]:
    cur = node
    while cur is not None:
        if isinstance(cur, (XddNode, XddScrNode)):
            for idx, xn in enumerate(xdds):
                if xn is cur:
                    return cur, idx
            return cur, None
        cur = cur.parent
    return None, None


def _has_flag(doc: InpDocument, flag: str) -> bool:
    return any(flag in n.attrs for n in doc.root.iter_subtree())


def _effective_iters_nonzero(doc: InpDocument, view: _ResultView) -> bool:
    if view.iters_run is not None:
        try:
            setattr(raw, "_cached_out_view", view)
        except Exception:
            pass
        return view.iters_run > 0
    it_p = doc.root.node_params.get("iters")
    if it_p is not None and not it_p.is_equation and it_p.initial_value == 0.0:
        return False
    return True


def _build_md_alias_map(doc: InpDocument) -> dict[int, str]:
    out: dict[int, str] = {}
    for n in doc.all_nodes("directive"):
        if isinstance(n, DirectiveNode) and n.keyword == "march_dollase" and len(n.args) >= 5:
            md_name = n.args[0]
            pdef = n.args[4]
            if isinstance(md_name, str) and isinstance(pdef, ParamDef):
                out[pdef.id] = md_name
    return out


def _phase_metric_from_results(
    view: _ResultView,
    phase_idx: int | None,
    phase_node: AstNode | None,
    key: str,
) -> tuple[float | None, float | None]:
    if phase_idx is None and phase_node is None:
        return None, None
    p_name = getattr(phase_node, "phase_name", None) if phase_node is not None else None

    if key == "r_bragg" and view.r_bragg_by_phase is not None:
        rb = view.r_bragg_by_phase
        if isinstance(rb, Mapping):
            if phase_idx is not None and phase_idx in rb:
                return _check_finite(float(rb[phase_idx]), "r_bragg"), None
            if p_name and p_name in rb:
                return _check_finite(float(rb[p_name]), "r_bragg"), None
        elif (
            not isinstance(rb, (str, bytes))
            and hasattr(rb, "__len__")
            and hasattr(rb, "__getitem__")
            and phase_idx is not None
            and 0 <= phase_idx < len(rb)
        ):
            return _check_finite(float(rb[phase_idx]), "r_bragg"), None

    if phase_idx is not None and 0 <= phase_idx < len(view.structures):
        st = view.structures[phase_idx]
        val = _get_field(st, key)
        if val is not None:
            esd_v = _get_field(st, f"{key}_esd")
            if esd_v is None:
                esd_map = _get_field(st, "esds")
                if isinstance(esd_map, Mapping) and key in esd_map:
                    esd_v = esd_map[key]
            return (
                _check_finite(float(val), key),
                _check_finite(float(esd_v), f"{key}_esd") if esd_v is not None else None,
            )

    qs = view.quant_summary
    if qs is not None:
        phases_q = _get_field(qs, "phases", "phase_results")
        q_entry = None
        if isinstance(phases_q, Mapping):
            if phase_idx is not None and phase_idx in phases_q:
                q_entry = phases_q[phase_idx]
            elif p_name and p_name in phases_q:
                q_entry = phases_q[p_name]
        elif (
            not isinstance(phases_q, (str, bytes))
            and hasattr(phases_q, "__len__")
            and hasattr(phases_q, "__getitem__")
            and phase_idx is not None
            and 0 <= phase_idx < len(phases_q)
        ):
            q_entry = phases_q[phase_idx]
        if q_entry is not None:
            val = _get_field(q_entry, key)
            if val is not None:
                esd_v = _get_field(q_entry, f"{key}_esd")
                return (
                    _check_finite(float(val), key),
                    _check_finite(float(esd_v), f"{key}_esd") if esd_v is not None else None,
                )
    return None, None


def _top_metric_from_results(view: _ResultView, key: str) -> float | None:
    direct = {
        "r_wp": view.r_wp,
        "r_p": view.r_p,
        "r_exp": view.r_exp,
        "gof": view.gof,
        "r_wp_dash": view.r_wp_dash,
        "r_p_dash": view.r_p_dash,
        "r_exp_dash": view.r_exp_dash,
        "weighted_Durbin_Watson": view.weighted_dw,
    }
    if key in direct and direct[key] is not None:
        return direct[key]
    if view.quant_summary is not None:
        v = _get_field(view.quant_summary, key)
        if v is not None:
            return _check_finite(float(v), key)
    if key in view.extra_state and isinstance(view.extra_state[key], (int, float)):
        return _check_finite(float(view.extra_state[key]), key)
    if view.raw is not None:
        v = _get_field(view.raw, key)
        if v is not None:
            return _check_finite(float(v), key)
    return None


def _top_metric_and_esd_from_results(view: _ResultView, key: str) -> tuple[float | None, float | None]:
    val = _top_metric_from_results(view, key)
    if val is None:
        return None, None
    esd_v: Any = None
    if view.quant_summary is not None:
        esd_v = _get_field(view.quant_summary, f"{key}_esd")
    if esd_v is None and f"{key}_esd" in view.extra_state:
        esd_v = view.extra_state.get(f"{key}_esd")
    if esd_v is None and view.raw is not None:
        esd_v = _get_field(view.raw, f"{key}_esd")
    return val, (_check_finite(float(esd_v), f"{key}_esd") if esd_v is not None else None)


def _build_global_state(
    doc: InpDocument,
    view: _ResultView,
    md_alias_map: dict[int, str],
) -> tuple[dict[str, Any], dict[int, float], dict[int, float]]:
    """Build parameter value state (avoiding colliding local names) plus per-id value/esd maps."""
    state: dict[str, Any] = dict(view.extra_state)
    id_vals: dict[int, float] = {}
    id_esds: dict[int, float] = {}
    name_counts: dict[str, int] = {}

    for p in doc.params.all_params:
        if not p.is_anonymous:
            name_counts[p.name] = name_counts.get(p.name, 0) + 1

    for p in doc.params.all_params:
        pr = view.lookup_param(p, md_alias_map)
        val: float | None = pr.value if pr is not None else None
        esd: float | None = pr.esd if pr is not None else None
        if val is not None:
            id_vals[p.id] = val
            if not p.is_anonymous and name_counts.get(p.name, 0) <= 1:
                state[p.name] = val
        if esd is not None:
            id_esds[p.id] = esd
        elif p.esd is not None:
            id_esds[p.id] = p.esd

    return state, id_vals, id_esds


_DYNAMIC_RESERVED_KEYS: frozenset[str] = frozenset({
    "Val",
    "Change",
    "X",
    "Xi",
    "X1",
    "X2",
    "Yobs",
    "Ycalc",
    "SigmaYobs",
    "H",
    "K",
    "L",
    "M",
    "Mobs",
    "D_spacing",
    "Th",
    "Xo",
    "Lam",
    "Laue_Lam",
    "A01",
    "A11",
    "B01",
    "B11",
    "I_no_scale_pks",
    "I_after_scale_pks",
    "Iobs_no_scale_pks",
    "Iobs_no_scale_pks_err",
    "Fcalc",
    "Fobs",
})


def _make_scoped_eval_context(
    doc: InpDocument,
    scope_node: AstNode | None,
    view: _ResultView,
    state: dict[str, Any],
    id_vals: dict[int, float],
    id_esds: dict[int, float],
    phases: list[AstNode],
    *,
    attr_overrides: dict[str, Any] | None = None,
    reserved: dict[str, float] | None = None,
    callbacks: dict[str, Any] | None = None,
    evaluating_guard: set[int] | None = None,
    eval_cache: dict[int, float] | None = None,
) -> EvalContext:
    guard = evaluating_guard if evaluating_guard is not None else set()
    cache = eval_cache if eval_cache is not None else {}
    ctx = doc.make_eval_context(scope_node=scope_node, state=state, evaluating_guard=guard)
    if reserved:
        ctx.reserved.update(reserved)
    if callbacks:
        ctx.callbacks.update(callbacks)
    if view.callbacks:
        ctx.callbacks.update(view.callbacks)

    orig_resolve_param = ctx.resolve_param
    orig_resolve_error = ctx.resolve_error
    orig_get_attr = ctx.get_attr

    phase_node, phase_idx = _enclosing_phase_and_index(scope_node, phases)

    def _can_use_cache(cur_ctx: EvalContext) -> bool:
        has_ext_callbacks = bool(callbacks and any(k != "__get_element_weight_ctx__" for k in callbacks))
        return (not attr_overrides) and (not has_ext_callbacks) and not (cur_ctx.reserved.keys() & _DYNAMIC_RESERVED_KEYS)

    _sc_p_cache: dict[str, Any] = {}

    def _resolve_param(name: str) -> float:
        pdef = _sc_p_cache.get(name)
        if pdef is None and name not in _sc_p_cache:
            pdef = doc._lookup_param_in_scope(name, scope_node)
            _sc_p_cache[name] = pdef
        if pdef is not None:
            if pdef.id in id_vals:
                return id_vals[pdef.id]
            if pdef.expr is not None:
                use_c = _can_use_cache(ctx)
                if use_c and pdef.id in cache:
                    return cache[pdef.id]
                if pdef.id in guard:
                    raise ExprEvalError(
                        f"Cyclic reference for parameter '{pdef.name}'",
                        pdef.source_file,
                        pdef.source_line,
                    )
                guard.add(pdef.id)
                try:
                    sub_ctx = _make_scoped_eval_context(
                        doc,
                        pdef.owner_node or pdef.scope_node or scope_node,
                        view,
                        state,
                        id_vals,
                        id_esds,
                        phases,
                        attr_overrides=attr_overrides,
                        reserved=dict(ctx.reserved) if ctx.reserved else reserved,
                        callbacks=dict(ctx.callbacks) if ctx.callbacks else callbacks,
                        evaluating_guard=guard,
                        eval_cache=cache if use_c else None,
                    )
                    sub_ctx.functions = dict(ctx.functions)
                    sub_ctx.locals_stack = ctx.locals_stack
                    sub_ctx.constants_cache = ctx.constants_cache
                    sub_ctx.share_rng_from(ctx)
                    val = pdef.expr.eval_float(sub_ctx)
                    if use_c:
                        cache[pdef.id] = val
                    return val
                finally:
                    guard.discard(pdef.id)
            return pdef.initial_value
        if attr_overrides and name in attr_overrides and isinstance(attr_overrides[name], (int, float)):
            return float(attr_overrides[name])
        assert orig_resolve_param is not None
        return orig_resolve_param(name)

    def _resolve_error(name: str) -> float:
        pdef = _sc_p_cache.get(name)
        if pdef is None and name not in _sc_p_cache:
            pdef = doc._lookup_param_in_scope(name, scope_node)
            _sc_p_cache[name] = pdef
        if pdef is not None and pdef.id in id_esds:
            return id_esds[pdef.id]
        if attr_overrides and f"{name}_esd" in attr_overrides and attr_overrides[f"{name}_esd"] is not None:
            return float(attr_overrides[f"{name}_esd"])
        assert orig_resolve_error is not None
        return orig_resolve_error(name)

    def _get_attr(*args: Any) -> Any:
        if len(args) == 2 and str(args[0]) == "hkl_I_d2Th_dL" and str(args[1]) == "offset":
            if attr_overrides and "__hkl_I_d2Th_dL_offset__" in attr_overrides:
                return float(attr_overrides["__hkl_I_d2Th_dL_offset__"])
            if "__hkl_I_d2Th_dL_offset__" in view.extra_state:
                return float(view.extra_state["__hkl_I_d2Th_dL_offset__"])
            return 0.0
        if len(args) == 1 and isinstance(args[0], str):
            key = args[0]
            if attr_overrides and key in attr_overrides:
                return attr_overrides[key]
            if key == "generated_c" and phase_node is not None:
                gen_map = view.extra_state.get("generated_c_by_phase")
                if isinstance(gen_map, Mapping) and phase_idx in gen_map:
                    return float(gen_map[phase_idx])
            # Check phase/top computed result overrides before stale root.attrs literals
            if key in _R_FACTOR_ATTR_KEYS or key in (
                "weight_percent_amorphous",
                "mixture_density_g_on_cm3",
                "mixture_MAC",
                "Mixture_LAC_1_on_cm",
                "degree_of_crystallinity",
                "crystalline_area",
                "amorphous_area",
            ):
                tv = _top_metric_from_results(view, key)
                if tv is not None:
                    return tv
            if phase_node is not None and key in (
                "r_bragg",
                "cell_volume",
                "volume",
                "cell_mass",
                "weight_percent",
                "corrected_weight_percent",
                "phase_MAC",
                "Phase_Density_g_on_cm3",
                "Phase_LAC_1_on_cm",
                "smv",
            ):
                pv, _ = _phase_metric_from_results(view, phase_idx, phase_node, key)
                if pv is not None:
                    return pv
            if key in ("sum_smvs", "sum_smvs_minus_this") and view.quant_summary is not None:
                xdd_res_map = _get_field(view.quant_summary, "xdd_results")
                if isinstance(xdd_res_map, Mapping):
                    _, x_idx = _enclosing_xdd_and_index(scope_node, doc.xdds)
                    xd = xdd_res_map.get(x_idx if x_idx is not None else 0)
                    if isinstance(xd, Mapping) and xd.get("sum_smvs") is not None:
                        s_tot = float(xd["sum_smvs"])
                        if key == "sum_smvs":
                            return s_tot
                        pv_smv, _ = _phase_metric_from_results(view, phase_idx, phase_node, "smv")
                        return max(0.0, s_tot - (pv_smv or 0.0))
            if key in view.extra_state:
                return view.extra_state[key]
            # If key is a ParamDef in current scope with an id_vals update
            pdef = doc._find_attr_on_scope(key, scope_node)
            if isinstance(pdef, ParamDef):
                if pdef.id in id_vals:
                    return id_vals[pdef.id]
                if pdef.expr is not None:
                    use_c = _can_use_cache(ctx)
                    if use_c and pdef.id in cache:
                        return cache[pdef.id]
                    if pdef.id in guard:
                        raise ExprEvalError(
                            f"Cyclic reference for parameter '{pdef.name}'",
                            pdef.source_file,
                            pdef.source_line,
                        )
                    guard.add(pdef.id)
                    try:
                        sub_ctx = _make_scoped_eval_context(
                            doc,
                            pdef.owner_node or pdef.scope_node or scope_node,
                            view,
                            state,
                            id_vals,
                            id_esds,
                            phases,
                            attr_overrides=attr_overrides,
                            reserved=dict(ctx.reserved) if ctx.reserved else reserved,
                            callbacks=dict(ctx.callbacks) if ctx.callbacks else callbacks,
                            evaluating_guard=guard,
                            eval_cache=cache if use_c else None,
                        )
                        sub_ctx.functions = dict(ctx.functions)
                        sub_ctx.locals_stack = ctx.locals_stack
                        sub_ctx.constants_cache = ctx.constants_cache
                        sub_ctx.share_rng_from(ctx)
                        val = pdef.expr.eval(sub_ctx)
                        if use_c and isinstance(val, (int, float)) and not isinstance(val, bool):
                            cache[pdef.id] = float(val)
                        return val
                    finally:
                        guard.discard(pdef.id)
                return pdef.initial_value
            if pdef is not None:
                return pdef
            if key in ("a", "b", "c", "al", "be", "ga"):
                if ctx.reserved and key in ctx.reserved:
                    return float(ctx.reserved[key])
                if phase_node is not None:
                    from crystra.solver.problem import resolve_phase_lattice_default

                    def _eval_pdef_out(p: ParamDef) -> float:
                        if p.id in id_vals:
                            return float(id_vals[p.id])
                        if p.expr is not None:
                            if p.id in guard:
                                return float(p.initial_value)
                            guard.add(p.id)
                            try:
                                sub_ctx_p = _make_scoped_eval_context(
                                    doc,
                                    p.owner_node or p.scope_node or phase_node,
                                    view,
                                    state,
                                    id_vals,
                                    id_esds,
                                    phases,
                                    attr_overrides=attr_overrides,
                                    reserved=dict(ctx.reserved) if ctx.reserved else reserved,
                                    callbacks=dict(ctx.callbacks) if ctx.callbacks else callbacks,
                                    evaluating_guard=guard,
                                    eval_cache=cache if _can_use_cache(ctx) else None,
                                )
                                sub_ctx_p.functions = dict(ctx.functions)
                                sub_ctx_p.locals_stack = ctx.locals_stack
                                sub_ctx_p.constants_cache = ctx.constants_cache
                                sub_ctx_p.share_rng_from(ctx)
                                return float(p.expr.eval_float(sub_ctx_p))
                            finally:
                                guard.discard(p.id)
                        return float(p.initial_value)

                    val_def = resolve_phase_lattice_default(
                        doc,
                        phase_node,
                        key,
                        eval_param_fn=_eval_pdef_out,
                    )
                    if val_def is not None:
                        return val_def
        assert orig_get_attr is not None
        return orig_get_attr(*args)

    def _eval_in_scope(expr: ExprNode, target_scope: Any, caller_ctx: EvalContext) -> Any:
        sub_ctx = _make_scoped_eval_context(
            doc,
            target_scope,
            view,
            state,
            id_vals,
            id_esds,
            phases,
            attr_overrides=attr_overrides,
            reserved=dict(caller_ctx.reserved),
            callbacks=dict(caller_ctx.callbacks),
            evaluating_guard=guard,
            eval_cache=cache if _can_use_cache(caller_ctx) else None,
        )
        sub_ctx.functions = dict(caller_ctx.functions)
        sub_ctx.locals_stack = caller_ctx.locals_stack
        sub_ctx.constants_cache = caller_ctx.constants_cache
        sub_ctx.share_rng_from(caller_ctx)
        return expr.eval(sub_ctx)

    def _get_element_weight_ctx(sym: str, eval_ctx: Any = None) -> float:
        from crystra.modules.quant import atomic_weight_for_species, compute_phase_chemistry, strip_element_symbol

        sc = getattr(eval_ctx, "_solver_scope_node", None) or getattr(eval_ctx, "_scope_node", None) or scope_node
        pn_cur, pi_cur = _enclosing_phase_and_index(sc, phases)
        elem_key = strip_element_symbol(str(sym))
        if pi_cur is not None and 0 <= pi_cur < len(view.structures):
            st_obj = view.structures[pi_cur]
            atoms = _get_field(st_obj, "atoms", "sites")
            if isinstance(atoms, Sequence) and atoms:
                _, _, _, _, elem_masses = compute_phase_chemistry(atoms, 0.0, 1.540596)
                return float(elem_masses.get(elem_key, 0.0))
        if isinstance(pn_cur, StrNode):
            sg_sym = str(getattr(pn_cur, "space_group", None) or pn_cur.attrs.get("space_group") or "").strip()
            sg_obj = None
            if sg_sym:
                try:
                    from crystra.crystal.symmetry import SpaceGroup

                    sg_obj = SpaceGroup.from_symbol(sg_sym)
                except Exception:
                    sg_obj = None
            atoms_ast: list[dict[str, Any]] = []
            for ch in pn_cur.children:
                if isinstance(ch, SiteNode):
                    mult = 1
                    if sg_obj is not None:
                        try:
                            from crystra.crystal.wyckoff import constrain_site

                            xv = float(ch.node_params["x"].initial_value) if "x" in ch.node_params else 0.0
                            yv = float(ch.node_params["y"].initial_value) if "y" in ch.node_params else 0.0
                            zv = float(ch.node_params["z"].initial_value) if "z" in ch.node_params else 0.0
                            mult = int(constrain_site(sg_obj, (xv, yv, zv)).multiplicity)
                        except Exception:
                            mult = 1
                    elif "num_posns" in ch.node_params:
                        mult = int(round(float(ch.node_params["num_posns"].initial_value)))
                    for sp_n, occ_p in ch.occupancies:
                        ov = float(id_vals.get(occ_p.id, occ_p.initial_value))
                        atoms_ast.append({"atom": sp_n, "occ": ov, "num_posns": mult})
            if atoms_ast:
                _, _, _, _, elem_masses = compute_phase_chemistry(atoms_ast, 0.0, 1.540596)
                return float(elem_masses.get(elem_key, 0.0))
        return float(atomic_weight_for_species(str(sym)))

    ctx.callbacks.setdefault("__get_element_weight_ctx__", _get_element_weight_ctx)
    setattr(ctx, "_solver_scope_node", scope_node)

    ctx.resolve_param = _resolve_param
    ctx.resolve_error = _resolve_error
    ctx.get_attr = _get_attr
    ctx.eval_in_scope = _eval_in_scope
    return ctx


# ---------------------------------------------------------------------------
# Structure-Preserving `.out` Rendering
# ---------------------------------------------------------------------------


def _eval_expr_sensitivities(
    doc: InpDocument,
    expr: ExprNode,
    ctx: EvalContext,
    scope_node: AstNode | None,
    id_esds: dict[int, float],
    visiting_ids: frozenset[int],
    esd_map: dict[tuple[int | None, str], float],
    sens_cache: dict[int, dict[tuple[int | None, str], float] | None],
) -> dict[tuple[int | None, str], float] | None:
    try:
        refs = expr.referenced_params(ctx.functions)
    except Exception:
        return None
    sens: dict[tuple[int | None, str], float] = {}
    for pname in refs:
        pdef = doc._lookup_param_in_scope(pname, scope_node)
        if pdef is None:
            found_attr = doc._find_attr_on_scope(pname, scope_node)
            if isinstance(found_attr, ParamDef):
                pdef = found_attr

        sig: float | None = None
        if pdef is not None:
            if pdef.id in id_esds:
                sig = id_esds[pdef.id]
            elif pdef.esd is not None:
                sig = pdef.esd
        if sig is None:
            ctx_sig = ctx.get_esd(pname)
            if ctx_sig != 0.0:
                sig = ctx_sig

        if sig is not None and sig != 0.0:
            try:
                deriv_expr = expr.diff(pname, ctx.functions)
                if ctx.eval_in_scope is not None and scope_node is not None:
                    deriv = float(ctx.eval_in_scope(deriv_expr, scope_node, ctx))
                else:
                    deriv = deriv_expr.eval_float(ctx)
            except Exception:
                return None
            key = (pdef.id if pdef is not None else None, pname)
            esd_map[key] = sig
            sens[key] = sens.get(key, 0.0) + deriv
        elif pdef is not None and pdef.expr is not None and pdef.id not in visiting_ids:
            if pdef.id in sens_cache:
                sub_sens = sens_cache[pdef.id]
            else:
                sub_scope = pdef.owner_node or pdef.scope_node or scope_node
                sub_sens = _eval_expr_sensitivities(
                    doc,
                    pdef.expr,
                    ctx,
                    sub_scope,
                    id_esds,
                    visiting_ids | {pdef.id},
                    esd_map,
                    sens_cache,
                )
                sens_cache[pdef.id] = sub_sens
            if sub_sens is None:
                return None
            if sub_sens:
                try:
                    deriv_expr = expr.diff(pname, ctx.functions)
                    if ctx.eval_in_scope is not None and scope_node is not None:
                        deriv = float(ctx.eval_in_scope(deriv_expr, scope_node, ctx))
                    else:
                        deriv = deriv_expr.eval_float(ctx)
                except Exception:
                    return None
                for k, sd in sub_sens.items():
                    sens[k] = sens.get(k, 0.0) + deriv * sd
    return sens


def _eval_readback_esd(
    doc: InpDocument,
    expr: ExprNode,
    ctx: EvalContext,
    scope_node: AstNode | None,
    id_esds: dict[int, float],
    *,
    sens_cache: dict[int, dict[tuple[int | None, str], float] | None] | None = None,
    esd_map: dict[tuple[int | None, str], float] | None = None,
) -> float | None:
    emap = esd_map if esd_map is not None else {}
    scache = sens_cache if sens_cache is not None else {}
    sens = _eval_expr_sensitivities(
        doc,
        expr,
        ctx,
        scope_node,
        id_esds,
        frozenset(),
        emap,
        scache,
    )
    if not sens or not emap:
        return None
    var_sq = 0.0
    any_esd = False
    for k, deriv in sens.items():
        sig = emap.get(k, 0.0)
        if sig != 0.0:
            any_esd = True
            var_sq += (deriv * sig) ** 2
    if not any_esd:
        return None
    return math.sqrt(var_sq)


def _format_param_token(
    val: float,
    keyword: str,
    owner_node: AstNode | None,
    *,
    refined: bool,
    esd: float | None,
    limit_tag: str | None,
    no_limit_warnings: bool,
) -> str:
    base = _format_keyword_number(val, keyword, owner_node)
    out = base + ("`" if refined else "")
    if esd is not None:
        esd_str = _format_keyword_number(esd, keyword, owner_node)
        out += f"_{esd_str}"
    if limit_tag and not no_limit_warnings:
        out += limit_tag
    return out


def _find_line_comment_start(line: str, init_block_depth: int = 0) -> int | None:
    """Return index of trailing `'` line comment outside `"..."` and `/* ... */`."""
    in_str = False
    block_depth = init_block_depth
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if block_depth > 0:
            if line[i : i + 2] == "/*":
                block_depth += 1
                i += 2
                continue
            if line[i : i + 2] == "*/":
                block_depth -= 1
                i += 2
                continue
            i += 1
            continue
        if in_str:
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if line[i : i + 2] == "/*":
            block_depth = 1
            i += 2
            continue
        if ch == "'":
            return i
        i += 1
    return None


def _compute_block_depths(lines: list[str]) -> list[tuple[int, int]]:
    """Compute `(depth_before, depth_after)` of `/* ... */` comments for each source line."""
    depths: list[tuple[int, int]] = []
    depth = 0
    for line in lines:
        d_before = depth
        in_str = False
        in_line_cmt = False
        i = 0
        n = len(line)
        while i < n:
            if in_line_cmt:
                break
            if depth > 0:
                if line[i : i + 2] == "/*":
                    depth += 1
                    i += 2
                    continue
                if line[i : i + 2] == "*/":
                    depth -= 1
                    i += 2
                    continue
                i += 1
                continue
            ch = line[i]
            if in_str:
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                i += 1
                continue
            if line[i : i + 2] == "/*":
                depth = 1
                i += 2
                continue
            if ch == "'":
                in_line_cmt = True
                break
            i += 1
        depths.append((d_before, depth))
    return depths


def _disk_matches_doc(cand_norm: str, doc: InpDocument) -> bool:
    """Verify disk text from `doc.source_name` aligns with `doc.source_text` (not stale from `text_override`)."""
    cand_lines = cand_norm.split("\n")
    stripped_cand = strip_comments(cand_norm).split("\n")
    doc_lines = doc.source_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    max_sl = max(
        (lm.source_line for lm in doc.line_map if lm.source_file == doc.source_name),
        default=0,
    )
    if max_sl > len(cand_lines):
        return False

    extra_defs = set(doc.preprocessor_defines) - {"STANDARD_MACROS"}
    pre_prm_names = set(doc.preprocessor_prms)
    local_macros = set(re.findall(r"\bmacro\s+(?:&\s+)?([A-Za-z_]\w*)", cand_norm))
    sub_names = extra_defs | pre_prm_names | local_macros

    limit = min(len(doc_lines), len(doc.line_map))
    for idx in range(limit):
        lm = doc.line_map[idx]
        if lm.source_file != doc.source_name or lm.macro_trace:
            continue
        o_idx = lm.source_line - 1
        if not (0 <= o_idx < len(stripped_cand)):
            return False
        d_s = doc_lines[idx].strip()
        c_s = stripped_cand[o_idx].strip()
        if d_s and not c_s:
            return False
        if d_s and c_s and " ".join(d_s.split()) != " ".join(c_s.split()):
            orig_o = cand_lines[o_idx]
            c_idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", c_s))
            d_idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", d_s))
            has_sub = (
                "#" in orig_o
                or "Constant(" in orig_o
                or "(" in c_s
                or bool(c_idents & sub_names)
            )
            if not has_sub and (
                c_idents == d_idents
                or (
                    len(c_s.split()) >= 2
                    and c_s.split()[0] == d_s.split()[0]
                    and c_s.split()[0] in ("prm", "local", "xdd", "site", "str", "out", "out_file", "phase_name", "space_group")
                )
            ):
                return False
    return True


def _ends_cleanly_for_comment(line: str) -> bool:
    """Return True if `line` ends outside string literals and `/* ... */` block comments."""
    in_str = False
    block_depth = 0
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if block_depth > 0:
            if line[i : i + 2] == "/*":
                block_depth += 1
                i += 2
                continue
            if line[i : i + 2] == "*/":
                block_depth -= 1
                i += 2
                continue
            i += 1
            continue
        if in_str:
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if line[i : i + 2] == "/*":
            block_depth = 1
            i += 2
            continue
        if ch == "'":
            return True
        i += 1
    return (not in_str) and (block_depth == 0)


def _restore_comments(
    text: str,
    doc: InpDocument,
    original_text: str | None,
) -> str:
    if not doc.line_map:
        return text

    orig_raw: str | None = original_text
    if orig_raw is None and doc.source_name and doc.source_name != "<inline>":
        src_p = Path(doc.source_name)
        if src_p.is_file():
            try:
                cand_raw = decode_inp_bytes(src_p.read_bytes())
                cand_norm = cand_raw.replace("\r\n", "\n").replace("\r", "\n")
                if _disk_matches_doc(cand_norm, doc):
                    orig_raw = cand_norm
            except OSError:
                orig_raw = None
    if orig_raw is None:
        return text

    norm_orig = orig_raw.replace("\r\n", "\n").replace("\r", "\n")
    orig_lines = norm_orig.split("\n")
    stripped_orig_lines = strip_comments(norm_orig).split("\n")
    orig_depths = _compute_block_depths(orig_lines)

    edited_lines = text.split("\n")
    limit = min(len(edited_lines), len(doc.line_map))

    # Map original 0-based line indices to edited line indices (both unexpanded and macro-expanded)
    orig_to_edited: dict[int, int] = {}
    orig_to_all_edited: dict[int, list[int]] = {}
    for idx in range(limit):
        lm = doc.line_map[idx]
        if lm.source_file == doc.source_name:
            o_idx = lm.source_line - 1
            if 0 <= o_idx < len(orig_lines):
                orig_to_all_edited.setdefault(o_idx, []).append(idx)
                if not lm.macro_trace and o_idx not in orig_to_edited:
                    orig_to_edited[o_idx] = idx

    # Pre-approve pure-comment multiline /* ... */ spans so /* and */ are always balanced
    approved_block_lines: set[int] = set()
    o_i = 0
    while o_i < len(orig_lines):
        d_before, d_after = orig_depths[o_i]
        if d_before == 0 and d_after > 0:
            j = o_i + 1
            while j < len(orig_lines) and orig_depths[j][1] > 0:
                j += 1
            if j < len(orig_lines):
                all_pure = all(
                    k in orig_to_edited
                    and edited_lines[orig_to_edited[k]].strip() == ""
                    and stripped_orig_lines[k].strip() == ""
                    and not orig_lines[k].lstrip().startswith("#")
                    for k in range(o_i, j + 1)
                )
                if all_pure:
                    approved_block_lines.update(range(o_i, j + 1))
                o_i = j + 1
                continue
        o_i += 1

    for idx in range(limit):
        lm = doc.line_map[idx]
        if lm.source_file != doc.source_name or lm.macro_trace:
            continue
        o_idx = lm.source_line - 1
        if not (0 <= o_idx < len(orig_lines)):
            continue
        orig_line = orig_lines[o_idx]
        stripped_line = stripped_orig_lines[o_idx]
        d_before, d_after = orig_depths[o_idx]
        cur_line = edited_lines[idx]

        if (
            cur_line.strip() == ""
            and stripped_line.strip() == ""
            and orig_line.strip() != ""
            and not orig_line.lstrip().startswith("#")
        ):
            if (d_before == 0 and d_after == 0) or (o_idx in approved_block_lines):
                edited_lines[idx] = orig_line
            continue

        cmt_idx = _find_line_comment_start(orig_line, init_block_depth=d_before)
        if cmt_idx is not None and _find_line_comment_start(cur_line) is None:
            # Only attach here if this source line did not expand into additional macro lines
            all_idxs = orig_to_all_edited.get(o_idx, ())
            if len(all_idxs) <= 1 and cur_line.strip() != "":
                trimmed = cur_line.rstrip()
                pad = max(1, cmt_idx - len(trimmed))
                edited_lines[idx] = trimmed + (" " * pad) + orig_line[cmt_idx:]

    # Restore trailing `' ...` comments on macro-invocation lines (and mixed line+macro lines)
    for o_idx, idxs in orig_to_all_edited.items():
        if not any(doc.line_map[i].macro_trace for i in idxs):
            continue
        orig_line = orig_lines[o_idx]
        d_before, _ = orig_depths[o_idx]
        cmt_idx = _find_line_comment_start(orig_line, init_block_depth=d_before)
        if cmt_idx is None:
            continue
        non_empty = [i for i in idxs if edited_lines[i].strip() != ""]
        if not non_empty:
            continue
        target_idx = non_empty[-1]
        cur_line = edited_lines[target_idx]
        if _find_line_comment_start(cur_line) is None and _ends_cleanly_for_comment(cur_line):
            trimmed = cur_line.rstrip()
            pad = max(1, cmt_idx - len(trimmed))
            edited_lines[target_idx] = trimmed + (" " * pad) + orig_line[cmt_idx:]

    return "\n".join(edited_lines)


def _format_matrix_block(
    keyword: str,
    matrix: Any,
    labels: list[str],
    *,
    normalized: bool,
) -> str:
    import numpy as np

    rows = list(matrix)
    n = len(rows)
    if n == 0:
        return f"{keyword}\n{{\n}}"
    for i, r in enumerate(rows):
        if len(r) != n:
            raise OutWriteError(f"{keyword} must be square (row {i} has length {len(r)}, expected {n})")
    arr = np.asarray(rows, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        bad_r, bad_c = np.argwhere(~np.isfinite(arr))[0]
        _check_finite(float(arr[bad_r, bad_c]), f"{keyword}[{int(bad_r)},{int(bad_c)}]")

    use_labels = list(labels[:n])
    while len(use_labels) < n:
        use_labels.append(f"p{len(use_labels) + 1}")

    lines: list[str] = [keyword, "{"]
    if normalized:
        header = " " * 26 + "".join(f"{j:4d}" for j in range(1, n + 1))
        lines.append(header)
        diag = np.diag(arr)
        max_diag = float(np.max(np.abs(diag)))
        pos_d = diag > 0.0
        pair_pos = pos_d[:, None] & pos_d[None, :]
        denom = np.sqrt(np.where(pair_pos, diag[:, None] * diag[None, :], 1.0))
        if max_diag <= 1.5:
            pct = np.where(pair_pos, 100.0 * arr / denom, 100.0 * arr)
        else:
            pct = np.where(pair_pos, 100.0 * arr / denom, arr)
        ivals = np.where(pct != 0.0, np.copysign(np.floor(np.abs(pct) + 0.5), pct), 0.0).astype(np.int64)
        _fmt4_lut = {v: f"{v:4d}" for v in range(-100, 101)}
        _fmt4_get = _fmt4_lut.get
        for i in range(n):
            row_vals = ivals[i].tolist()
            lines.append(
                f"{use_labels[i]:<21s} {i + 1:3d}:"
                + "".join(_fmt4_get(v) or f"{v:4d}" for v in row_vals)
            )
    else:
        header = " " * 26 + "".join(f"{j:15d}" for j in range(1, n + 1))
        lines.append(header)
        for i in range(n):
            lines.append(f"{use_labels[i]:<21s} {i + 1:3d}:" + "".join(f" {float(v):14.6e}" for v in arr[i]))

    lines.append("}")
    return "\n".join(lines)


def _default_corr_labels(doc: InpDocument, n: int) -> list[str]:
    refined = [p for p in doc.params.refined_params() if not p.is_anonymous]
    labels: list[str] = []
    for p in refined:
        if p.is_local:
            labels.append(f"{p.name}_{p.id}")
        elif p.is_auto:
            labels.append(f"{p.keyword}{p.id}_")
        else:
            labels.append(p.name)
    if len(labels) >= n:
        return labels[:n]
    while len(labels) < n:
        labels.append(f"p{len(labels) + 1}")
    return labels


def _format_elemental_comp_block(data: Any) -> str:
    if isinstance(data, Mapping):
        items = list(data.items())
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        items = list(data)
    else:
        return ""

    def _fmt_cell(val: float, esd: float | None) -> str:
        s = f"{_check_finite(float(val), 'elemental_composition'):.3f}"
        if esd is not None:
            s += f"`_{_check_finite(float(esd), 'elemental_composition esd'):.3f}"
        return s

    # Detect multi-column ElementalCompEntry / rich mapping rows
    has_corr = any(
        (_get_field(it, "corrected_wt") is not None)
        for it in items
        if not isinstance(it, (tuple, list))
    )
    has_orig = any(
        (_get_field(it, "original_wt") is not None)
        for it in items
        if not isinstance(it, (tuple, list))
    )
    has_other = any(
        (_get_field(it, "other_wt") is not None)
        for it in items
        if not isinstance(it, (tuple, list))
    )

    if has_corr or has_orig or has_other:
        cols: list[tuple[str, str, str]] = [("Rietveld", "rietveld_wt", "rietveld_esd")]
        if has_corr:
            cols.append(("Corrected", "corrected_wt", "corrected_esd"))
        if has_orig:
            cols.append(("Original", "original_wt", "original_esd"))
        if has_other:
            cols.append(("Other", "other_wt", "other_esd"))
        hdr = "     " + f"{'':<14s}" + "".join(f"{cname:>18s}" for cname, _, _ in cols)
        lines = ["elemental_composition", "\t{", hdr]
        for item in items:
            elem = str(_get_field(item, "element", "symbol", "atom") or "")
            cells: list[str] = []
            for _, vk, ek in cols:
                v_raw = _get_field(item, vk)
                e_raw = _get_field(item, ek)
                v_f = float(v_raw) if v_raw is not None else 0.0
                e_f = float(e_raw) if e_raw is not None else None
                cells.append(f"{_fmt_cell(v_f, e_f):>18s}")
            lines.append(f"     {elem:<14s}" + "".join(cells))
        lines.append("\t}")
        return "\n".join(lines)

    lines = ["elemental_composition", "\t{", "                       Rietveld"]
    for item in items:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            elem = str(item[0])
            pct = _check_finite(float(item[1]), "elemental_composition")
            esd = _check_finite(float(item[2]), "elemental_composition esd") if len(item) >= 3 and item[2] is not None else None
        elif isinstance(item, Mapping):
            elem = str(item.get("element") or item.get("symbol") or item.get("atom") or "")
            pct = _check_finite(float(item.get("weight_percent") or item.get("value") or 0.0), "elemental_composition")
            esd_raw = item.get("esd")
            esd = _check_finite(float(esd_raw), "elemental_composition esd") if esd_raw is not None else None
        elif _get_field(item, "element") is not None:
            elem = str(_get_field(item, "element"))
            pct = _check_finite(float(_get_field(item, "rietveld_wt", "weight_percent", default=0.0)), "elemental_composition")
            esd_raw = _get_field(item, "rietveld_esd", "esd")
            esd = _check_finite(float(esd_raw), "elemental_composition esd") if esd_raw is not None else None
        else:
            continue
        val_s = _fmt_cell(pct, esd)
        lines.append(f"     {elem:<14s}{val_s}")
    lines.append("\t}")
    return "\n".join(lines)


def _format_structural_block(kw: str, data: Any) -> str:
    if isinstance(data, str):
        body = data.strip("\n")
        return f"{kw}\n{{\n{body}\n}}"
    if isinstance(data, Sequence):
        body = "\n".join(str(line) for line in data)
        return f"{kw}\n{{\n{body}\n}}"
    return f"{kw}\n{{\n{data}\n}}"


_TOKENIZE_OUT_CACHE: OrderedDict[tuple[str, str], tuple[tuple[Any, ...], str]] = OrderedDict()


def _tokenize_inp_cached(text: str, source_name: str | None) -> tuple[tuple[Any, ...], str]:
    key = (text, str(source_name or ""))
    hit = _TOKENIZE_OUT_CACHE.get(key)
    if hit is not None:
        _TOKENIZE_OUT_CACHE.move_to_end(key)
        return hit
    toks, norm_text = tokenize_inp(text, source_name=source_name)
    val = (tuple(toks), norm_text)
    _TOKENIZE_OUT_CACHE[key] = val
    if len(_TOKENIZE_OUT_CACHE) > 256:
        _TOKENIZE_OUT_CACHE.popitem(last=False)
    return val


def _apply_block_replacements(text: str, doc: InpDocument, view: _ResultView) -> str:
    """Replace or append matrix and structural blocks after comment restoration."""
    do_errors = _has_flag(doc, "do_errors")
    has_c_norm = _has_flag(doc, "C_matrix_normalized")
    has_c_mat = _has_flag(doc, "C_matrix")
    has_a_norm = _has_flag(doc, "A_matrix_normalized")
    has_a_mat = _has_flag(doc, "A_matrix")

    phases = _phase_nodes(doc)
    need_struct_blocks = False
    for st in view.structures:
        if any(_get_field(st, k) is not None for k in ("elemental_composition", "bond_lengths", "append_bond_lengths", "cartesian", "append_cartesian", "fractional", "append_fractional")):
            need_struct_blocks = True
            break
    pdf_info_blocks = view.extra_state.get("pdf_info_blocks")
    if not need_struct_blocks:
        if view.quant_summary is not None and _get_field(view.quant_summary, "elemental_composition"):
            need_struct_blocks = True
        elif view.extra_state.get("elemental_composition"):
            need_struct_blocks = True
        elif isinstance(pdf_info_blocks, Mapping) and pdf_info_blocks:
            need_struct_blocks = True

    if need_struct_blocks and not any(
        kw_s in text
        for kw_s in (
            "elemental_composition",
            "append_bond_lengths",
            "append_cartesian",
            "append_fractional",
            "pdf_info",
        )
    ):
        need_struct_blocks = False

    need_matrices = any([
        (has_c_norm or do_errors) and view.corr_matrix is not None,
        has_c_mat and (view.c_matrix is not None or view.corr_matrix is not None),
        has_a_norm and (view.a_matrix_norm is not None or view.a_matrix is not None),
        has_a_mat and view.a_matrix is not None,
    ])

    if not need_matrices and not need_struct_blocks:
        return text

    if not need_struct_blocks and not any(
        kw_m in text for kw_m in ("C_matrix_normalized", "C_matrix", "A_matrix_normalized", "A_matrix")
    ):
        out_text = text.replace("\r\n", "\n").replace("\r", "\n")
        if (do_errors or has_c_norm) and view.corr_matrix is not None:
            n_mat = len(view.corr_matrix)
            labels = view.corr_labels if view.corr_labels is not None else _default_corr_labels(doc, n_mat)
            block = _format_matrix_block("C_matrix_normalized", view.corr_matrix, labels, normalized=True)
            if not out_text.endswith("\n"):
                out_text += "\n"
            out_text = out_text + "\n" + block + "\n"
        return out_text

    if not need_struct_blocks:
        out_text = text.replace("\r\n", "\n").replace("\r", "\n")
        _mat_specs: list[tuple[str, Any, bool]] = []
        if has_c_norm or do_errors:
            if view.corr_matrix is not None:
                _mat_specs.append(("C_matrix_normalized", view.corr_matrix, True))
        if has_a_norm:
            _amat_n = view.a_matrix_norm if view.a_matrix_norm is not None else view.a_matrix
            if _amat_n is not None:
                _mat_specs.append(("A_matrix_normalized", _amat_n, True))
        if has_c_mat:
            _cmat_r = view.c_matrix if view.c_matrix is not None else view.corr_matrix
            if _cmat_r is not None:
                _mat_specs.append(("C_matrix", _cmat_r, False))
        if has_a_mat and view.a_matrix is not None:
            _mat_specs.append(("A_matrix", view.a_matrix, False))
        if not _mat_specs:
            return out_text
        _mat_by_kw = {mkw: (mmat, mnorm) for mkw, mmat, mnorm in _mat_specs}
        _mat_pat = re.compile(r"\b(C_matrix_normalized|A_matrix_normalized|C_matrix|A_matrix)\b")
        _fast_edits: list[tuple[int, int, str]] = []
        _replaced_cn = False
        _n_txt = len(out_text)
        _pos = 0
        while _pos < _n_txt:
            _mm = _mat_pat.search(out_text, _pos)
            if _mm is None:
                break
            _mkw = _mm.group(1)
            _line_s = out_text.rfind("\n", 0, _mm.start()) + 1
            _prefix = out_text[_line_s : _mm.start()]
            if "'" in _prefix:
                _pos = _mm.end()
                continue
            _j = _mm.end()
            while _j < _n_txt and out_text[_j] in " \t\r\n":
                _j += 1
            _e_off = _mm.end()
            if _j < _n_txt and out_text[_j] == "{":
                _depth = 1
                _j += 1
                while _j < _n_txt and _depth > 0:
                    _ch = out_text[_j]
                    if _ch == "'":
                        _nl = out_text.find("\n", _j)
                        _j = _n_txt if _nl < 0 else _nl + 1
                        continue
                    if _ch == "{":
                        _depth += 1
                    elif _ch == "}":
                        _depth -= 1
                        if _depth == 0:
                            _e_off = _j + 1
                            _j += 1
                            break
                    _j += 1
            if _mkw in _mat_by_kw:
                _mmat, _mnorm = _mat_by_kw[_mkw]
                _labels = view.corr_labels if view.corr_labels is not None else _default_corr_labels(doc, len(_mmat))
                _fast_edits.append((_mm.start(), _e_off, _format_matrix_block(_mkw, _mmat, _labels, normalized=_mnorm)))
                if _mkw == "C_matrix_normalized":
                    _replaced_cn = True
            _pos = max(_mm.end(), _j)
        if _fast_edits:
            for _s_off, _e_off, _repl in sorted(_fast_edits, key=lambda x: (x[0], x[1]), reverse=True):
                out_text = out_text[:_s_off] + _repl + out_text[_e_off:]
        if (do_errors or has_c_norm) and view.corr_matrix is not None and not _replaced_cn:
            _n_mat = len(view.corr_matrix)
            _labels = view.corr_labels if view.corr_labels is not None else _default_corr_labels(doc, _n_mat)
            _block = _format_matrix_block("C_matrix_normalized", view.corr_matrix, _labels, normalized=True)
            if out_text and not out_text.endswith("\n"):
                out_text += "\n"
            out_text += _block
        return out_text

    toks, norm_text = _tokenize_inp_cached(text, source_name=doc.source_name)
    edits: list[tuple[int, int, str]] = []
    replaced_c_norm = False
    phase_idx_seen = 0
    xdd_idx_seen = -1

    # Track phase & XDD index in token order
    i = 0
    ntoks = len(toks)
    phase_kws = {"str", "dummy_str", "hkl_Is", "d_Is", "xo_Is"}
    while i < ntoks:
        tk = toks[i]
        if tk.kind != TokenKind.IDENT:
            i += 1
            continue
        kw = tk.lexeme
        if kw in ("xdd", "xdd_scr"):
            xdd_idx_seen += 1
            i += 1
            continue
        if kw in phase_kws:
            phase_idx_seen += 1
            i += 1
            continue

        def _block_span(start_idx: int) -> tuple[int, int, int]:
            s_off = toks[start_idx].start
            e_off = toks[start_idx].end
            j = start_idx + 1
            if j < ntoks and toks[j].kind == TokenKind.LBRACE:
                depth = 1
                j += 1
                while j < ntoks and depth > 0:
                    if toks[j].kind == TokenKind.LBRACE:
                        depth += 1
                    elif toks[j].kind == TokenKind.RBRACE:
                        depth -= 1
                        if depth == 0:
                            e_off = toks[j].end
                            j += 1
                            break
                    j += 1
            return s_off, e_off, j

        if kw == "C_matrix_normalized" and view.corr_matrix is not None:
            s_off, e_off, nxt = _block_span(i)
            n_mat = len(view.corr_matrix)
            labels = view.corr_labels if view.corr_labels is not None else _default_corr_labels(doc, n_mat)
            edits.append((s_off, e_off, _format_matrix_block(kw, view.corr_matrix, labels, normalized=True)))
            replaced_c_norm = True
            i = nxt
            continue

        if kw == "A_matrix_normalized" and (view.a_matrix_norm is not None or view.a_matrix is not None):
            mat = view.a_matrix_norm if view.a_matrix_norm is not None else view.a_matrix
            s_off, e_off, nxt = _block_span(i)
            labels = view.corr_labels if view.corr_labels is not None else _default_corr_labels(doc, len(mat))
            edits.append((s_off, e_off, _format_matrix_block(kw, mat, labels, normalized=True)))
            i = nxt
            continue

        if kw == "C_matrix" and (view.c_matrix is not None or view.corr_matrix is not None):
            mat = view.c_matrix if view.c_matrix is not None else view.corr_matrix
            s_off, e_off, nxt = _block_span(i)
            labels = view.corr_labels if view.corr_labels is not None else _default_corr_labels(doc, len(mat))
            edits.append((s_off, e_off, _format_matrix_block(kw, mat, labels, normalized=False)))
            i = nxt
            continue

        if kw == "A_matrix" and view.a_matrix is not None:
            s_off, e_off, nxt = _block_span(i)
            labels = view.corr_labels if view.corr_labels is not None else _default_corr_labels(doc, len(view.a_matrix))
            edits.append((s_off, e_off, _format_matrix_block(kw, view.a_matrix, labels, normalized=False)))
            i = nxt
            continue

        if kw in ("elemental_composition", "append_bond_lengths", "append_cartesian", "append_fractional"):
            cur_p_idx = phase_idx_seen - 1
            if kw == "elemental_composition":
                edata = None
                if 0 <= cur_p_idx < len(view.structures):
                    edata = _get_field(view.structures[cur_p_idx], "elemental_composition")
                if edata is None and view.quant_summary is not None:
                    cur_x_idx = max(0, xdd_idx_seen)
                    xdd_res_map = _get_field(view.quant_summary, "xdd_results")
                    if isinstance(xdd_res_map, Mapping) and cur_x_idx in xdd_res_map:
                        edata = _get_field(xdd_res_map[cur_x_idx], "elemental_composition")
                    if edata is None:
                        edata = _get_field(view.quant_summary, "elemental_composition")
                if edata is None:
                    edata = view.extra_state.get("elemental_composition")
                if edata is not None:
                    s_off, e_off, nxt = _block_span(i)
                    edits.append((s_off, e_off, _format_elemental_comp_block(edata)))
                    i = nxt
                    continue
            elif 0 <= cur_p_idx < len(view.structures):
                st = view.structures[cur_p_idx]
                short_key = kw.removeprefix("append_")
                sdata = _get_field(st, kw, short_key)
                if sdata is not None:
                    s_off, e_off, nxt = _block_span(i)
                    edits.append((s_off, e_off, _format_structural_block(kw, sdata)))
                    i = nxt
                    continue

        if kw == "pdf_info" and isinstance(pdf_info_blocks, Mapping):
            cur_p_idx = phase_idx_seen - 1
            if cur_p_idx in pdf_info_blocks:
                s_off, e_off, nxt = _block_span(i)
                edits.append((s_off, e_off, str(pdf_info_blocks[cur_p_idx])))
                i = nxt
                continue

        i += 1

    out_text = norm_text
    if edits:
        for s_off, e_off, repl in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
            out_text = out_text[:s_off] + repl + out_text[e_off:]

    if (do_errors or has_c_norm) and view.corr_matrix is not None and not replaced_c_norm:
        n_mat = len(view.corr_matrix)
        labels = view.corr_labels if view.corr_labels is not None else _default_corr_labels(doc, n_mat)
        block = _format_matrix_block("C_matrix_normalized", view.corr_matrix, labels, normalized=True)
        if out_text and not out_text.endswith("\n"):
            out_text += "\n"
        out_text += block

    return out_text


@dataclass(frozen=True)
class _SpanEdit:
    kind: str  # "r_factor", "computed", "param", "readback"
    span: tuple[int, int]
    replacement: str
    keyword: str
    pdef: ParamDef | None = None


def _collect_out_span_edits(
    doc: InpDocument,
    results: Any = None,
) -> tuple[_ResultView, list[_SpanEdit]]:
    """Collect validated, sorted non-overlapping span edits against `doc.source_text`."""
    view = _ResultView.from_raw(results)
    no_limit_warnings = _has_flag(doc, "no_LIMIT_warnings")
    do_errors = _has_flag(doc, "do_errors")
    active_iters = _effective_iters_nonzero(doc, view)
    phases = _phase_nodes(doc)
    md_alias_map = _build_md_alias_map(doc)
    state, id_vals, id_esds = _build_global_state(doc, view, md_alias_map)

    edits: dict[tuple[int, int], _SpanEdit] = {}

    def _add_edit(
        span: tuple[int, int] | None,
        repl: str,
        *,
        kind: str,
        keyword: str,
        pdef: ParamDef | None = None,
    ) -> None:
        if span is None:
            return
        s, e = span
        if s < 0 or e > len(doc.source_text) or s > e:
            raise OutWriteError(f"Invalid source span {span} for text length {len(doc.source_text)}")
        edits[(s, e)] = _SpanEdit(
            kind=kind,
            span=(s, e),
            replacement=repl,
            keyword=keyword,
            pdef=pdef,
        )

    # 1. Top-level R-factor spans (r_wp, r_p, r_exp, gof)
    for kw, span in doc.r_factor_spans.items():
        val = _top_metric_from_results(view, kw)
        if val is not None:
            _add_edit(span, _format_keyword_number(val, kw), kind="r_factor", keyword=kw)

    # 1b. Per-XDD R-factor spans (r_wp, r_p, r_exp, gof inside xdd / xdd_scr blocks)
    for x_idx, xnode in enumerate(doc.xdds):
        x_spans = getattr(xnode, "r_factor_spans", None)
        if not x_spans or x_idx >= len(view.patterns):
            continue
        pat = view.patterns[x_idx]
        for kw, span in x_spans.items():
            raw_val = _get_field(pat, kw)
            if raw_val is not None:
                fval = _check_finite(float(raw_val), f"pattern[{x_idx}].{kw}")
                _add_edit(span, _format_keyword_number(fval, kw), kind="r_factor", keyword=kw)

    # 2. Pre-collect computed node_params slots (phase/top derived scalars)
    computed_param_ids: set[int] = set()
    for pnode_idx, pnode in enumerate(phases):
        for kw in (
            "r_bragg",
            "cell_volume",
            "volume",
            "cell_mass",
            "weight_percent",
            "corrected_weight_percent",
            "phase_MAC",
            "Phase_LAC_1_on_cm",
            "Phase_Density_g_on_cm3",
        ):
            pdef = pnode.node_params.get(kw)
            if pdef is None or (pdef.source_file and pdef.source_file.startswith("inp_text:")):
                continue
            val, esd = _phase_metric_from_results(view, pnode_idx, pnode, kw)
            if val is not None and not pdef.is_equation and pdef.value_span is not None:
                is_r_factor = kw == "r_bragg"
                tok = _format_param_token(
                    val,
                    kw,
                    pdef.owner_node,
                    refined=(not is_r_factor) and (pdef.is_refined or esd is not None),
                    esd=None if is_r_factor else esd,
                    limit_tag=None,
                    no_limit_warnings=no_limit_warnings,
                )
                _add_edit(pdef.value_span, tok, kind="computed", keyword=kw, pdef=pdef)
                for es in pdef.extra_spans:
                    _add_edit(es, tok, kind="computed", keyword=kw, pdef=pdef)
                computed_param_ids.add(pdef.id)

        # num_posns inside SiteNode children if provided in structures[pnode_idx]
        if pnode_idx < len(view.structures):
            st = view.structures[pnode_idx]
            st_sites = _get_field(st, "sites", "atoms")
            if isinstance(st_sites, Sequence):
                site_map: dict[str, Any] = {}
                for item in st_sites:
                    sn = _get_field(item, "site", "site_name", "name")
                    if sn is not None:
                        site_map[str(sn)] = item
                for ch in pnode.children:
                    if isinstance(ch, SiteNode):
                        np_def = ch.node_params.get("num_posns")
                        if np_def is not None and not np_def.is_equation and np_def.value_span is not None:
                            s_info = site_map.get(ch.site_name)
                            np_val = _get_field(s_info, "num_posns")
                            if np_val is not None:
                                _add_edit(
                                    np_def.value_span,
                                    str(int(round(_check_finite(float(np_val), "num_posns")))),
                                    kind="computed",
                                    keyword="num_posns",
                                    pdef=np_def,
                                )
                                computed_param_ids.add(np_def.id)

    for kw in ("r_wp_dash", "r_p_dash", "r_exp_dash", "weighted_Durbin_Watson"):
        for node in doc.root.iter_subtree():
            pdef = node.node_params.get(kw)
            if pdef is not None and not pdef.is_equation and pdef.value_span is not None:
                if pdef.source_file and pdef.source_file.startswith("inp_text:"):
                    continue
                val = _top_metric_from_results(view, kw)
                if val is not None:
                    _add_edit(
                        pdef.value_span,
                        _format_keyword_number(val, kw),
                        kind="computed",
                        keyword=kw,
                        pdef=pdef,
                    )
                    computed_param_ids.add(pdef.id)

    for kw in ("weight_percent_amorphous", "mixture_density_g_on_cm3", "mixture_MAC", "Mixture_LAC_1_on_cm", "degree_of_crystallinity", "crystalline_area", "amorphous_area"):
        for node in doc.root.iter_subtree():
            pdef = node.node_params.get(kw)
            if pdef is not None and not pdef.is_equation and pdef.value_span is not None:
                if pdef.source_file and pdef.source_file.startswith("inp_text:"):
                    continue
                val, esd = _top_metric_and_esd_from_results(view, kw)
                if val is not None:
                    tok = _format_param_token(
                        val,
                        kw,
                        pdef.owner_node,
                        refined=(pdef.is_refined or esd is not None),
                        esd=esd,
                        limit_tag=None,
                        no_limit_warnings=no_limit_warnings,
                    )
                    _add_edit(pdef.value_span, tok, kind="computed", keyword=kw, pdef=pdef)
                    computed_param_ids.add(pdef.id)

    # If doc has inp_text blocks, collect valid numeric/readback spans outside `inp_text name { ... }`
    valid_doc_num_spans: dict[tuple[int, int], float] | None = None
    if doc.inp_texts:
        valid_doc_num_spans = {}
        doc_toks, _ = _tokenize_inp_cached(doc.source_text, source_name=doc.source_name)
        inp_body_ranges: list[tuple[int, int]] = []
        ti = 0
        nt = len(doc_toks)
        while ti < nt:
            tk = doc_toks[ti]
            if tk.kind == TokenKind.IDENT and tk.lexeme == "inp_text" and ti + 2 < nt:
                # inp_text <name> { ... }
                j = ti + 2
                if j < nt and doc_toks[j].kind == TokenKind.LBRACE:
                    b_start = doc_toks[j].start
                    depth = 1
                    j += 1
                    while j < nt and depth > 0:
                        if doc_toks[j].kind == TokenKind.LBRACE:
                            depth += 1
                        elif doc_toks[j].kind == TokenKind.RBRACE:
                            depth -= 1
                            if depth == 0:
                                inp_body_ranges.append((b_start, doc_toks[j].end))
                                break
                        j += 1
                    ti = j + 1
                    continue
            if not any(rs <= tk.start < re_ for rs, re_ in inp_body_ranges):
                if tk.kind == TokenKind.NUM and tk.num_value is not None:
                    valid_doc_num_spans[(tk.start, tk.end)] = tk.num_value
                    if ti > 0 and doc_toks[ti - 1].kind == TokenKind.OP and doc_toks[ti - 1].lexeme in ("+", "-"):
                        sign = -1.0 if doc_toks[ti - 1].lexeme == "-" else 1.0
                        valid_doc_num_spans[(doc_toks[ti - 1].start, tk.end)] = sign * tk.num_value
            ti += 1

    def _is_inp_text_param(p: ParamDef) -> bool:
        if p.source_file and p.source_file.startswith("inp_text:"):
            return True
        if valid_doc_num_spans is not None:
            if p.value_span is not None:
                if p.value_span not in valid_doc_num_spans:
                    return True
                if not p.is_equation and abs(valid_doc_num_spans[p.value_span] - p.initial_value) > 1e-12:
                    return True
            if p.readback_span is not None and p.readback_span not in valid_doc_num_spans:
                return True
        return False

    # 3. All ParamDefs in document
    doc_eval_cache: dict[int, float] = {}
    doc_sens_cache: dict[int, dict[tuple[int | None, str], float] | None] = {}
    doc_esd_map: dict[tuple[int | None, str], float] = {}
    for p in doc.params.all_params:
        if _is_inp_text_param(p):
            continue
        if p.id in computed_param_ids:
            continue

        pr = view.lookup_param(p, md_alias_map)

        # Value span (ONLY when NOT an equation — preserves `existing_prm` initial literal!)
        if not p.is_equation and p.value_span is not None:
            should_update_val = (
                (pr is not None and (pr.value is not None or pr.esd is not None or pr.limit_tag is not None))
                or p.is_refined
            )
            if should_update_val:
                val = pr.value if (pr is not None and pr.value is not None) else p.initial_value
                esd = pr.esd if (pr is not None and pr.esd is not None) else (p.esd if pr is None else None)
                if results is None:
                    lim = None if no_limit_warnings else p.limit_tag
                else:
                    raw_lim = pr.limit_tag if pr is not None else None
                    lim = raw_lim if (raw_lim and active_iters and not no_limit_warnings) else None
                refined_flag = (
                    pr.refined
                    if (pr is not None and pr.refined is not None)
                    else (p.is_refined or p.has_backtick)
                )
                tok = _format_param_token(
                    val,
                    p.keyword,
                    p.owner_node,
                    refined=bool(refined_flag),
                    esd=esd,
                    limit_tag=lim,
                    no_limit_warnings=no_limit_warnings,
                )
                _add_edit(p.value_span, tok, kind="param", keyword=p.keyword, pdef=p)
                for es in p.extra_spans:
                    _add_edit(es, tok, kind="param", keyword=p.keyword, pdef=p)

        # Equation readback span (`: val`)
        if p.readback_span is not None:
            rb_val: float | None = pr.value if (pr is not None and pr.value is not None) else None
            rb_esd: float | None = pr.esd if (pr is not None and pr.esd is not None) else None
            ctx_scope = p.owner_node or p.scope_node
            rb_overrides: dict[str, Any] | None = None
            if p.keyword == "out_eqn":
                ph_node, _ = _enclosing_phase_and_index(ctx_scope, phases)
                if ph_node is not None:
                    rb_overrides = {
                        "phase_name": getattr(ph_node, "phase_name", None) or "",
                        "sp_grp_char": getattr(ph_node, "space_group", None) or "",
                        "sp_xyzs_txt": "",
                        "sp_xyzs_txt_with_id": "",
                        "cif_bonds_angles": "",
                    }
            ctx = _make_scoped_eval_context(
                doc,
                ctx_scope,
                view,
                state,
                id_vals,
                id_esds,
                phases,
                attr_overrides=rb_overrides,
                eval_cache=doc_eval_cache,
            )
            if rb_val is None and p.expr is not None:
                if p.keyword != "out_eqn" and p.id in doc_eval_cache:
                    rb_val = doc_eval_cache[p.id]
                else:
                    try:
                        raw_rb = p.expr.eval(ctx)
                    except ExprEvalError:
                        raw_rb = None
                    if isinstance(raw_rb, str):
                        rb_val = None
                    elif isinstance(raw_rb, (int, float)) and not isinstance(raw_rb, bool):
                        rb_val = float(raw_rb)
                        if p.keyword != "out_eqn":
                            doc_eval_cache[p.id] = rb_val
            if rb_val is not None:
                if rb_esd is None and do_errors and p.expr is not None and p.keyword != "out_eqn":
                    rb_esd = _eval_readback_esd(
                        doc,
                        p.expr,
                        ctx,
                        ctx_scope,
                        id_esds,
                        sens_cache=doc_sens_cache,
                        esd_map=doc_esd_map,
                    )
                if rb_esd is None and results is None:
                    rb_esd = p.esd
                raw_lim = pr.limit_tag if pr is not None else (p.limit_tag if results is None else None)
                lim = raw_lim if (raw_lim and not no_limit_warnings and (results is None or active_iters)) else None
                refined_rb = (
                    pr.refined
                    if (pr is not None and pr.refined is not None)
                    else (True if results is not None else p.has_backtick)
                )
                tok = _format_param_token(
                    rb_val,
                    p.keyword,
                    p.owner_node,
                    refined=bool(refined_rb),
                    esd=rb_esd,
                    limit_tag=lim,
                    no_limit_warnings=no_limit_warnings,
                )
                _add_edit(p.readback_span, tok, kind="readback", keyword=p.keyword, pdef=p)

    # 4. Validate non-overlapping spans
    sorted_items = sorted(edits.items(), key=lambda item: (item[0][0], item[0][1]))
    prev_end = -1
    for (s, e), _ in sorted_items:
        if s < prev_end:
            raise OutWriteError(f"Overlapping edit spans detected near offset {s}..{e}")
        prev_end = e

    return view, [item[1] for item in sorted_items]


def render_out_text(
    doc: InpDocument,
    results: Any = None,
    *,
    original_text: str | None = None,
) -> str:
    """Render `.out` text preserving input structure with updated refined values, ESDs, limits, and readbacks."""
    view, span_edits = _collect_out_span_edits(doc, results)

    chunks_rt: list[str] = []
    pos_rt = 0
    src_rt = doc.source_text
    for se in span_edits:
        s, e = se.span
        chunks_rt.append(src_rt[pos_rt:s])
        chunks_rt.append(se.replacement)
        pos_rt = e
    chunks_rt.append(src_rt[pos_rt:])
    out_text = "".join(chunks_rt)

    # 5. Restore comments safely using 1-to-1 line_map
    out_text = _restore_comments(out_text, doc, original_text)

    # 6. Replace/append matrix and structural blocks
    out_text = _apply_block_replacements(out_text, doc, view)

    # 7. Ensure r_wp is present in .out when a refinement produced pattern statistics without an r_wp keyword in .inp
    if (
        results is not None
        and view.r_wp is not None
        and math.isfinite(float(view.r_wp))
        and view.patterns
        and "r_wp" not in doc.r_factor_spans
        and doc.root.r_wp is None
    ):
        rwp_line = f"r_wp  {_format_keyword_number(float(view.r_wp), 'r_wp')}\n"
        out_text = rwp_line + out_text

    return out_text


_INP_NUM_CORE = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_INP_ESD_PART = r"_(?!LIMIT_)(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_INP_LIMIT_PART = r"_LIMIT_(?:MIN|MAX)_[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_INP_FULL_NUM_PAT = rf"{_INP_NUM_CORE}`?(?:{_INP_ESD_PART})?(?:{_INP_LIMIT_PART})?"
_INP_BASE_NUM_RE = re.compile(rf"^({_INP_NUM_CORE})(?:`?(?:{_INP_ESD_PART})?(?:{_INP_LIMIT_PART})?)?$")
_INP_LINE_TOK_RE = re.compile(
    rf"[A-Za-z_][A-Za-z0-9_$]*|(?<![A-Za-z0-9_$]){_INP_FULL_NUM_PAT}|<=|>=|!=|==|[+\-*/^=<>@!:;,(){{}}\[\]]"
)


def _parse_inp_num_token(tok: str) -> float | None:
    s = tok.strip()
    if not s:
        return None
    # Allow optional space after unary sign (e.g. "- 0.5")
    if len(s) >= 2 and s[0] in "+-" and s[1].isspace():
        s = s[0] + s[1:].lstrip()
    m = _INP_BASE_NUM_RE.match(s)
    if m is None:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _mask_raw_line_keep_len(line: str, init_depth: int) -> str:
    """Replace `' ...`, `/* ... */`, and `"..."` with spaces while preserving character offsets."""
    n = len(line)
    out = list(line)
    i = 0
    depth = init_depth
    while i < n:
        if depth > 0:
            if line[i : i + 2] == "/*":
                out[i] = " "
                out[i + 1] = " "
                depth += 1
                i += 2
            elif line[i : i + 2] == "*/":
                out[i] = " "
                out[i + 1] = " "
                depth -= 1
                i += 2
            else:
                out[i] = " "
                i += 1
            continue
        if line[i : i + 2] == "/*":
            out[i] = " "
            out[i + 1] = " "
            depth += 1
            i += 2
            continue
        if line[i] == "'":
            while i < n:
                out[i] = " "
                i += 1
            break
        if line[i] == '"':
            out[i] = " "
            i += 1
            while i < n:
                ch = line[i]
                out[i] = " "
                i += 1
                if ch == '"':
                    break
            continue
        i += 1
    return "".join(out)


def _mask_strings_keep_len(line: str) -> str:
    """Replace `"..."` string literals with spaces while preserving character offsets."""
    if '"' not in line:
        return line
    n = len(line)
    out = list(line)
    i = 0
    while i < n:
        if line[i] == '"':
            out[i] = " "
            i += 1
            while i < n:
                ch = line[i]
                out[i] = " "
                i += 1
                if ch == '"':
                    break
            continue
        i += 1
    return "".join(out)


_TOK_MASKED_LINE_CACHE: dict[tuple[str, tuple[int, int] | None], list[tuple[str, str, int, int]]] = {}


def _tokenize_inp_masked_line(
    masked: str,
    *,
    target_span: tuple[int, int] | None = None,
) -> list[tuple[str, str, int, int]]:
    _ck = (masked, target_span)
    _hit = _TOK_MASKED_LINE_CACHE.get(_ck)
    if _hit is not None:
        return _hit
    toks: list[tuple[str, str, int, int]] = []
    for m in _INP_LINE_TOK_RE.finditer(masked):
        lex = m.group(0)
        s, e = m.start(), m.end()
        if lex in ("@", "!", ":", "=", ";", ",", "(", ")", "{", "}", "[", "]"):
            kind = "PUNCT"
        elif lex in ("<=", ">=", "!=", "==", "+", "-", "*", "/", "^", "<", ">"):
            kind = "OP"
        elif _INP_BASE_NUM_RE.match(lex):
            kind = "NUM"
        else:
            kind = "IDENT"
        toks.append((kind, lex, s, e))

    if target_span is not None:
        ts, te = target_span
        merged: list[tuple[str, str, int, int]] = []
        i = 0
        while i < len(toks):
            if (
                i + 1 < len(toks)
                and toks[i][0] == "OP"
                and toks[i][1] in ("+", "-")
                and toks[i + 1][0] == "NUM"
                and toks[i][2] == ts
                and toks[i + 1][3] == te
            ):
                merged.append(("NUM", toks[i][1] + toks[i + 1][1], ts, te))
                i += 2
                continue
            merged.append(toks[i])
            i += 1
        toks = merged
    if len(_TOK_MASKED_LINE_CACHE) > 16384:
        _TOK_MASKED_LINE_CACHE.clear()
    _TOK_MASKED_LINE_CACHE[_ck] = toks
    return toks


def _is_main_source_file(source_file: str, doc_source_name: str, all_lm_sources: set[str]) -> bool:
    if source_file == doc_source_name:
        return True
    if doc_source_name and not doc_source_name.startswith("<") and source_file and not source_file.startswith("<"):
        try:
            if os.path.normcase(os.path.abspath(source_file)) == os.path.normcase(os.path.abspath(doc_source_name)):
                return True
        except OSError:
            pass
    if doc_source_name in ("<inline>", "<unknown>", "") and doc_source_name not in all_lm_sources:
        if source_file.endswith("untitled.inp"):
            return True
    return False


def _nums_match_approx(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-7, 1e-6 * abs(b))


def _find_unexpanded_raw_span(
    se: _SpanEdit,
    old_exp_num: float,
    exp_line: str,
    exp_col_s: int,
    exp_col_e: int,
    raw_line: str,
    masked_raw: str,
) -> tuple[int, int] | None:
    masked_exp = _mask_strings_keep_len(exp_line)
    exp_toks = _tokenize_inp_masked_line(masked_exp, target_span=(exp_col_s, exp_col_e))
    raw_toks = _tokenize_inp_masked_line(masked_raw)
    if not exp_toks or not raw_toks:
        return None

    target_idx = -1
    for ti, (_k, _lex, s, e) in enumerate(exp_toks):
        if s == exp_col_s and e == exp_col_e:
            target_idx = ti
            break
    if target_idx < 0:
        return None

    def _verify(rs: int, re_: int) -> tuple[int, int] | None:
        raw_val = _parse_inp_num_token(raw_line[rs:re_])
        if raw_val is not None and _nums_match_approx(raw_val, old_exp_num):
            return (rs, re_)
        return None

    # 1. Exact token-shape alignment
    if len(raw_toks) == len(exp_toks):
        shape_ok = True
        for (ek, el, _, _), (rk, rl, _, _) in zip(exp_toks, raw_toks):
            if ek == "NUM" and rk == "NUM":
                continue
            if ek != rk or el != rl:
                shape_ok = False
                break
        if shape_ok:
            cand = _verify(raw_toks[target_idx][2], raw_toks[target_idx][3])
            if cand is not None:
                return cand

    # 2. SequenceMatcher token alignment
    exp_keys = ["<NUM>" if k == "NUM" else lex for k, lex, _, _ in exp_toks]
    raw_keys = ["<NUM>" if k == "NUM" else lex for k, lex, _, _ in raw_toks]
    sm = difflib.SequenceMatcher(None, exp_keys, raw_keys, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" and i1 <= target_idx < i2:
            rj = j1 + (target_idx - i1)
            if 0 <= rj < len(raw_toks) and raw_toks[rj][0] == "NUM":
                cand = _verify(raw_toks[rj][2], raw_toks[rj][3])
                if cand is not None:
                    return cand

    # 3. Context fallback for `: readback` and `r_factor`
    if se.kind == "readback":
        colon_ord = sum(1 for k in range(target_idx) if exp_toks[k][1] == ":") - 1
        if colon_ord >= 0:
            seen_c = 0
            for ri, (_rk, rlex, _rs, _re) in enumerate(raw_toks):
                if rlex == ":":
                    if seen_c == colon_ord and ri + 1 < len(raw_toks):
                        if raw_toks[ri + 1][0] == "NUM":
                            cand = _verify(raw_toks[ri + 1][2], raw_toks[ri + 1][3])
                            if cand is not None:
                                return cand
                        elif (
                            ri + 2 < len(raw_toks)
                            and raw_toks[ri + 1][0] == "OP"
                            and raw_toks[ri + 1][1] in ("+", "-")
                            and raw_toks[ri + 2][0] == "NUM"
                        ):
                            cand = _verify(raw_toks[ri + 1][2], raw_toks[ri + 2][3])
                            if cand is not None:
                                return cand
                    seen_c += 1

    if se.kind == "r_factor":
        kw_ord = sum(1 for k in range(target_idx) if exp_toks[k][1] == se.keyword) - 1
        if kw_ord >= 0:
            seen_k = 0
            for ri, (_rk, rlex, _rs, _re) in enumerate(raw_toks):
                if rlex == se.keyword:
                    if seen_k == kw_ord and ri + 1 < len(raw_toks) and raw_toks[ri + 1][0] == "NUM":
                        cand = _verify(raw_toks[ri + 1][2], raw_toks[ri + 1][3])
                        if cand is not None:
                            return cand
                    seen_k += 1

    # 4. Unique numeric match fallback (only when unique on raw line and preceded by matching keyword if known)
    num_cands = [
        (rs, re_)
        for rk, _rlex, rs, re_ in raw_toks
        if rk == "NUM" and _verify(rs, re_) is not None
    ]
    if len(num_cands) == 1:
        return num_cands[0]

    return None


def _collect_macro_arg_candidates(
    raw_line: str,
    masked_raw: str,
) -> tuple[
    list[tuple[str, str | None, int, int, float]],
    list[tuple[int, int, float]],
    list[tuple[int, int, float]],
]:
    """Extract unambiguous numeric argument spans from macro calls on a raw `.inp` line.

    Returns:
      - pair_cands: `(code_kind, code_name, rs, re, val)` for `If_Prm_Eqn_Rpt`-style `(code, val)` pairs
      - mvw_cands: `(rs, re, val)` for `MVW(m, v, w)` arguments
      - single_cands: `(rs, re, val)` for single-argument `Macro(val)` calls
    """
    toks = _tokenize_inp_masked_line(masked_raw)
    pair_cands: list[tuple[str, str | None, int, int, float]] = []
    mvw_cands: list[tuple[int, int, float]] = []
    single_cands: list[tuple[int, int, float]] = []

    i = 0
    nt = len(toks)
    while i < nt:
        if toks[i][0] == "IDENT" and i + 1 < nt and toks[i + 1][1] == "(":
            macro_name = toks[i][1]
            # Split top-level comma arguments inside (...)
            j = i + 2
            depth = 1
            args: list[list[tuple[str, str, int, int]]] = [[]]
            while j < nt and depth > 0:
                lex = toks[j][1]
                if lex == "(":
                    depth += 1
                    args[-1].append(toks[j])
                elif lex == ")":
                    depth -= 1
                    if depth == 0:
                        break
                    args[-1].append(toks[j])
                elif lex == "," and depth == 1:
                    args.append([])
                else:
                    args[-1].append(toks[j])
                j += 1

            if depth != 0:
                # Unbalanced parens (multi-line macro call): skip safely
                break

            if macro_name == "MVW" and len(args) == 3:
                mvw_ok = True
                tmp_mvw: list[tuple[int, int, float]] = []
                for arg in args:
                    if len(arg) == 1 and arg[0][0] == "NUM":
                        val = _parse_inp_num_token(raw_line[arg[0][2] : arg[0][3]])
                        if val is not None:
                            tmp_mvw.append((arg[0][2], arg[0][3], val))
                            continue
                    mvw_ok = False
                    break
                if mvw_ok:
                    mvw_cands.extend(tmp_mvw)

            if len(args) == 1 and len(args[0]) == 1 and args[0][0][0] == "NUM":
                a0 = args[0][0]
                val = _parse_inp_num_token(raw_line[a0[2] : a0[3]])
                if val is not None:
                    single_cands.append((a0[2], a0[3], val))

            # Scan macro arguments in left-to-right order:
            # 1) Comma-separated (code_arg, num_arg) pairs: e.g. Zero_Error(@, 0.0)
            # 2) Space-separated forms inside a single comma-argument:
            #    @ IDENT <num>, ! IDENT <num>, @ <num>, IDENT <num>
            #    e.g. Hexagonal(@ 4.756, @ 12.989), Full_Axial_Model(..., @ 7.997),
            #    Cubic(@ 5.43), site ... x @ 0.1 y @ 0.2
            ai = 0
            while ai < len(args):
                if ai + 1 < len(args):
                    c_arg = args[ai]
                    v_arg = args[ai + 1]
                    if len(v_arg) == 1 and v_arg[0][0] == "NUM" and c_arg:
                        code_kind: str | None = None
                        code_name: str | None = None
                        if len(c_arg) == 1 and c_arg[0][1] == "@":
                            code_kind = "at"
                        elif len(c_arg) == 1 and c_arg[0][0] == "IDENT":
                            code_kind = "named"
                            code_name = c_arg[0][1]
                        elif len(c_arg) == 2 and c_arg[0][1] == "@" and c_arg[1][0] == "IDENT":
                            code_kind = "at"
                            code_name = c_arg[1][1]
                        elif len(c_arg) == 2 and c_arg[0][1] == "!" and c_arg[1][0] == "IDENT":
                            code_kind = "fixed"
                            code_name = c_arg[1][1]
                        if code_kind is not None:
                            val = _parse_inp_num_token(raw_line[v_arg[0][2] : v_arg[0][3]])
                            if val is not None:
                                pair_cands.append(
                                    (code_kind, code_name, v_arg[0][2], v_arg[0][3], val)
                                )
                                ai += 2
                                continue

                arg_toks = args[ai]
                ti = 0
                na = len(arg_toks)
                while ti < na:
                    tk0 = arg_toks[ti]
                    if (
                        ti + 2 < na
                        and tk0[1] in ("@", "!")
                        and arg_toks[ti + 1][0] == "IDENT"
                        and arg_toks[ti + 2][0] == "NUM"
                    ):
                        val = _parse_inp_num_token(
                            raw_line[arg_toks[ti + 2][2] : arg_toks[ti + 2][3]]
                        )
                        if val is not None:
                            ck = "at" if tk0[1] == "@" else "fixed"
                            pair_cands.append(
                                (ck, arg_toks[ti + 1][1], arg_toks[ti + 2][2], arg_toks[ti + 2][3], val)
                            )
                            ti += 3
                            continue
                    if ti + 1 < na and tk0[1] == "@" and arg_toks[ti + 1][0] == "NUM":
                        val = _parse_inp_num_token(
                            raw_line[arg_toks[ti + 1][2] : arg_toks[ti + 1][3]]
                        )
                        if val is not None:
                            pair_cands.append(
                                ("at", None, arg_toks[ti + 1][2], arg_toks[ti + 1][3], val)
                            )
                            ti += 2
                            continue
                    if ti + 1 < na and tk0[0] == "IDENT" and arg_toks[ti + 1][0] == "NUM":
                        val = _parse_inp_num_token(
                            raw_line[arg_toks[ti + 1][2] : arg_toks[ti + 1][3]]
                        )
                        if val is not None:
                            pair_cands.append(
                                ("named", tk0[1], arg_toks[ti + 1][2], arg_toks[ti + 1][3], val)
                            )
                            ti += 2
                            continue
                    ti += 1
                ai += 1

            i = j + 1
            continue
        i += 1

    return pair_cands, mvw_cands, single_cands


def _map_macro_line_edits(
    raw_line: str,
    masked_raw: str,
    line_edits: list[tuple[_SpanEdit, float]],
) -> list[tuple[int, int, str]]:
    """Map macro-expanded `_SpanEdit`s onto a raw `.inp` macro call line when unambiguous."""
    pair_cands, mvw_cands, single_cands = _collect_macro_arg_candidates(raw_line, masked_raw)
    mapped: list[tuple[int, int, str]] = []

    # Check MVW(m, v, w) first
    mvw_edits = [
        (se, old_v)
        for se, old_v in line_edits
        if se.kind == "computed" and se.keyword in ("cell_mass", "cell_volume", "weight_percent")
    ]
    if len(mvw_cands) == 3 and len(mvw_edits) == 3:
        if all(_nums_match_approx(mvw_cands[k][2], mvw_edits[k][1]) for k in range(3)):
            for k in range(3):
                rs, re_, _ = mvw_cands[k]
                mapped.append((rs, re_, mvw_edits[k][0].replacement))

    rem_edits = [
        (se, old_v)
        for se, old_v in line_edits
        if not (
            len(mvw_cands) == 3
            and len(mvw_edits) == 3
            and se.kind == "computed"
            and se.keyword in ("cell_mass", "cell_volume", "weight_percent")
        )
    ]
    if not rem_edits:
        return mapped

    if pair_cands:
        cand_cursor = 0
        for se, old_v in rem_edits:
            pdef = se.pdef
            p_is_refined = bool(pdef is not None and pdef.is_refined)
            p_named = (
                pdef.name
                if (pdef is not None and not pdef.is_anonymous and not pdef.is_auto)
                else None
            )
            matched_idx: int | None = None
            for ci in range(cand_cursor, len(pair_cands)):
                c_kind, c_name, _rs, _re, c_val = pair_cands[ci]
                if not _nums_match_approx(c_val, old_v):
                    continue
                if p_is_refined and c_kind == "fixed":
                    continue
                if pdef is not None and pdef.expr is None and not p_is_refined and c_kind == "at":
                    continue
                if p_named is not None and c_kind == "named" and c_name != p_named:
                    continue
                if p_named is not None and c_kind == "at" and c_name is not None and c_name != p_named:
                    continue
                if p_named is None and c_kind == "named":
                    continue
                matched_idx = ci
                break
            if matched_idx is not None:
                _ck, _cn, rs, re_, _cv = pair_cands[matched_idx]
                mapped.append((rs, re_, se.replacement))
                cand_cursor = matched_idx + 1
        return mapped

    if len(rem_edits) == 1 and len(single_cands) == 1:
        se, old_v = rem_edits[0]
        rs, re_, c_val = single_cands[0]
        if _nums_match_approx(c_val, old_v):
            mapped.append((rs, re_, se.replacement))

    return mapped


def render_inp_text(
    raw_text: str,
    doc: InpDocument,
    results: Any = None,
) -> str:
    """Update raw `.inp` text in-place with refined values, ESDs, limits, readbacks, and R-factors.

    Preserves user formatting, comments, `#include`s, `#define`/`#if`, and macro structure.
    """
    view, span_edits = _collect_out_span_edits(doc, results)
    norm_raw = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = norm_raw.split("\n")
    raw_line_starts: list[int] = []
    acc = 0
    for ln in raw_lines:
        raw_line_starts.append(acc)
        acc += len(ln) + 1

    exp_lines = doc.source_text.split("\n")
    exp_line_starts: list[int] = []
    acc_e = 0
    for ln in exp_lines:
        exp_line_starts.append(acc_e)
        acc_e += len(ln) + 1

    raw_depths = _compute_block_depths(raw_lines)
    masked_raw_cache: dict[int, str] = {}

    def _get_masked_raw(r_idx: int) -> str:
        cached = masked_raw_cache.get(r_idx)
        if cached is None:
            d_before = raw_depths[r_idx][0] if r_idx < len(raw_depths) else 0
            cached = _mask_raw_line_keep_len(raw_lines[r_idx], d_before)
            masked_raw_cache[r_idx] = cached
        return cached

    all_lm_sources = {lm.source_file for lm in doc.line_map}
    abs_edits: dict[tuple[int, int], str] = {}
    macro_edits_by_raw: dict[int, list[tuple[_SpanEdit, float]]] = {}

    for se in span_edits:
        s, e = se.span
        orig_tok = doc.source_text[s:e]
        if "\n" in orig_tok:
            continue
        old_exp_num = _parse_inp_num_token(orig_tok)
        if old_exp_num is None:
            continue

        exp_idx = doc.source_text[:s].count("\n")
        if exp_idx < 0 or exp_idx >= len(doc.line_map) or exp_idx >= len(exp_lines):
            continue
        lm = doc.line_map[exp_idx]
        if not _is_main_source_file(lm.source_file, doc.source_name, all_lm_sources):
            continue
        raw_idx = lm.source_line - 1
        if raw_idx < 0 or raw_idx >= len(raw_lines):
            continue

        if lm.macro_trace:
            macro_edits_by_raw.setdefault(raw_idx, []).append((se, old_exp_num))
        else:
            exp_col_s = s - exp_line_starts[exp_idx]
            exp_col_e = e - exp_line_starts[exp_idx]
            span_on_raw = _find_unexpanded_raw_span(
                se,
                old_exp_num,
                exp_lines[exp_idx],
                exp_col_s,
                exp_col_e,
                raw_lines[raw_idx],
                _get_masked_raw(raw_idx),
            )
            if span_on_raw is not None:
                rs, re_ = span_on_raw
                base = raw_line_starts[raw_idx]
                abs_edits[(base + rs, base + re_)] = se.replacement

    for raw_idx, line_edits in macro_edits_by_raw.items():
        mapped = _map_macro_line_edits(
            raw_lines[raw_idx],
            _get_masked_raw(raw_idx),
            line_edits,
        )
        base = raw_line_starts[raw_idx]
        for rs, re_, repl in mapped:
            abs_edits[(base + rs, base + re_)] = repl

    # Sort and verify non-overlapping raw edits
    sorted_raw = sorted(abs_edits.items(), key=lambda item: (item[0][0], item[0][1]))
    filtered_raw: list[tuple[tuple[int, int], str]] = []
    prev_end = -1
    for (rs, re_), repl in sorted_raw:
        if rs < prev_end:
            continue
        filtered_raw.append(((rs, re_), repl))
        prev_end = re_

    out_inp = norm_raw
    for (rs, re_), repl in reversed(filtered_raw):
        out_inp = out_inp[:rs] + repl + out_inp[re_:]

    has_r_wp = (
        "r_wp" in doc.r_factor_spans
        or doc.root.r_wp is not None
        or any(
            isinstance(getattr(xn, "r_factor_spans", None), Mapping)
            and "r_wp" in xn.r_factor_spans
            for xn in doc.xdds
        )
    )
    if (
        results is not None
        and view.r_wp is not None
        and math.isfinite(float(view.r_wp))
        and view.patterns
        and not has_r_wp
    ):
        r_parts: list[str] = []
        for kw in ("r_wp", "r_p", "r_exp", "gof"):
            val = _top_metric_from_results(view, kw)
            if val is not None and math.isfinite(float(val)):
                r_parts.append(f"{kw}  {_format_keyword_number(float(val), kw)}")
        if r_parts:
            out_inp = "  ".join(r_parts) + "\n" + out_inp

    return out_inp


def resolve_out_path(
    doc: InpDocument,
    default_out_path: Path | str,
    results: Any = None,
) -> Path:
    """Resolve the `.out` target path, honoring any `out_file` directive in the AST."""
    default_p = Path(default_out_path)
    view = _ResultView.from_raw(results)
    phases = _phase_nodes(doc)
    md_alias_map = _build_md_alias_map(doc)
    state, id_vals, id_esds = _build_global_state(doc, view, md_alias_map)

    found_node: AstNode | None = None
    found_val: Any = None
    if "out_file" in doc.root.attrs:
        found_node = doc.root
        found_val = doc.root.attrs["out_file"]
    else:
        for node in doc.root.iter_subtree():
            if "out_file" in node.attrs:
                found_node = node
                found_val = node.attrs["out_file"]
                break

    if found_val is None:
        return default_p

    if isinstance(found_val, ExprNode):
        ctx = _make_scoped_eval_context(doc, found_node, view, state, id_vals, id_esds, phases)
        evaluated = found_val.eval(ctx)
        target_str = str(evaluated)
    elif isinstance(found_val, ParamDef):
        if found_val.expr is not None:
            ctx = _make_scoped_eval_context(doc, found_node, view, state, id_vals, id_esds, phases)
            target_str = str(found_val.expr.eval(ctx))
        else:
            target_str = str(found_val.initial_value)
    else:
        target_str = str(found_val).strip()

    if not target_str:
        return default_p
    target_p = Path(target_str)
    if target_p.is_absolute():
        return target_p
    return default_p.parent / target_p


def write_out(
    doc: InpDocument,
    results: Any,
    out_path: Path | str,
    *,
    original_text: str | None = None,
) -> Path:
    """Write `.out` file to `out_path` without creating missing parent directories."""
    target = Path(out_path)
    if target.exists() and target.is_dir():
        raise OutWriteError(f"Output path is an existing directory: {target}")
    if not target.parent.exists():
        raise OutWriteError(f"Output parent directory does not exist: {target.parent}")

    rendered = render_out_text(doc, results, original_text=original_text)
    try:
        target.write_text(rendered, encoding="utf-8")
    except OSError as exc:
        raise OutWriteError(f"Failed to write .out file {target}: {exc}") from exc
    return target


# ---------------------------------------------------------------------------
# Custom Formatted Outputs (`out`, `xdd_out`, `phase_out`, `atom_out`, ...)
# ---------------------------------------------------------------------------

_PRINTF_TOKEN_RE = re.compile(r"%([+\- 0#]*)(\d*)(?:\.(\d+))?([a-zA-Z%]?)")
_VALID_INT_CONVS = frozenset({"d", "i", "u", "o", "x", "X"})
_VALID_FLOAT_CONVS = frozenset({"f", "F", "e", "E", "g", "G"})
_VALID_CONVS = _VALID_INT_CONVS | _VALID_FLOAT_CONVS | frozenset({"s", "V", "%"})


def _unescape_out_fmt(fmt: str, *, unescape_percent: bool) -> str:
    # TOPAS unescapes only \n and \t; \r and \\ stay literal; %% unescapes only when printf active
    out: list[str] = []
    i = 0
    n = len(fmt)
    while i < n:
        if fmt[i] == "\\" and i + 1 < n:
            nxt = fmt[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
        if unescape_percent and fmt[i : i + 2] == "%%":
            out.append("%")
            i += 2
            continue
        out.append(fmt[i])
        i += 1
    return "".join(out)


def _format_string_spec(flags: str, width_s: str, prec_s: str, s_val: str) -> str:
    if prec_s:
        s_val = s_val[: int(prec_s)]
    if not width_s:
        return s_val
    width = int(width_s)
    if "-" in flags:
        return s_val.ljust(width)
    return s_val.rjust(width)


def _coerce_float_for_fmt(val: Any) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return _check_finite(float(val), "out_eqn")
    if isinstance(val, str):
        try:
            return _check_finite(float(val), "out_eqn")
        except ValueError as exc:
            raise OutWriteError(f"Expected numeric value for format specifier, got {val!r}") from exc
    raise OutWriteError(f"Expected numeric value for format specifier, got {val!r}")


def _coerce_str_for_fmt(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, Mapping):
        for k in ("site", "name", "atom"):
            if k in val and val[k] is not None:
                return str(val[k])
    if isinstance(val, SiteNode):
        return val.site_name or val.name or ""
    if isinstance(val, AstNode):
        return val.name or val.node_type
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = _check_finite(float(val), "out_eqn")
        return str(int(fv)) if fv.is_integer() else f"{fv:g}"
    return str(val)


_FORMAT_SPEC_CACHE: dict[tuple[str, bool], tuple[tuple[Any, ...], ...]] = {}


def _compile_printf_plan(fmt_raw: str, is_err_fmt: bool) -> tuple[tuple[Any, ...], ...]:
    key = (fmt_raw, is_err_fmt)
    hit = _FORMAT_SPEC_CACHE.get(key)
    if hit is not None:
        return hit
    plan: list[tuple[Any, ...]] = []
    pos = 0
    n = len(fmt_raw)
    used_arg = False

    while pos < n:
        pct = fmt_raw.find("%", pos)
        if pct == -1:
            plan.append((0, _unescape_out_fmt(fmt_raw[pos:], unescape_percent=False)))
            break
        if pct > pos:
            plan.append((0, _unescape_out_fmt(fmt_raw[pos:pct], unescape_percent=False)))

        m = _PRINTF_TOKEN_RE.match(fmt_raw, pct)
        if m is None or not m.group(4):
            raise OutWriteError(f"Malformed or incomplete format specifier at {fmt_raw[pct:]!r}")

        flags, width_s, prec_s, conv = m.group(1), m.group(2), m.group(3) or "", m.group(4)
        if conv not in _VALID_CONVS:
            raise OutWriteError(f"Unsupported format specifier %{conv!r} in out_fmt")

        if conv == "%":
            if flags or width_s or prec_s:
                raise OutWriteError(f"Invalid modifiers on '%%' in {fmt_raw!r}")
            plan.append((0, "%"))
            pos = m.end()
            continue

        if is_err_fmt and conv == "s":
            raise OutWriteError("Format specifier '%s' is invalid in out_fmt_err (expects numeric ESD)")

        if used_arg:
            raise OutWriteError(f"Multiple format placeholders in single out_fmt: {fmt_raw!r}")
        used_arg = True

        if conv == "V":
            if flags or width_s or prec_s:
                raise OutWriteError(f"Width/precision modifiers are not supported on %V: {m.group(0)!r}")
            plan.append((1,))
        elif conv == "s":
            plan.append((2, flags, width_s, prec_s))
        elif conv in _VALID_INT_CONVS:
            if conv == "u":
                spec = f"%{flags}{width_s}{('.' + prec_s) if prec_s else ''}d"
                plan.append((3, True, spec))
            else:
                plan.append((3, False, m.group(0)))
        else:
            plan.append((4, m.group(0)))

        pos = m.end()

    res = tuple(plan)
    if len(_FORMAT_SPEC_CACHE) >= 2048:
        _FORMAT_SPEC_CACHE.clear()
    _FORMAT_SPEC_CACHE[key] = res
    return res


def _format_printf_single(
    fmt_raw: str,
    val: Any,
    esd: float | None = None,
    *,
    is_err_fmt: bool = False,
) -> str:
    plan = _compile_printf_plan(fmt_raw, is_err_fmt)
    if len(plan) == 1:
        op = plan[0]
        kind = op[0]
        if kind == 0:
            return op[1]
        if kind == 1:
            return format_value_esd_v(_coerce_float_for_fmt(val), esd)
        if kind == 2:
            return _format_string_spec(op[1], op[2], op[3], _coerce_str_for_fmt(val))
        if kind == 3:
            ival = int(round(_coerce_float_for_fmt(val)))
            return op[2] % ((ival if ival >= 0 else (ival & 0xFFFFFFFF)) if op[1] else ival)
        return op[1] % _coerce_float_for_fmt(val)

    parts: list[str] = []
    for op in plan:
        kind = op[0]
        if kind == 0:
            parts.append(op[1])
        elif kind == 1:
            parts.append(format_value_esd_v(_coerce_float_for_fmt(val), esd))
        elif kind == 2:
            parts.append(_format_string_spec(op[1], op[2], op[3], _coerce_str_for_fmt(val)))
        elif kind == 3:
            ival = int(round(_coerce_float_for_fmt(val)))
            parts.append(op[2] % ((ival if ival >= 0 else (ival & 0xFFFFFFFF)) if op[1] else ival))
        else:
            parts.append(op[1] % _coerce_float_for_fmt(val))
    return "".join(parts)


def _split_out_record_entries(rec: OutRecordNode) -> list[tuple[str, str | None, ParamDef | None]]:
    """Pair (out_fmt, out_fmt_err, out_eqn) sequentially per column entry."""
    entries: list[tuple[str, str | None, ParamDef | None]] = []
    cur_fmt: str | None = None
    cur_err: str | None = None
    cur_eqn: ParamDef | None = None

    def _flush() -> None:
        nonlocal cur_fmt, cur_err, cur_eqn
        if cur_fmt is not None or cur_eqn is not None:
            entries.append((cur_fmt if cur_fmt is not None else "%.9g", cur_err, cur_eqn))
        cur_fmt = None
        cur_err = None
        cur_eqn = None

    for k, v in rec.items:
        if k == "out_fmt":
            if cur_fmt is not None:
                _flush()
            cur_fmt = str(v)
        elif k == "out_fmt_err":
            if cur_err is not None:
                _flush()
            cur_err = str(v)
        elif k == "out_eqn" and isinstance(v, ParamDef):
            if cur_eqn is not None:
                _flush()
            cur_eqn = v

    _flush()
    return entries


def _eval_eqn_and_esd(
    doc: InpDocument,
    eqn_pdef: ParamDef,
    ctx: EvalContext,
    scope_node: AstNode | None,
    id_esds: dict[int, float],
    row_overrides: dict[str, Any] | None = None,
    lookup_cache: dict[tuple[Any, ...], Any] | None = None,
    need_esd: bool = True,
) -> tuple[Any, float]:
    expr = eqn_pdef.expr
    if expr is None:
        val: Any = eqn_pdef.initial_value
        esd = id_esds.get(eqn_pdef.id, eqn_pdef.esd or 0.0) if need_esd else 0.0
        return val, esd

    if isinstance(expr, LiteralNode):
        return expr.value, 0.0

    if isinstance(expr, CallNode) and expr.func == "Get" and len(expr.args) == 1 and row_overrides:
        a0_f = expr.args[0]
        key_f = a0_f.value if hasattr(a0_f, "value") and isinstance(a0_f.value, str) else getattr(a0_f, "name", None)
        if isinstance(key_f, str) and key_f in row_overrides:
            val_f = row_overrides[key_f]
            if isinstance(val_f, str):
                return val_f, 0.0
            esd_k_f = f"{key_f}_esd"
            esd_raw_f = row_overrides.get(esd_k_f)
            if esd_raw_f is not None:
                return val_f, float(esd_raw_f)
            ctx_sig_f = ctx.get_esd(key_f)
            if ctx_sig_f != 0.0:
                return val_f, ctx_sig_f

    val = expr.eval(ctx)
    if isinstance(val, str) or not need_esd:
        return val, 0.0

    # Determine ESD for %V and out_fmt_err
    esd_val: float | None = None
    sc_id = id(scope_node)
    if isinstance(expr, VarNode):
        if lookup_cache is not None:
            ck = ("param", expr.name, sc_id)
            if ck in lookup_cache:
                pdef = lookup_cache[ck]
            else:
                pdef = doc._lookup_param_in_scope(expr.name, scope_node)
                lookup_cache[ck] = pdef
        else:
            pdef = doc._lookup_param_in_scope(expr.name, scope_node)
        if pdef is not None:
            if pdef.id in id_esds:
                esd_val = id_esds[pdef.id]
            elif pdef.esd is not None:
                esd_val = pdef.esd
            elif pdef.expr is not None:
                esd_scope = pdef.owner_node or pdef.scope_node or scope_node
                esd_val = _eval_readback_esd(doc, pdef.expr, ctx, esd_scope, id_esds)
        if esd_val is None:
            ctx_sig = ctx.get_esd(expr.name)
            if ctx_sig != 0.0:
                esd_val = ctx_sig
    elif isinstance(expr, CallNode) and expr.func == "Get" and len(expr.args) == 1:
        a0 = expr.args[0]
        key = a0.value if hasattr(a0, "value") and isinstance(a0.value, str) else getattr(a0, "name", None)
        if isinstance(key, str):
            if row_overrides and f"{key}_esd" in row_overrides and row_overrides[f"{key}_esd"] is not None:
                esd_val = float(row_overrides[f"{key}_esd"])
            else:
                if lookup_cache is not None:
                    ck = ("attr", key, sc_id)
                    if ck in lookup_cache:
                        found = lookup_cache[ck]
                    else:
                        found = doc._find_attr_on_scope(key, scope_node)
                        lookup_cache[ck] = found
                else:
                    found = doc._find_attr_on_scope(key, scope_node)
                if isinstance(found, ParamDef):
                    esd_val = id_esds.get(found.id, found.esd)
                    if esd_val is None and found.expr is not None:
                        esd_scope = found.owner_node or found.scope_node or scope_node
                        esd_val = _eval_readback_esd(doc, found.expr, ctx, esd_scope, id_esds)
                if esd_val is None:
                    ctx_sig = ctx.get_esd(key)
                    if ctx_sig != 0.0:
                        esd_val = ctx_sig
    elif isinstance(expr, CallNode) and expr.func == "Get" and len(expr.args) >= 2:
        try:
            cur_obj = expr.args[0].eval(ctx) if isinstance(expr.args[0], CallNode) else ctx.get_attr(
                expr.args[0].value if hasattr(expr.args[0], "value") and isinstance(expr.args[0].value, str) else getattr(expr.args[0], "name", "")
            )
            field_keys = [
                a.value if hasattr(a, "value") and isinstance(a.value, str) else getattr(a, "name", None)
                for a in expr.args[1:]
            ]
            for fk in field_keys[:-1]:
                if isinstance(cur_obj, Mapping) and isinstance(fk, str):
                    cur_obj = cur_obj.get(fk)
                else:
                    cur_obj = None
                    break
            last_fk = field_keys[-1]
            if isinstance(cur_obj, Mapping) and isinstance(last_fk, str) and f"{last_fk}_esd" in cur_obj:
                raw_e = cur_obj[f"{last_fk}_esd"]
                if raw_e is not None:
                    esd_val = float(raw_e)
        except Exception:
            pass
    elif (
        isinstance(expr, CallNode)
        and expr.func == "Get_From_String"
        and len(expr.args) == 2
        and row_overrides
    ):
        a1 = expr.args[1]
        field_name = a1.value if hasattr(a1, "value") and isinstance(a1.value, str) else getattr(a1, "name", None)
        if isinstance(field_name, str) and f"{field_name}_esd" in row_overrides:
            raw_e = row_overrides[f"{field_name}_esd"]
            if raw_e is not None:
                esd_val = float(raw_e)

    if esd_val is None:
        esd_val = _eval_readback_esd(doc, expr, ctx, scope_node, id_esds) or 0.0

    return val, float(esd_val)


def _try_vec_xdd_out(
    doc: InpDocument,
    records: list[OutRecordNode],
    ctx: EvalContext,
    scope_node: AstNode | None,
    xs: Sequence[float],
    yobs: Sequence[float],
    ycalc: Sequence[float],
    sigma: Sequence[float],
    x1: float,
    x2: float,
    rendered_parts: list[str],
    lookup_cache: dict[tuple[Any, ...], Any] | None = None,
) -> bool:
    """Vectorize `xdd_out`/`phase_out_X` numeric formatting when no ESD/callback prevents array eval."""
    npts = len(xs)
    if npts < 16 or not records:
        return False

    x_arr = np.asarray(xs, dtype=np.float64)
    yobs_arr = np.asarray(yobs, dtype=np.float64) if len(yobs) == npts else np.array(
        [float(yobs[i]) if i < len(yobs) else 0.0 for i in range(npts)], dtype=np.float64
    )
    ycalc_arr = np.asarray(ycalc, dtype=np.float64) if len(ycalc) == npts else np.array(
        [float(ycalc[i]) if i < len(ycalc) else 0.0 for i in range(npts)], dtype=np.float64
    )
    sig_arr = np.asarray(sigma, dtype=np.float64) if len(sigma) == npts else np.array(
        [float(sigma[i]) if i < len(sigma) else 0.0 for i in range(npts)], dtype=np.float64
    )
    arr_vars = {
        "X": x_arr,
        "Xi": np.arange(npts, dtype=np.float64),
        "Yobs": yobs_arr,
        "Ycalc": ycalc_arr,
        "SigmaYobs": sig_arr,
    }
    scalar_res = {
        k: float(v)
        for k, v in ctx.reserved.items()
        if isinstance(k, str) and k not in arr_vars and isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    scalar_res["X1"] = float(x1)
    scalar_res["X2"] = float(x2)

    fmt_chunks: list[str] = []
    col_lists: list[list[float]] = []

    for rec in records:
        if lookup_cache is not None:
            sk = ("split", id(rec))
            entries = lookup_cache.get(sk)
            if entries is None:
                entries = _split_out_record_entries(rec)
                lookup_cache[sk] = entries
        else:
            entries = _split_out_record_entries(rec)

        for fmt, err_fmt, eq_pdef in entries:
            if err_fmt is not None:
                return False
            if eq_pdef is None:
                fmt_chunks.append(_unescape_out_fmt(fmt, unescape_percent=False).replace("%", "%%"))
                continue
            specs = [m for m in _PRINTF_TOKEN_RE.finditer(fmt) if m.group(4) != "%"]
            if len(specs) != 1 or specs[0].group(4) in ("V", "s", "d", "i", "o", "u", "x", "X"):
                return False
            if eq_pdef.expr is None:
                val_c = float(eq_pdef.initial_value)
                rendered_c = _format_printf_single(fmt, val_c, esd=0.0, is_err_fmt=False)
                fmt_chunks.append(rendered_c.replace("%", "%%"))
                continue
            if isinstance(eq_pdef.expr, VarNode) and eq_pdef.expr.name in arr_vars:
                vec_v: Any = arr_vars[eq_pdef.expr.name]
            else:
                try:
                    vec_v = eval_expr_vectorized(
                        eq_pdef.expr,
                        doc,
                        scope_node=scope_node,
                        state=ctx.state,
                        array_vars=arr_vars,
                        scalar_reserved=scalar_res,
                        callbacks=ctx.callbacks,
                    )
                except Exception:
                    return False
            if vec_v is None:
                return False
            arr_v = np.asarray(vec_v, dtype=np.float64)
            if arr_v.ndim == 0:
                rendered_s = _format_printf_single(fmt, float(arr_v), esd=0.0, is_err_fmt=False)
                fmt_chunks.append(rendered_s.replace("%", "%%"))
                continue
            if arr_v.shape != (npts,):
                return False
            fmt_u = _unescape_out_fmt(fmt, unescape_percent=False)
            try:
                _ = fmt_u % float(arr_v[0])
            except Exception:
                return False
            fmt_chunks.append(fmt_u)
            col_lists.append(arr_v.tolist())

    row_fmt = "".join(fmt_chunks)
    if not col_lists:
        rendered_parts.append(row_fmt * npts)
    elif len(col_lists) == 1:
        c0 = col_lists[0]
        rendered_parts.extend(row_fmt % v for v in c0)
    else:
        rendered_parts.extend(row_fmt % vals for vals in zip(*col_lists))
    return True


def _try_vec_phase_out(
    doc: InpDocument,
    records: list[OutRecordNode],
    ctx: EvalContext,
    scope_node: AstNode | None,
    refs: list[dict[str, Any]],
    rendered_parts: list[str],
    lookup_cache: dict[tuple[Any, ...], Any] | None = None,
) -> bool:
    """Vectorize `phase_out` reflection table formatting when no ESD/callback prevents array eval."""
    nrefs = len(refs)
    if nrefs < 16 or not records:
        return False

    _phase_keys = (
        "H", "K", "L", "M", "Mobs", "D_spacing", "Th", "Xo", "Lam", "Laue_Lam",
        "A01", "A11", "B01", "B11",
        "I_no_scale_pks", "I_after_scale_pks",
        "Iobs_no_scale_pks", "Iobs_no_scale_pks_err",
        "Fcalc", "Fobs", "Ycalc", "Yobs", "SigmaYobs",
    )
    arr_vars: dict[str, np.ndarray] = {}
    for rk in _phase_keys:
        if rk in refs[0] or any(rk in r for r in refs):
            arr_vars[rk] = np.array([float(r.get(rk, 0.0)) for r in refs], dtype=np.float64)
        else:
            arr_vars[rk] = np.zeros(nrefs, dtype=np.float64)

    scalar_res = {
        k: float(v)
        for k, v in ctx.reserved.items()
        if isinstance(k, str) and k not in arr_vars and isinstance(v, (int, float)) and not isinstance(v, bool)
    }

    fmt_chunks: list[str] = []
    col_lists: list[list[float]] = []

    for rec in records:
        if lookup_cache is not None:
            sk = ("split", id(rec))
            entries = lookup_cache.get(sk)
            if entries is None:
                entries = _split_out_record_entries(rec)
                lookup_cache[sk] = entries
        else:
            entries = _split_out_record_entries(rec)

        for fmt, err_fmt, eq_pdef in entries:
            if err_fmt is not None:
                return False
            if eq_pdef is None:
                fmt_chunks.append(_unescape_out_fmt(fmt, unescape_percent=False).replace("%", "%%"))
                continue
            specs = [m for m in _PRINTF_TOKEN_RE.finditer(fmt) if m.group(4) != "%"]
            if len(specs) != 1 or specs[0].group(4) in ("V", "s", "d", "i", "o", "u", "x", "X"):
                return False
            if eq_pdef.expr is None:
                val_c = float(eq_pdef.initial_value)
                rendered_c = _format_printf_single(fmt, val_c, esd=0.0, is_err_fmt=False)
                fmt_chunks.append(rendered_c.replace("%", "%%"))
                continue
            if isinstance(eq_pdef.expr, VarNode) and eq_pdef.expr.name in arr_vars:
                vec_v: Any = arr_vars[eq_pdef.expr.name]
            else:
                try:
                    vec_v = eval_expr_vectorized(
                        eq_pdef.expr,
                        doc,
                        scope_node=scope_node,
                        state=ctx.state,
                        array_vars=arr_vars,
                        scalar_reserved=scalar_res,
                        callbacks=ctx.callbacks,
                    )
                except Exception:
                    return False
            if vec_v is None:
                return False
            arr_v = np.asarray(vec_v, dtype=np.float64)
            if arr_v.ndim == 0:
                rendered_s = _format_printf_single(fmt, float(arr_v), esd=0.0, is_err_fmt=False)
                fmt_chunks.append(rendered_s.replace("%", "%%"))
                continue
            if arr_v.shape != (nrefs,):
                return False
            fmt_u = _unescape_out_fmt(fmt, unescape_percent=False)
            try:
                _ = fmt_u % float(arr_v[0])
            except Exception:
                return False
            fmt_chunks.append(fmt_u)
            col_lists.append(arr_v.tolist())

    row_fmt = "".join(fmt_chunks)
    if not col_lists:
        rendered_parts.append(row_fmt * nrefs)
    elif len(col_lists) == 1:
        c0 = col_lists[0]
        rendered_parts.extend(row_fmt % v for v in c0)
    else:
        rendered_parts.extend(row_fmt % vals for vals in zip(*col_lists))
    return True


def _eval_records(
    doc: InpDocument,
    records: list[OutRecordNode],
    ctx: EvalContext,
    scope_node: AstNode | None,
    id_esds: dict[int, float],
    row_overrides: dict[str, Any] | None = None,
    lookup_cache: dict[tuple[Any, ...], Any] | None = None,
) -> str:
    chunks: list[str] = []
    for rec in records:
        if lookup_cache is not None:
            sk = ("split", id(rec))
            entries = lookup_cache.get(sk)
            if entries is None:
                entries = _split_out_record_entries(rec)
                lookup_cache[sk] = entries
        else:
            entries = _split_out_record_entries(rec)
        for fmt, err_fmt, eq_pdef in entries:
            if eq_pdef is None:
                chunks.append(_unescape_out_fmt(fmt, unescape_percent=False))
                continue
            _need_esd = (err_fmt is not None) or ("V" in fmt)
            val, esd = _eval_eqn_and_esd(
                doc, eq_pdef, ctx, scope_node, id_esds, row_overrides, lookup_cache=lookup_cache, need_esd=_need_esd
            )
            chunks.append(_format_printf_single(fmt, val, esd=esd, is_err_fmt=False))
            if err_fmt is not None:
                chunks.append(_format_printf_single(err_fmt, esd, esd=None, is_err_fmt=True))
    return "".join(chunks)


def _interp_array_at(xs: Sequence[float], ys: Sequence[float], xq: float) -> float:
    n = len(xs)
    if n == 0 or len(ys) == 0:
        return 0.0
    if xq <= xs[0]:
        return float(ys[0])
    if xq >= xs[-1]:
        return float(ys[-1])
    lo, hi = 0, n - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if xs[mid] <= xq:
            lo = mid
        else:
            hi = mid
    dx = float(xs[hi]) - float(xs[lo])
    if dx == 0.0:
        return float(ys[lo])
    t = (xq - float(xs[lo])) / dx
    return float(ys[lo]) * (1.0 - t) + float(ys[hi]) * t


def _collect_atom_rows(
    doc: InpDocument,
    str_node: AstNode,
    phase_idx: int | None,
    view: _ResultView,
    state: dict[str, Any],
    id_vals: dict[int, float],
    id_esds: dict[int, float],
    phases: list[AstNode],
    *,
    adps_only_phase: bool,
    mag_only: bool,
) -> list[dict[str, Any]]:
    """Collect per-(site, occ) atom dicts from results.structures or AST SiteNodes."""
    if phase_idx is not None and 0 <= phase_idx < len(view.structures):
        st = view.structures[phase_idx]
        raw_atoms = _get_field(st, "atoms", "sites")
        if raw_atoms is not None and not isinstance(raw_atoms, (str, bytes, Mapping)) and len(raw_atoms) > 0:
            rows: list[dict[str, Any]] = []
            any_adps = False
            for item in raw_atoms:
                if isinstance(item, Mapping):
                    d = {k: v for k, v in item.items() if v is not None}
                else:
                    d = {}
                    for k in (
                        "site", "atom", "num_posns", "x", "y", "z", "occ", "beq",
                        "u11", "u22", "u33", "u12", "u13", "u23",
                        "x_esd", "y_esd", "z_esd", "occ_esd", "beq_esd",
                        "u11_esd", "u22_esd", "u33_esd", "u12_esd", "u13_esd", "u23_esd",
                        "mlx", "mly", "mlz", "mg", "has_adps", "is_magnetic",
                    ):
                        if hasattr(item, k):
                            v = getattr(item, k)
                            if v is not None:
                                d[k] = v
                if "site" not in d and hasattr(item, "site_name"):
                    sn = getattr(item, "site_name")
                    if sn is not None:
                        d["site"] = sn
                if "site" not in d and hasattr(item, "name"):
                    sn = getattr(item, "name")
                    if sn is not None:
                        d["site"] = sn
                has_a = bool(d.get("has_adps")) or any(
                    d.get(k) is not None for k in ("u11", "u22", "u33", "u12", "u13", "u23")
                )
                if has_a:
                    any_adps = True
                for uk in ("u11", "u22", "u33", "u12", "u13", "u23"):
                    if d.get(uk) is None:
                        d[uk] = 0.0
                    if d.get(f"{uk}_esd") is None:
                        d[f"{uk}_esd"] = 0.0
                if mag_only:
                    is_m = d.get("is_magnetic")
                    if is_m is False:
                        continue
                    if is_m is None and not any(d.get(k) is not None for k in ("mlx", "mly", "mlz", "mg")):
                        continue
                rows.append(d)
            if adps_only_phase and not any_adps:
                return []
            if rows or not mag_only:
                return rows

    # Fallback to AST SiteNodes
    sites = [ch for ch in str_node.children if isinstance(ch, SiteNode)]
    any_site_adps = any(bool(s.adps) for s in sites)
    if adps_only_phase and not any_site_adps:
        return []

    rows = []
    for s in sites:
        if mag_only and not any(k in s.node_params or k in s.attrs for k in ("mlx", "mly", "mlz", "mg")):
            continue
        s_ctx = _make_scoped_eval_context(doc, s, view, state, id_vals, id_esds, phases)

        def _site_val_esd(kw: str, default: float = 0.0) -> tuple[float, float]:
            p = s.node_params.get(kw) or s.adps.get(kw)
            if p is None:
                return default, 0.0
            if p.id in id_vals:
                v = id_vals[p.id]
            elif p.expr is not None:
                v = p.expr.eval_float(s_ctx)
            else:
                v = p.initial_value
            e = id_esds.get(p.id, p.esd or 0.0)
            return float(v), float(e)

        xv, xe = _site_val_esd("x", 0.0)
        yv, ye = _site_val_esd("y", 0.0)
        zv, ze = _site_val_esd("z", 0.0)
        bv, be = _site_val_esd("beq", 0.0)
        npv, _ = _site_val_esd("num_posns", 1.0)
        u_vals: dict[str, float] = {}
        u_esds: dict[str, float] = {}
        for uk in ("u11", "u22", "u33", "u12", "u13", "u23"):
            uv, ue = _site_val_esd(uk, 0.0)
            u_vals[uk] = uv
            u_esds[f"{uk}_esd"] = ue
        m_vals: dict[str, float] = {}
        for mk in ("mlx", "mly", "mlz", "mg"):
            if mk in s.node_params or mk in s.attrs:
                mv, _ = _site_val_esd(mk, 0.0)
                m_vals[mk] = mv

        occs: list[tuple[str, ParamDef | None]] = list(s.occupancies) if s.occupancies else [("", None)]
        for species, occ_p in occs:
            if occ_p is not None:
                if occ_p.id in id_vals:
                    ov = id_vals[occ_p.id]
                elif occ_p.expr is not None:
                    ov = occ_p.expr.eval_float(s_ctx)
                else:
                    ov = occ_p.initial_value
                oe = id_esds.get(occ_p.id, occ_p.esd or 0.0)
            else:
                ov, oe = 1.0, 0.0
            row: dict[str, Any] = {
                "site": s.site_name,
                "atom": species,
                "num_posns": npv,
                "x": xv,
                "y": yv,
                "z": zv,
                "occ": float(ov),
                "beq": bv,
                "x_esd": xe,
                "y_esd": ye,
                "z_esd": ze,
                "occ_esd": float(oe),
                "beq_esd": be,
                **u_vals,
                **u_esds,
                **m_vals,
            }
            rows.append(row)
    return rows


def _collect_reflections(
    phase_node: AstNode | None,
    phase_idx: int | None,
    view: _ResultView,
) -> list[dict[str, Any]]:
    raw_refs: Any = None
    if view.reflections is not None:
        if isinstance(view.reflections, Mapping):
            p_name = getattr(phase_node, "phase_name", None) if phase_node is not None else None
            if phase_idx is not None and phase_idx in view.reflections:
                raw_refs = view.reflections[phase_idx]
            elif p_name and p_name in view.reflections:
                raw_refs = view.reflections[p_name]
        elif isinstance(view.reflections, Sequence) and phase_idx is not None and 0 <= phase_idx < len(view.reflections):
            raw_refs = view.reflections[phase_idx]

    if raw_refs is None and phase_idx is not None and 0 <= phase_idx < len(view.structures):
        raw_refs = _get_field(view.structures[phase_idx], "reflections", "hkls")

    if raw_refs is not None:
        out: list[dict[str, Any]] = []
        for r in raw_refs:
            d = dict(r) if isinstance(r, Mapping) else {
                k: getattr(r, k)
                for k in (
                    "H", "K", "L", "M", "Mobs", "D_spacing", "d", "Th", "th2", "two_th",
                    "Xo", "Lam", "Laue_Lam", "A01", "A11", "B01", "B11",
                    "I_no_scale_pks", "I_after_scale_pks", "Iobs_no_scale_pks",
                    "Iobs_no_scale_pks_err", "Fcalc", "Fobs", "Ycalc", "Yobs", "SigmaYobs",
                    "I", "F2",
                )
                if hasattr(r, k)
            }
            if "D_spacing" not in d and "d" in d:
                d["D_spacing"] = d["d"]
            if "Th" not in d:
                th2_v = d.get("th2", d.get("two_th"))
                if th2_v is not None:
                    d["Th"] = math.radians(0.5 * float(th2_v))
                elif d.get("D_spacing") and d.get("Lam"):
                    s_th = min(1.0, max(-1.0, float(d["Lam"]) / (2.0 * float(d["D_spacing"]))))
                    d["Th"] = math.asin(s_th)
            if "I_no_scale_pks" not in d:
                d["I_no_scale_pks"] = float(d.get("I", d.get("F2", 0.0)))
            if "I_after_scale_pks" not in d:
                d["I_after_scale_pks"] = float(d["I_no_scale_pks"])
            out.append(d)
        return out

    if phase_node is not None and "hkl_m_d_th2" in phase_node.attrs:
        out = []
        for row in phase_node.attrs["hkl_m_d_th2"]:
            i_p = row.get("I")
            i_val = i_p.initial_value if isinstance(i_p, ParamDef) else float(i_p or 0.0)
            th2_v = float(row.get("th2", 0.0))
            out.append({
                "H": float(row.get("h", 0)),
                "K": float(row.get("k", 0)),
                "L": float(row.get("l", 0)),
                "M": float(row.get("m", 1)),
                "Mobs": float(row.get("m", 1)),
                "D_spacing": float(row.get("d", 0.0)),
                "Th": math.radians(0.5 * th2_v),
                "Xo": th2_v,
                "I_no_scale_pks": i_val,
                "I_after_scale_pks": i_val,
            })
        return out

    return []


def _resolve_output_target(doc: InpDocument, raw_path: str, base_dir: Path | str | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if base_dir is not None:
        return Path(base_dir) / p
    if doc.source_name and doc.source_name != "<inline>":
        return Path(doc.source_name).parent / p
    return Path.cwd() / p


def _match_prm_filters(
    name: str,
    filter_str: str | None,
) -> bool:
    if filter_str is None:
        return True
    tokens = filter_str.split()
    pos = [t for t in tokens if not t.startswith("!")]
    neg = [t[1:] for t in tokens if t.startswith("!") and len(t) > 1]
    if any(fnmatch.fnmatchcase(name, pat) for pat in neg):
        return False
    if pos and not any(fnmatch.fnmatchcase(name, pat) for pat in pos):
        return False
    return True


def _select_prm_vals_columns(
    doc: InpDocument,
    prm_filter: str | None,
    dep_filter: str | None,
) -> list[ParamDef]:
    selected: list[ParamDef] = []
    seen_ids: set[int] = set()

    # Independent refined parameters in AST definition order
    for p in doc.params.all_params:
        if not p.is_refined or p.is_anonymous:
            continue
        if _match_prm_filters(p.name, prm_filter):
            selected.append(p)
            seen_ids.add(p.id)

    # Dependent equation parameters when out_prm_vals_dependents_filter is specified
    if dep_filter is not None:
        for p in doc.params.all_params:
            if p.id in seen_ids or not p.is_equation or p.is_anonymous or p.is_auto:
                continue
            if _match_prm_filters(p.name, dep_filter):
                selected.append(p)
                seen_ids.add(p.id)

    return selected


def write_prm_vals(
    doc: InpDocument,
    results: Any = None,
    base_dir: Path | str | None = None,
    *,
    include_per_iteration: bool = False,
) -> list[Path]:
    """Write `out_prm_vals_on_convergence` (and optionally `out_prm_vals_per_iteration` / `out_rwp`) files."""
    view = _ResultView.from_raw(results)
    phases = _phase_nodes(doc)
    md_alias_map = _build_md_alias_map(doc)
    state, id_vals, id_esds = _build_global_state(doc, view, md_alias_map)

    directives: list[tuple[str, DirectiveNode]] = []
    for node in doc.root.iter_subtree():
        if isinstance(node, DirectiveNode) and node.keyword in (
            "out_prm_vals_on_convergence",
            "out_prm_vals_per_iteration",
        ):
            directives.append((node.keyword, node))

    # Fallback if stored in node.attrs directly
    for attr_kw in ("out_prm_vals_on_convergence", "out_prm_vals_per_iteration"):
        for node in doc.root.iter_subtree():
            if attr_kw in node.attrs and not any(d.keyword == attr_kw and d.args == [node.attrs[attr_kw]] for _, d in directives):
                syn = DirectiveNode(keyword=attr_kw, args=[str(node.attrs[attr_kw])])
                syn.parent = node
                syn.attrs = dict(node.attrs)
                directives.append((attr_kw, syn))

    written: list[Path] = []

    def _eval_selected_vals(cols: list[ParamDef]) -> list[float]:
        vals: list[float] = []
        for p in cols:
            if p.id in id_vals:
                vals.append(id_vals[p.id])
            elif p.expr is not None:
                ctx = _make_scoped_eval_context(doc, p.owner_node or p.scope_node, view, state, id_vals, id_esds, phases)
                try:
                    vals.append(p.expr.eval_float(ctx))
                except ExprEvalError:
                    vals.append(p.initial_value)
            else:
                vals.append(p.initial_value)
        return vals

    for kw, dnode in directives:
        if kw == "out_prm_vals_per_iteration" and not include_per_iteration:
            continue
        if not dnode.args:
            continue
        raw_file = str(dnode.args[0])
        target = _resolve_output_target(doc, raw_file, base_dir)

        prm_filter = dnode.attrs.get("out_prm_vals_filter")
        if prm_filter is None and dnode.parent is not None:
            prm_filter = dnode.parent.attrs.get("out_prm_vals_filter")
        dep_filter = dnode.attrs.get("out_prm_vals_dependents_filter")
        if dep_filter is None and dnode.parent is not None:
            dep_filter = dnode.parent.attrs.get("out_prm_vals_dependents_filter")

        cols = _select_prm_vals_columns(
            doc,
            str(prm_filter) if prm_filter is not None else None,
            str(dep_filter) if dep_filter is not None else None,
        )
        col_names = [p.name for p in cols]
        header = "Cycle Iter Rwp" + ("" if not col_names else " " + " ".join(col_names)) + "\n"
        lines = [header]

        if view.prm_history:
            rows_src = view.prm_history if kw == "out_prm_vals_per_iteration" else [view.prm_history[-1]]
            for entry in rows_src:
                cyc = int(_get_field(entry, "cycle", "Cycle", default=0))
                itr = int(_get_field(entry, "iter", "Iter", default=0))
                rwp = _check_finite(float(_get_field(entry, "r_wp", "Rwp", default=view.r_wp or 0.0)), "out_prm_vals r_wp")
                p_map = _get_field(entry, "params")
                row_vals: list[float] = []
                if isinstance(p_map, Mapping):
                    for p in cols:
                        if p.id in p_map:
                            row_vals.append(_check_finite(float(p_map[p.id]), p.name))
                        elif p.name in p_map:
                            row_vals.append(_check_finite(float(p_map[p.name]), p.name))
                        else:
                            row_vals.append(id_vals.get(p.id, p.initial_value))
                else:
                    row_vals = _eval_selected_vals(cols)
                vals_str = "".join(f" {v:14.6e}" for v in row_vals)
                lines.append(f"{cyc:5d} {itr:6d} {rwp:13.6e}{vals_str}\n")
        else:
            itr = view.iters_run if view.iters_run is not None else 0
            rwp = view.r_wp if view.r_wp is not None else (doc.root.r_wp if doc.root.r_wp is not None else 0.0)
            row_vals = _eval_selected_vals(cols)
            vals_str = "".join(f" {v:14.6e}" for v in row_vals)
            lines.append(f"{0:5d} {itr:6d} {rwp:13.6e}{vals_str}\n")

        try:
            target.write_text("".join(lines), encoding="utf-8")
        except OSError as exc:
            raise OutWriteError(f"Failed to write {target}: {exc}") from exc
        if target not in written:
            written.append(target)

    # out_rwp <file>
    if include_per_iteration or view.rwp_history:
        for node in doc.root.iter_subtree():
            if "out_rwp" in node.attrs:
                raw_rwp_file = str(node.attrs["out_rwp"])
                target = _resolve_output_target(doc, raw_rwp_file, base_dir)
                hist = view.rwp_history if view.rwp_history else [
                    view.r_wp if view.r_wp is not None else (doc.root.r_wp if doc.root.r_wp is not None else 0.0)
                ]
                last_iter = max(0, len(hist) - 1) if view.rwp_history else (view.iters_run or 0)
                rwp_lines = [f"0 1 {last_iter} 1 1 1\n"] + [f"{v:.9g}\n" for v in hist]
                try:
                    target.write_text("".join(rwp_lines), encoding="utf-8")
                except OSError as exc:
                    raise OutWriteError(f"Failed to write {target}: {exc}") from exc
                if target not in written:
                    written.append(target)

    return written


def _build_phase_site_recs(
    doc: InpDocument,
    phase_node: AstNode,
    phase_idx: int | None,
    view: _ResultView,
    state: dict[str, Any],
    id_vals: dict[int, float],
    id_esds: dict[int, float],
    phases: list[AstNode],
) -> dict[str, dict[str, Any]]:
    """Build `site_recs` mapping (`site_name -> dict` with nested `atom_recs`) for `out` blocks."""
    atom_rows = _collect_atom_rows(
        doc,
        phase_node,
        phase_idx,
        view,
        state,
        id_vals,
        id_esds,
        phases,
        adps_only_phase=False,
        mag_only=False,
    )
    site_recs: dict[str, dict[str, Any]] = {}
    for arow in atom_rows:
        sname = str(arow.get("site", ""))
        if not sname:
            continue
        species = str(arow.get("atom", ""))
        # Omit `site` inside atom_rec so `_coerce_str_for_fmt(atom_rec)` renders `atom` species
        atom_rec = {k: v for k, v in arow.items() if k != "site"}
        if sname not in site_recs:
            srec = dict(arow)
            srec["atom_recs"] = {}
            site_recs[sname] = srec
        arecs = site_recs[sname]["atom_recs"]
        arecs.setdefault("atom", atom_rec)
        if species:
            arecs[species] = atom_rec
    return site_recs


def _resolve_active_site_for_out(
    out_node: OutNode,
    parent_scope: AstNode,
    phase_node: AstNode | None,
) -> SiteNode | None:
    """Resolve the active `SiteNode` for an `out` block (either direct parent or preceding sibling)."""
    if isinstance(parent_scope, SiteNode):
        return parent_scope
    if phase_node is None:
        return None
    children = phase_node.children
    idx = -1
    for i, ch in enumerate(children):
        if ch is out_node:
            idx = i
            break
    if idx <= 0:
        return None
    for j in range(idx - 1, -1, -1):
        prev = children[j]
        if isinstance(prev, OutNode):
            continue
        if isinstance(prev, SiteNode):
            # Ensure no phase-level parameter intervened between `site` and `out`
            s_line = prev.source_line
            o_line = out_node.source_line
            if s_line is not None and o_line is not None:
                for p in phase_node.node_params.values():
                    if (
                        p.source_file == out_node.source_file
                        and p.source_line is not None
                        and s_line < p.source_line < o_line
                    ):
                        return None
            return prev
        return None
    return None


def write_custom_outputs(
    doc: InpDocument,
    results: Any = None,
    base_dir: Path | str | None = None,
    *,
    append_out: bool = False,
) -> list[Path]:
    """Execute `out`, `xdd_out`, `phase_out`, `phase_out_X`, `atom_out`, `mag_atom_out`, and `out_prm_vals_*`."""
    view = _ResultView.from_raw(results)
    phases = _phase_nodes(doc)
    xdds = doc.xdds
    md_alias_map = _build_md_alias_map(doc)
    state, id_vals, id_esds = _build_global_state(doc, view, md_alias_map)

    written: list[Path] = []

    out_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, OutNode)]
    for out_node in out_nodes:
        if not out_node.file_path:
            continue
        target = _resolve_output_target(doc, out_node.file_path, base_dir)
        kind = out_node.out_kind
        parent_scope = out_node.parent or doc.root
        rendered_parts: list[str] = []
        lookup_cache: dict[tuple[Any, ...], Any] = {}

        if kind == "out":
            phase_node, phase_idx = _enclosing_phase_and_index(parent_scope, phases)
            overrides: dict[str, Any] = {}
            eval_scope: AstNode = parent_scope
            if phase_node is not None:
                pn = getattr(phase_node, "phase_name", None)
                overrides["phase_name"] = pn if pn is not None else ""
                sg = getattr(phase_node, "space_group", None)
                if sg is not None:
                    overrides["sp_grp_char"] = sg
                else:
                    overrides.setdefault("sp_grp_char", "")
                overrides.setdefault("sp_xyzs_txt", "")
                overrides.setdefault("sp_xyzs_txt_with_id", "")
                overrides.setdefault("cif_bonds_angles", "")
                for mk in (
                    "cell_volume",
                    "volume",
                    "cell_mass",
                    "weight_percent",
                    "corrected_weight_percent",
                    "phase_MAC",
                    "r_bragg",
                ):
                    mv, mesd = _phase_metric_from_results(view, phase_idx, phase_node, mk)
                    if mv is not None:
                        overrides[mk] = mv
                    if mesd is not None:
                        overrides[f"{mk}_esd"] = mesd
                if phase_idx is not None and 0 <= phase_idx < len(view.structures):
                    st = view.structures[phase_idx]
                    for k in (
                        "sp_grp_char",
                        "sp_xyzs_txt",
                        "sp_xyzs_txt_with_id",
                        "cif_bonds_angles",
                        "phase_name",
                        "cell_volume",
                        "cell_mass",
                        "weight_percent",
                        "r_bragg",
                    ):
                        sv = _get_field(st, k)
                        if sv is not None:
                            overrides[k] = sv
                        esd_v = _get_field(st, f"{k}_esd")
                        if esd_v is None:
                            esd_map = _get_field(st, "esds")
                            if isinstance(esd_map, Mapping) and k in esd_map:
                                esd_v = esd_map[k]
                        if esd_v is not None:
                            overrides[f"{k}_esd"] = esd_v

                site_recs = _build_phase_site_recs(
                    doc, phase_node, phase_idx, view, state, id_vals, id_esds, phases
                )
                overrides["site_recs"] = site_recs

                active_site = _resolve_active_site_for_out(out_node, parent_scope, phase_node)
                if active_site is not None:
                    eval_scope = active_site
                    srec = site_recs.get(active_site.site_name)
                    if srec is not None:
                        for sk, sv in srec.items():
                            if sk != "site_recs":
                                overrides[sk] = sv
                    else:
                        overrides["site"] = active_site.site_name
                        for sk in ("x", "y", "z", "beq", "num_posns"):
                            sp = active_site.node_params.get(sk)
                            if sp is not None:
                                overrides[sk] = id_vals.get(sp.id, sp.initial_value)
                                overrides[f"{sk}_esd"] = id_esds.get(sp.id, sp.esd or 0.0)
                        if active_site.occupancies:
                            sp_name, occ_p = active_site.occupancies[0]
                            overrides["atom"] = sp_name
                            overrides["occ"] = id_vals.get(occ_p.id, occ_p.initial_value)
                            overrides["occ_esd"] = id_esds.get(occ_p.id, occ_p.esd or 0.0)

            ctx = _make_scoped_eval_context(
                doc, eval_scope, view, state, id_vals, id_esds, phases, attr_overrides=overrides
            )
            text = _eval_records(doc, out_node.records, ctx, eval_scope, id_esds, overrides, lookup_cache=lookup_cache)
            rendered_parts.append(text)

        elif kind == "xdd_out":
            _, xdd_idx = _enclosing_xdd_and_index(parent_scope, xdds)
            if xdd_idx is None and not xdds and "yobs_eqn" in doc.root.attrs and len(view.patterns) > 0:
                xdd_idx = 0
            if xdd_idx is not None and 0 <= xdd_idx < len(view.patterns):
                pat = view.patterns[xdd_idx]
                raw_x = _get_field(pat, "x")
                xs = list(raw_x) if raw_x is not None else []
                raw_yobs = _get_field(pat, "y_obs", "yobs")
                yobs = list(raw_yobs) if raw_yobs is not None else []
                raw_ycalc = _get_field(pat, "y_calc", "ycalc")
                ycalc = list(raw_ycalc) if raw_ycalc is not None else []
                raw_sigma = _get_field(pat, "sigma", "sigma_yobs")
                sigma = list(raw_sigma) if raw_sigma is not None else []
                raw_bkg = _get_field(pat, "bkg")
                bkg = list(raw_bkg) if raw_bkg is not None else []
                npts = len(xs)
                if npts > 0:
                    x1, x2 = float(xs[0]), float(xs[-1])
                    cbs = {
                        "Yobs_at": lambda xq, _xs=xs, _ys=yobs: _interp_array_at(_xs, _ys, float(xq)),
                        "Ycalc_at": lambda xq, _xs=xs, _ys=ycalc: _interp_array_at(_xs, _ys, float(xq)),
                        "Bkg_at": lambda xq, _xs=xs, _ys=bkg: _interp_array_at(_xs, _ys, float(xq)),
                        "Yobs_Sigma_at": lambda xq, _xs=xs, _ys=sigma: _interp_array_at(_xs, _ys, float(xq)),
                    }
                    ctx = _make_scoped_eval_context(
                        doc, parent_scope, view, state, id_vals, id_esds, phases, callbacks=cbs
                    )
                    if _try_vec_xdd_out(doc, out_node.records, ctx, parent_scope, xs, yobs, ycalc, sigma, x1, x2, rendered_parts, lookup_cache):
                        pass
                    else:
                        for idx in range(npts):
                            xv = float(xs[idx])
                            yov = float(yobs[idx]) if idx < len(yobs) else 0.0
                            ycv = float(ycalc[idx]) if idx < len(ycalc) else 0.0
                            sgv = float(sigma[idx]) if idx < len(sigma) else 0.0
                            ctx.reserved.update({
                                "X": xv,
                                "Xi": float(idx),
                                "X1": x1,
                                "X2": x2,
                                "Yobs": yov,
                                "Ycalc": ycv,
                                "SigmaYobs": sgv,
                            })
                            rendered_parts.append(_eval_records(doc, out_node.records, ctx, parent_scope, id_esds, lookup_cache=lookup_cache))

        elif kind == "phase_out":
            phase_node, phase_idx = _enclosing_phase_and_index(parent_scope, phases)
            refs = _collect_reflections(phase_node, phase_idx, view)
            if refs:
                ctx = _make_scoped_eval_context(doc, parent_scope, view, state, id_vals, id_esds, phases)
                if _try_vec_phase_out(doc, out_node.records, ctx, parent_scope, refs, rendered_parts, lookup_cache):
                    pass
                else:
                    for r in refs:
                        for rk in (
                            "H", "K", "L", "M", "Mobs", "D_spacing", "Th", "Xo", "Lam", "Laue_Lam",
                            "A01", "A11", "B01", "B11",
                            "I_no_scale_pks", "I_after_scale_pks",
                            "Iobs_no_scale_pks", "Iobs_no_scale_pks_err",
                            "Fcalc", "Fobs", "Ycalc", "Yobs", "SigmaYobs",
                        ):
                            ctx.reserved[rk] = float(r.get(rk, 0.0))
                        rendered_parts.append(_eval_records(doc, out_node.records, ctx, parent_scope, id_esds, lookup_cache=lookup_cache))

        elif kind == "phase_out_X":
            phase_node, phase_idx = _enclosing_phase_and_index(parent_scope, phases)
            _, xdd_idx = _enclosing_xdd_and_index(parent_scope, xdds)
            if xdd_idx is None and not xdds and "yobs_eqn" in doc.root.attrs and len(view.patterns) > 0:
                xdd_idx = 0
            if xdd_idx is not None and 0 <= xdd_idx < len(view.patterns):
                pat = view.patterns[xdd_idx]
                raw_x = _get_field(pat, "x")
                xs = list(raw_x) if raw_x is not None else []
                raw_yobs = _get_field(pat, "y_obs", "yobs")
                yobs = list(raw_yobs) if raw_yobs is not None else []
                raw_sigma = _get_field(pat, "sigma", "sigma_yobs")
                sigma = list(raw_sigma) if raw_sigma is not None else []
                pcurves = _get_field(pat, "phase_curves")
                ycalc: list[float] = []
                if isinstance(pcurves, Mapping):
                    p_name = getattr(phase_node, "phase_name", None) if phase_node is not None else None
                    if phase_idx is not None and phase_idx in pcurves and pcurves[phase_idx] is not None:
                        ycalc = list(pcurves[phase_idx])
                    elif p_name and p_name in pcurves and pcurves[p_name] is not None:
                        ycalc = list(pcurves[p_name])
                elif (
                    pcurves is not None
                    and not isinstance(pcurves, (str, bytes))
                    and hasattr(pcurves, "__len__")
                    and hasattr(pcurves, "__getitem__")
                    and phase_idx is not None
                    and 0 <= phase_idx < len(pcurves)
                    and pcurves[phase_idx] is not None
                ):
                    ycalc = list(pcurves[phase_idx])
                if len(xs) > 0:
                    x1, x2 = float(xs[0]), float(xs[-1])
                    ctx = _make_scoped_eval_context(doc, parent_scope, view, state, id_vals, id_esds, phases)
                    if _try_vec_xdd_out(doc, out_node.records, ctx, parent_scope, xs, yobs, ycalc, sigma, x1, x2, rendered_parts, lookup_cache):
                        pass
                    else:
                        for idx in range(len(xs)):
                            ctx.reserved.update({
                                "X": float(xs[idx]),
                                "Xi": float(idx),
                                "X1": x1,
                                "X2": x2,
                                "Yobs": float(yobs[idx]) if idx < len(yobs) else 0.0,
                                "Ycalc": float(ycalc[idx]) if idx < len(ycalc) else 0.0,
                                "SigmaYobs": float(sigma[idx]) if idx < len(sigma) else 0.0,
                            })
                            rendered_parts.append(_eval_records(doc, out_node.records, ctx, parent_scope, id_esds, lookup_cache=lookup_cache))

        elif kind in ("atom_out", "mag_atom_out"):
            phase_node, phase_idx = _enclosing_phase_and_index(parent_scope, phases)
            if phase_node is not None:
                atom_rows = _collect_atom_rows(
                    doc,
                    phase_node,
                    phase_idx,
                    view,
                    state,
                    id_vals,
                    id_esds,
                    phases,
                    adps_only_phase=out_node.adps,
                    mag_only=(kind == "mag_atom_out"),
                )
                if atom_rows:
                    _atom_eval_cache: dict[int, float] = {}
                    _atom_ov: dict[str, Any] = {}
                    _atom_ctx = _make_scoped_eval_context(
                        doc,
                        phase_node,
                        view,
                        state,
                        id_vals,
                        id_esds,
                        phases,
                        attr_overrides=_atom_ov,
                        eval_cache=_atom_eval_cache,
                    )
                    for arow in atom_rows:
                        _atom_ov.clear()
                        _atom_ov.update(arow)
                        _atom_ov["current_atom"] = arow
                        _atom_eval_cache.clear()
                        rendered_parts.append(
                            _eval_records(doc, out_node.records, _atom_ctx, phase_node, id_esds, _atom_ov, lookup_cache=lookup_cache)
                        )

        content = "".join(rendered_parts)
        eff_append = bool(out_node.append or append_out)
        mode = "a" if eff_append else "w"
        if eff_append and not content and target.exists():
            if target not in written:
                written.append(target)
            continue
        try:
            with target.open(mode, encoding="utf-8") as fh:
                fh.write(content)
        except OSError as exc:
            raise OutWriteError(f"Failed to write custom output {target}: {exc}") from exc
        if target not in written:
            written.append(target)

    prm_paths = write_prm_vals(doc, results, base_dir=base_dir, include_per_iteration=False)
    for pp in prm_paths:
        if pp not in written:
            written.append(pp)

    return written
