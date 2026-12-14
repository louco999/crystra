"""Editable, sortable Parameter Grid model/panel and surgical `.inp` line updater."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Callable

from PyQt6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QSortFilterProxyModel,
    Qt,
    pyqtSignal,
)
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QTableView, QVBoxLayout, QWidget

from crystra.gui.param_tree import _DocGuiHelper, get_doc_gui_helper
from crystra.inp.ast_nodes import InpDocument, ParamDef

_STRICTLY_POSITIVE_KEYWORDS: frozenset[str] = frozenset(
    {
        "a",
        "b",
        "c",
        "al",
        "be",
        "ga",
        "lam",
        "la",
        "lo",
        "lh",
        "lg",
        "lo_ref",
        "scale",
        "cs_l",
        "cs_g",
        "strain_l",
        "strain_g",
        "iters",
        "filament_length",
        "sample_length",
        "receiving_slit_length",
        "primary_soller_angle",
        "secondary_soller_angle",
    }
)

_NON_NEGATIVE_KEYWORDS: frozenset[str] = frozenset(
    {
        "occ",
        "beq",
        "u11",
        "u22",
        "u33",
        "fwhm",
        "pv_fwhm",
        "pv_lor",
        "ymin_on_ymax",
    }
)

_NUM_CORE = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_ESD_PART = r"_(?!LIMIT_)(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_LIMIT_PART = r"_LIMIT_(?:MIN|MAX)_[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_OUT_NUM_PAT = rf"{_NUM_CORE}`?(?:{_ESD_PART})?(?:{_LIMIT_PART})?"

_TOKEN_RE = re.compile(
    rf"[A-Za-z_][A-Za-z0-9_$]*|@|!|(?<![A-Za-z0-9_$]){_OUT_NUM_PAT}|[=;,(){{}}\[\]]"
)
_NUMBER_RE = re.compile(rf"^{_OUT_NUM_PAT}$")
_BASE_NUM_RE = re.compile(rf"^{_NUM_CORE}")


def _strip_out_num_suffix(tok: str) -> str:
    """Strip TOPAS `` ` ``, ``_esd``, and ``_LIMIT_*`` suffixes from a numeric token."""
    m = _BASE_NUM_RE.match(tok.strip())
    return m.group(0) if m is not None else tok.strip()


def _is_macro_expanded(
    doc: InpDocument,
    pdef: ParamDef,
    helper: _DocGuiHelper | None = None,
) -> bool:
    if helper is not None:
        return helper.is_macro_expanded(pdef)
    if not doc.line_map:
        return False
    if pdef.value_span is not None:
        exp_line = doc.source_text[: pdef.value_span[0]].count("\n") + 1
        if 1 <= exp_line <= len(doc.line_map):
            return bool(doc.line_map[exp_line - 1].macro_trace)
    if pdef.source_line is not None:
        matched = [
            lm
            for lm in doc.line_map
            if lm.source_line == pdef.source_line
            and (pdef.source_file is None or lm.source_file == pdef.source_file)
        ]
        if matched and all(bool(lm.macro_trace) for lm in matched):
            return True
    return False


def _mask_code_on_line(lines: list[str], target_idx: int) -> str:
    """Return `lines[target_idx]` with comments and quoted strings replaced by spaces."""
    block_depth = 0
    for idx in range(target_idx + 1):
        line = lines[idx]
        n = len(line)
        i = 0
        out = [" "] * n if idx == target_idx else []
        in_line_comment = False
        while i < n:
            if in_line_comment:
                i += 1
                continue
            if block_depth > 0:
                if line[i : i + 2] == "/*":
                    block_depth += 1
                    i += 2
                elif line[i : i + 2] == "*/":
                    block_depth -= 1
                    i += 2
                else:
                    i += 1
                continue
            if line[i : i + 2] == "/*":
                block_depth += 1
                i += 2
                continue
            if line[i] == "'":
                in_line_comment = True
                i += 1
                continue
            if line[i] == '"':
                i += 1
                while i < n and line[i] != '"':
                    i += 1
                if i < n and line[i] == '"':
                    i += 1
                continue
            if idx == target_idx:
                out[i] = line[i]
            i += 1
        if idx == target_idx:
            return "".join(out)
    return ""


@dataclass(frozen=True)
class _ParamLineTokens:
    flag_span: tuple[int, int] | None
    flag_char: str | None
    flag_after_name: bool
    name_span: tuple[int, int] | None
    val_span: tuple[int, int]


def _remove_span_clean(line: str, s: int, e: int) -> str:
    """Remove `line[s:e]` while collapsing any redundant whitespace around the removed token."""
    left_space = (s == 0) or line[s - 1].isspace()
    right_space = (e >= len(line)) or line[e].isspace()
    if s > 0 and line[s - 1].isspace() and e < len(line) and line[e].isspace():
        return line[:s] + line[e + 1 :]
    if s == 0 and e < len(line) and line[e].isspace():
        return line[e + 1 :]
    if left_space or right_space:
        return line[:s] + line[e:]
    return line[:s] + " " + line[e:]


def _locate_param_tokens_on_line(
    masked: str,
    pdef: ParamDef,
    ordinal_on_line: int,
) -> _ParamLineTokens:
    """Locate flag, optional name, and numeric value spans on `masked` line body."""
    tokens = [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(masked)]
    if not tokens:
        raise ValueError("No tokens found on target line.")

    if pdef.keyword.startswith("bkg_"):
        bkg_idx = -1
        for ti, (tok, _, _) in enumerate(tokens):
            if tok == "bkg":
                bkg_idx = ti
                break
        if bkg_idx < 0:
            raise ValueError("Cannot locate 'bkg' keyword on line.")
        entries: list[_ParamLineTokens] = []
        i = bkg_idx + 1
        while i < len(tokens):
            tok, s, e = tokens[i]
            if tok in ("min", "max", "del", "update", "stop_when", "val_on_continue"):
                i += 2
                continue
            f_span: tuple[int, int] | None = None
            f_char: str | None = None
            f_after = False
            n_span: tuple[int, int] | None = None
            if tok in ("@", "!"):
                f_span = (s, e)
                f_char = tok
                i += 1
                if i >= len(tokens):
                    break
                tok, s, e = tokens[i]
            if tok not in ("@", "!", "=") and not _NUMBER_RE.match(tok):
                if i + 1 < len(tokens) and (
                    tokens[i + 1][0] == "@" or _NUMBER_RE.match(tokens[i + 1][0])
                ):
                    if f_char != "@":
                        n_span = (s, e)
                    i += 1
                    if i < len(tokens) and tokens[i][0] == "@" and f_span is None:
                        f_span = (tokens[i][1], tokens[i][2])
                        f_char = "@"
                        f_after = True
                        i += 1
                    if i < len(tokens) and _NUMBER_RE.match(tokens[i][0]):
                        entries.append(
                            _ParamLineTokens(
                                f_span, f_char, f_after, n_span, (tokens[i][1], tokens[i][2])
                            )
                        )
                        i += 1
                        continue
                break
            if _NUMBER_RE.match(tok):
                entries.append(_ParamLineTokens(f_span, f_char, f_after, n_span, (s, e)))
                i += 1
                continue
            break
        if ordinal_on_line >= len(entries):
            raise ValueError("Background coefficient index out of range on line.")
        return entries[ordinal_on_line]

    if pdef.keyword in ("prm", "local", "prm_with_error"):
        seen = 0
        for ti, (tok, _, _) in enumerate(tokens):
            if tok != pdef.keyword:
                continue
            j = ti + 1
            f_span = None
            f_char = None
            f_after = False
            n_span = None
            if j < len(tokens) and tokens[j][0] in ("@", "!"):
                f_char = tokens[j][0]
                f_span = (tokens[j][1], tokens[j][2])
                j += 1
            if pdef.is_auto:
                if f_char != "@":
                    continue
                if seen < ordinal_on_line:
                    seen += 1
                    continue
                if (
                    j < len(tokens)
                    and tokens[j][0] not in ("@", "!", "=")
                    and not _NUMBER_RE.match(tokens[j][0])
                    and j + 1 < len(tokens)
                    and _NUMBER_RE.match(tokens[j + 1][0])
                ):
                    j += 1  # skip ignored name after '@'
                if j < len(tokens) and _NUMBER_RE.match(tokens[j][0]):
                    return _ParamLineTokens(
                        f_span, f_char, False, None, (tokens[j][1], tokens[j][2])
                    )
                break
            if pdef.is_anonymous and j < len(tokens) and _NUMBER_RE.match(tokens[j][0]):
                if seen < ordinal_on_line:
                    seen += 1
                    continue
                return _ParamLineTokens(
                    f_span, f_char, False, None, (tokens[j][1], tokens[j][2])
                )
            if j < len(tokens) and tokens[j][0] == pdef.name:
                if seen < ordinal_on_line:
                    seen += 1
                    continue
                n_span = (tokens[j][1], tokens[j][2])
                j += 1
                if j < len(tokens) and tokens[j][0] in ("@", "!"):
                    f_char = tokens[j][0]
                    f_span = (tokens[j][1], tokens[j][2])
                    f_after = True
                    j += 1
                if j < len(tokens) and _NUMBER_RE.match(tokens[j][0]):
                    return _ParamLineTokens(
                        f_span, f_char, f_after, n_span, (tokens[j][1], tokens[j][2])
                    )
                break
        raise ValueError(f"Cannot locate value token for '{pdef.keyword} {pdef.name}'.")

    seen = 0
    for ti, (tok, _, tok_end) in enumerate(tokens):
        if tok == pdef.keyword:
            if seen < ordinal_on_line:
                seen += 1
                continue
            j = ti + 1
            f_span = None
            f_char = None
            f_after = False
            n_span = None
            if pdef.keyword == "occ":
                k = tok_end
                while k < len(masked) and masked[k].isspace():
                    k += 1
                if k < len(masked) and (masked[k].isalpha() or masked[k] in ("_", "[")):
                    k_end = k
                    while (
                        k_end < len(masked)
                        and not masked[k_end].isspace()
                        and masked[k_end] not in ";,{}()[]"
                    ):
                        k_end += 1
                    if not _NUMBER_RE.match(masked[k:k_end]):
                        while j < len(tokens) and tokens[j][1] < k_end:
                            j += 1  # skip contiguous species symbol (e.g. Si, Na+1, Cl-1, Fe3+)
            if j < len(tokens) and tokens[j][0] in ("@", "!"):
                f_char = tokens[j][0]
                f_span = (tokens[j][1], tokens[j][2])
                j += 1
            if (
                j < len(tokens)
                and tokens[j][0] not in ("@", "!", "=")
                and not _NUMBER_RE.match(tokens[j][0])
                and j + 1 < len(tokens)
                and (tokens[j + 1][0] in ("@", "!") or _NUMBER_RE.match(tokens[j + 1][0]))
            ):
                if not pdef.is_auto and f_char != "@":
                    n_span = (tokens[j][1], tokens[j][2])
                j += 1  # parameter name (or ignored name after '@')
            if j < len(tokens) and tokens[j][0] in ("@", "!"):
                f_char = tokens[j][0]
                f_span = (tokens[j][1], tokens[j][2])
                f_after = True
                j += 1
            if j < len(tokens) and _NUMBER_RE.match(tokens[j][0]):
                return _ParamLineTokens(
                    f_span, f_char, f_after, n_span, (tokens[j][1], tokens[j][2])
                )
            break
    raise ValueError(f"Cannot locate numeric token for '{pdef.keyword}'.")


def apply_param_edit_to_text(
    raw_text: str,
    doc: InpDocument,
    pdef: ParamDef,
    *,
    new_value_str: str | None = None,
    new_refine: str | None = None,
) -> str:
    """Surgically replace one parameter's numeric token and/or refine flag on its raw line."""
    if pdef.source_line is None or pdef.is_equation:
        raise ValueError("Parameter is not directly editable on a source line.")
    if _is_macro_expanded(doc, pdef):
        raise ValueError("Macro-expanded parameters cannot be edited directly.")

    raw_lines = raw_text.splitlines(keepends=True)
    line_idx = pdef.source_line - 1
    if line_idx < 0 or line_idx >= len(raw_lines):
        raise ValueError("Parameter source line out of bounds.")

    full_line = raw_lines[line_idx]
    line_body = full_line.rstrip("\r\n")
    line_ending = full_line[len(line_body) :]

    # Determine ordinal index among same-keyword params on the exact same source line
    ordinal = 0
    for other in doc.params.all_params:
        if other is pdef:
            break
        if other.source_line == pdef.source_line and other.source_file == pdef.source_file:
            if pdef.keyword.startswith("bkg_") and other.keyword.startswith("bkg_"):
                ordinal += 1
            elif other.keyword == pdef.keyword and (
                pdef.keyword not in ("prm", "local", "prm_with_error")
                or other.name == pdef.name
                or (pdef.is_auto and other.is_auto)
            ):
                ordinal += 1

    plain_lines = [ln.rstrip("\r\n") for ln in raw_lines]
    masked = _mask_code_on_line(plain_lines, line_idx)
    loc = _locate_param_tokens_on_line(masked, pdef, ordinal)

    vs, ve = loc.val_span
    old_tok = line_body[vs:ve]
    try:
        old_num = float(_strip_out_num_suffix(old_tok))
    except ValueError as exc:
        raise ValueError(f"Matched non-numeric token {old_tok!r}") from exc
    if abs(old_num - float(pdef.initial_value)) > max(1e-7, 1e-6 * abs(float(pdef.initial_value))):
        raise ValueError(
            f"Matched token {old_tok!r} does not match expected value {pdef.initial_value}."
        )

    edited_line = line_body
    if new_value_str is not None:
        edited_line = edited_line[:vs] + new_value_str + edited_line[ve:]

    if new_refine is not None:
        norm = new_refine.strip().lower()
        is_named_param = (
            (not pdef.is_anonymous)
            and (not pdef.is_auto)
            and (loc.name_span is not None)
        )
        if is_named_param:
            ns, _ne = loc.name_span  # type: ignore[misc]
            if norm in ("!", "bang", "fixed", "none", ""):
                # Named parameters require '!' immediately before the parameter name to be fixed.
                if loc.flag_span is not None and loc.flag_after_name:
                    fs, fe = loc.flag_span
                    edited_line = _remove_span_clean(edited_line, fs, fe)
                    edited_line = edited_line[:ns] + "!" + edited_line[ns:]
                elif loc.flag_span is not None and loc.flag_char == "!":
                    pass
                else:
                    edited_line = edited_line[:ns] + "!" + edited_line[ns:]
            elif norm in ("@", "refine", "refined"):
                # Named parameters are refined without '@'; never emit '@name' (which becomes auto '@_N').
                if loc.flag_span is not None and loc.flag_char == "!":
                    fs, fe = loc.flag_span
                    edited_line = _remove_span_clean(edited_line, fs, fe)
            else:
                raise ValueError(f"Unsupported refine flag: {new_refine!r}")
        else:
            if norm in ("@", "refine", "refined"):
                if loc.flag_span is not None:
                    fs, fe = loc.flag_span
                    edited_line = edited_line[:fs] + "@" + edited_line[fe:]
                else:
                    edited_line = edited_line[:vs] + "@ " + edited_line[vs:]
            elif norm in ("!", "bang"):
                raise ValueError("Anonymous parameters cannot use '!'; use 'fixed' instead.")
            elif norm in ("fixed", "none", ""):
                if loc.flag_span is not None:
                    fs, _fe = loc.flag_span
                    edited_line = _remove_span_clean(edited_line, fs, vs)
            else:
                raise ValueError(f"Unsupported refine flag: {new_refine!r}")

    raw_lines[line_idx] = edited_line + line_ending
    return "".join(raw_lines)


def _eval_attr_bound(
    doc: InpDocument,
    pdef: ParamDef,
    attr_key: str,
    helper: _DocGuiHelper | None = None,
) -> float | None:
    attr = pdef.attrs.get(attr_key)
    if attr is None:
        return None
    try:
        ctx = (
            helper.get_eval_context(pdef)
            if helper is not None
            else doc.make_eval_context(scope_node=pdef.owner_node or pdef.scope_node)
        )
        val = float(attr.expr.eval_float(ctx))
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _display_value(
    doc: InpDocument,
    pdef: ParamDef,
    helper: _DocGuiHelper | None = None,
) -> tuple[str, float]:
    if pdef.is_equation and pdef.expr is not None:
        try:
            ctx = (
                helper.get_eval_context(pdef)
                if helper is not None
                else doc.make_eval_context(scope_node=pdef.owner_node or pdef.scope_node)
            )
            val = float(pdef.expr.eval_float(ctx))
            return f"{val:g}", val
        except Exception:
            val = float(pdef.initial_value)
            if pdef.eq_span is not None:
                s, e = pdef.eq_span
                return doc.source_text[s:e].strip(), val
            return f"{val:g}", val

    val = float(pdef.initial_value)
    if pdef.value_span is not None:
        s, e = pdef.value_span
        tok = doc.source_text[s:e].strip()
        if tok:
            base_tok = _strip_out_num_suffix(tok)
            try:
                if abs(float(base_tok) - val) <= 1e-12:
                    return base_tok, val
            except ValueError:
                pass
    return f"{val}", val


_UNSET = object()


class _ParamRow:
    __slots__ = (
        "pdef",
        "keyword",
        "name",
        "refine_str",
        "esd_val",
        "line_no",
        "editable",
        "_doc",
        "_helper",
        "_value_str",
        "_value_num",
        "_min_val",
        "_max_val",
    )

    def __init__(
        self,
        *,
        pdef: ParamDef,
        keyword: str,
        name: str,
        refine_str: str,
        esd_val: float | None,
        line_no: int | None,
        editable: bool,
        doc: InpDocument,
        helper: _DocGuiHelper,
        value_str: Any = _UNSET,
        value_num: Any = _UNSET,
        min_val: Any = _UNSET,
        max_val: Any = _UNSET,
    ) -> None:
        self.pdef = pdef
        self.keyword = keyword
        self.name = name
        self.refine_str = refine_str
        self.esd_val = esd_val
        self.line_no = line_no
        self.editable = editable
        self._doc = doc
        self._helper = helper
        self._value_str = value_str
        self._value_num = value_num
        self._min_val = min_val
        self._max_val = max_val

    def _ensure_value(self) -> None:
        if self._value_str is _UNSET or self._value_num is _UNSET:
            v_str, v_num = _display_value(self._doc, self.pdef, self._helper)
            self._value_str = v_str
            self._value_num = v_num

    @property
    def value_str(self) -> str:
        self._ensure_value()
        return self._value_str

    @value_str.setter
    def value_str(self, val: str) -> None:
        self._value_str = val

    @property
    def value_num(self) -> float:
        self._ensure_value()
        return self._value_num

    @value_num.setter
    def value_num(self, val: float) -> None:
        self._value_num = val

    @property
    def min_val(self) -> float | None:
        if self._min_val is _UNSET:
            self._min_val = _eval_attr_bound(self._doc, self.pdef, "min", self._helper)
        return self._min_val

    @min_val.setter
    def min_val(self, val: float | None) -> None:
        self._min_val = val

    @property
    def max_val(self) -> float | None:
        if self._max_val is _UNSET:
            self._max_val = _eval_attr_bound(self._doc, self.pdef, "max", self._helper)
        return self._max_val

    @max_val.setter
    def max_val(self, val: float | None) -> None:
        self._max_val = val


class ParameterTableModel(QAbstractTableModel):
    """Flat editable table model over `InpDocument.params.all_params`."""

    COLUMNS: tuple[str, ...] = ("Keyword", "Name", "Value", "Refine", "ESD", "Min", "Max", "Line")

    value_edited = pyqtSignal(object, str)
    refine_edited = pyqtSignal(object, str)
    edit_rejected = pyqtSignal(str)

    def __init__(
        self,
        parent: Any = None,
        *,
        apply_value_fn: Callable[[ParamDef, str], bool] | None = None,
        apply_refine_fn: Callable[[ParamDef, str], bool] | None = None,
    ) -> None:
        super().__init__(parent)
        self._doc: InpDocument | None = None
        self._helper: _DocGuiHelper | None = None
        self._pdefs: list[ParamDef] = []
        self._row_cache: list[_ParamRow | None] = []
        self._apply_value_fn = apply_value_fn
        self._apply_refine_fn = apply_refine_fn

    def set_apply_handlers(
        self,
        apply_value_fn: Callable[[ParamDef, str], bool] | None = None,
        apply_refine_fn: Callable[[ParamDef, str], bool] | None = None,
    ) -> None:
        self._apply_value_fn = apply_value_fn
        self._apply_refine_fn = apply_refine_fn

    def set_document(self, doc: InpDocument | None) -> None:
        self.beginResetModel()
        self._doc = doc
        self._helper = None
        self._pdefs = []
        self._row_cache = []
        if doc is not None:
            helper = get_doc_gui_helper(doc)
            self._helper = helper
            pdefs = [
                pdef
                for pdef in doc.params.all_params
                if not (pdef.keyword == "local" and _is_macro_expanded(doc, pdef, helper))
            ]
            self._pdefs = pdefs
            self._row_cache = [None] * len(pdefs)
        self.endResetModel()

    @property
    def _rows(self) -> list[_ParamRow]:
        return [self._get_row(i) for i in range(len(self._pdefs))]

    def _get_row(self, row_idx: int) -> _ParamRow:
        cached = self._row_cache[row_idx]
        if cached is not None:
            return cached
        pdef = self._pdefs[row_idx]
        doc = self._doc
        helper = self._helper
        assert doc is not None and helper is not None
        macro_exp = _is_macro_expanded(doc, pdef, helper)
        if pdef.is_auto:
            ref_str = "@"
        elif pdef.is_bang_fixed:
            ref_str = "!"
        elif pdef.is_equation:
            ref_str = "eq"
        elif pdef.is_refined:
            ref_str = "refined"
        else:
            ref_str = "fixed"
        editable = (
            (not pdef.is_equation)
            and (pdef.source_line is not None)
            and (pdef.value_span is not None)
            and (not macro_exp)
        )
        row = _ParamRow(
            pdef=pdef,
            keyword=pdef.keyword,
            name=pdef.name,
            refine_str=ref_str,
            esd_val=pdef.esd,
            line_no=pdef.source_line,
            editable=editable,
            doc=doc,
            helper=helper,
        )
        self._row_cache[row_idx] = row
        return row

    def row_param(self, row: int) -> ParamDef | None:
        if 0 <= row < len(self._pdefs):
            return self._pdefs[row]
        return None

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._pdefs)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self.COLUMNS)

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if (
            orientation == Qt.Orientation.Horizontal
            and role == Qt.ItemDataRole.DisplayRole
            and 0 <= section < len(self.COLUMNS)
        ):
            return self.COLUMNS[section]
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        base = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        row = index.row()
        if 0 <= row < len(self._pdefs) and self._get_row(row).editable:
            if index.column() in (2, 3):
                base |= Qt.ItemFlag.ItemIsEditable
        return base

    def data(
        self,
        index: QModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if not index.isValid():
            return None
        row_idx = index.row()
        col = index.column()
        if row_idx < 0 or row_idx >= len(self._pdefs):
            return None
        r = self._get_row(row_idx)

        if role == Qt.ItemDataRole.UserRole:
            if col == 2:
                return r.value_num
            if col == 4:
                return r.esd_val if r.esd_val is not None else float("inf")
            if col == 5:
                return r.min_val if r.min_val is not None else float("-inf")
            if col == 6:
                return r.max_val if r.max_val is not None else float("inf")
            if col == 7:
                return r.line_no if r.line_no is not None else 10**9
            return self.data(index, Qt.ItemDataRole.DisplayRole)

        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            if col == 0:
                return r.keyword
            if col == 1:
                return r.name
            if col == 2:
                return r.value_str
            if col == 3:
                return r.refine_str
            if col == 4:
                return f"{r.esd_val:.6g}" if r.esd_val is not None else ""
            if col == 5:
                return f"{r.min_val:.6g}" if r.min_val is not None else ""
            if col == 6:
                return f"{r.max_val:.6g}" if r.max_val is not None else ""
            if col == 7:
                return str(r.line_no) if r.line_no is not None else ""
        return None

    def _validate_numeric_edit(self, row: _ParamRow, raw_str: str) -> float | None:
        if not raw_str:
            self.edit_rejected.emit(f"Rejected empty value for '{row.keyword}'.")
            return None
        try:
            val = float(raw_str)
        except (ValueError, TypeError):
            self.edit_rejected.emit(f"Rejected non-numeric value {raw_str!r} for '{row.keyword}'.")
            return None
        if not math.isfinite(val):
            self.edit_rejected.emit(f"Rejected non-finite value {raw_str!r} for '{row.keyword}'.")
            return None

        kw_low = row.keyword.lower()
        if kw_low in _STRICTLY_POSITIVE_KEYWORDS and val <= 0.0:
            self.edit_rejected.emit(
                f"Rejected non-positive value {val} for '{row.keyword}' (must be > 0)."
            )
            return None
        if kw_low in _NON_NEGATIVE_KEYWORDS and val < 0.0:
            self.edit_rejected.emit(
                f"Rejected negative value {val} for '{row.keyword}' (must be >= 0)."
            )
            return None
        if row.min_val is not None and val < row.min_val:
            self.edit_rejected.emit(
                f"Rejected value {val} < min ({row.min_val}) for '{row.keyword}'."
            )
            return None
        if row.max_val is not None and val > row.max_val:
            self.edit_rejected.emit(
                f"Rejected value {val} > max ({row.max_val}) for '{row.keyword}'."
            )
            return None
        return val

    def setData(
        self,
        index: QModelIndex,
        value: Any,
        role: int = Qt.ItemDataRole.EditRole,
    ) -> bool:
        if role != Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        row_idx = index.row()
        col = index.column()
        if row_idx < 0 or row_idx >= len(self._pdefs):
            return False
        row = self._get_row(row_idx)
        if not row.editable:
            return False

        if col == 2:
            raw_str = str(value).strip()
            val = self._validate_numeric_edit(row, raw_str)
            if val is None:
                return False
            if self._apply_value_fn is not None:
                if not self._apply_value_fn(row.pdef, raw_str):
                    return False
                if row_idx < len(self._row_cache) and self._row_cache[row_idx] is row:
                    row.value_num = val
                    row.value_str = raw_str
                    row.pdef.initial_value = val
                    self.dataChanged.emit(
                        index, index, [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole]
                    )
                self.value_edited.emit(row.pdef, raw_str)
                return True
            row.value_num = val
            row.value_str = raw_str
            row.pdef.initial_value = val
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole])
            self.value_edited.emit(row.pdef, raw_str)
            return True

        if col == 3:
            raw_flag = str(value).strip().lower()
            if raw_flag in ("@", "refine", "refined"):
                norm_flag = "@"
            elif raw_flag in ("!", "bang"):
                if row.pdef.is_anonymous or row.pdef.is_auto:
                    self.edit_rejected.emit(
                        "Anonymous parameters cannot use '!'; use 'fixed' instead."
                    )
                    return False
                norm_flag = "!"
            elif raw_flag in ("fixed", "none", ""):
                norm_flag = "fixed"
            else:
                self.edit_rejected.emit(f"Invalid refine flag {value!r}; use '@', '!', or 'fixed'.")
                return False
            if self._apply_refine_fn is not None:
                if not self._apply_refine_fn(row.pdef, norm_flag):
                    return False
                if row_idx < len(self._row_cache) and self._row_cache[row_idx] is row:
                    row.refine_str = norm_flag
                    self.dataChanged.emit(
                        index, index, [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole]
                    )
                self.refine_edited.emit(row.pdef, norm_flag)
                return True
            row.refine_str = norm_flag
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole])
            self.refine_edited.emit(row.pdef, norm_flag)
            return True

        return False


class ParameterSortProxyModel(QSortFilterProxyModel):
    """Sort/filter proxy supporting numeric sorting on numeric parameter columns."""

    def lessThan(self, source_left: QModelIndex, source_right: QModelIndex) -> bool:
        col = source_left.column()
        if col in (2, 4, 5, 6, 7):
            lv = self.sourceModel().data(source_left, Qt.ItemDataRole.UserRole)
            rv = self.sourceModel().data(source_right, Qt.ItemDataRole.UserRole)
            if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                return float(lv) < float(rv)
        return super().lessThan(source_left, source_right)


class ParameterGridPanel(QWidget):
    """Filterable, sortable, editable `QTableView` parameter grid panel."""

    value_edited = pyqtSignal(object, str)
    refine_edited = pyqtSignal(object, str)
    edit_rejected = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("param_grid_panel")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter:", self))
        self.filter_edit = QLineEdit(self)
        self.filter_edit.setObjectName("param_grid_filter")
        self.filter_edit.setPlaceholderText("Filter parameters by keyword, name, value...")
        filter_row.addWidget(self.filter_edit)
        layout.addLayout(filter_row)

        self.source_model = ParameterTableModel(self)
        self.proxy_model = ParameterSortProxyModel(self)
        self.proxy_model.setSourceModel(self.source_model)
        self.proxy_model.setDynamicSortFilter(True)
        self.proxy_model.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.proxy_model.setFilterKeyColumn(-1)

        self.table_view = QTableView(self)
        self.table_view.setObjectName("param_grid_view")
        self.table_view.setModel(self.proxy_model)
        self.table_view.setSortingEnabled(True)
        self.table_view.sortByColumn(-1, Qt.SortOrder.AscendingOrder)
        self.table_view.setAlternatingRowColors(True)
        self.table_view.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        layout.addWidget(self.table_view)

        self.filter_edit.textChanged.connect(self.proxy_model.setFilterFixedString)
        self.source_model.value_edited.connect(self.value_edited)
        self.source_model.refine_edited.connect(self.refine_edited)
        self.source_model.edit_rejected.connect(self.edit_rejected)

    def set_apply_handlers(
        self,
        apply_value_fn: Callable[[ParamDef, str], bool] | None = None,
        apply_refine_fn: Callable[[ParamDef, str], bool] | None = None,
    ) -> None:
        self.source_model.set_apply_handlers(apply_value_fn, apply_refine_fn)

    def set_document(self, doc: InpDocument | None) -> None:
        if doc is not None and len(doc.params.all_params) > 1500:
            self.table_view.sortByColumn(-1, Qt.SortOrder.AscendingOrder)
        self.source_model.set_document(doc)
        if self.source_model.rowCount() <= 1000:
            self.table_view.resizeColumnsToContents()
        else:
            for col, width in enumerate((110, 140, 110, 65, 85, 80, 80, 65)):
                self.table_view.setColumnWidth(col, width)


__all__ = [
    "ParameterGridPanel",
    "ParameterSortProxyModel",
    "ParameterTableModel",
    "apply_param_edit_to_text",
]
