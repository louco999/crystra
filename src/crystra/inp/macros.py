"""Macro table, #list arrays, ## token pasting, #m_* directives, and Pass 2 expander."""

from __future__ import annotations

import bisect
import random
import re
from dataclasses import dataclass, field
from typing import Callable

from crystra.inp.pre_expr import (
    PreprocessorError,
    PrmStore,
    eval_pre_expr,
    format_prm_value,
    is_truthy,
    parse_pre_expr,
)

MAX_MACRO_DEPTH = 64

StreamPos = tuple[int, ...]
_MIN_POS: StreamPos = ()
_MAX_POS: StreamPos = (10**18,)

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
_SCAN_RE = re.compile(r'"|[A-Za-z_][A-Za-z0-9_$]*')
_NO_EXPAND_FAST_RE = re.compile(r"[A-Za-z_#]")
_PAREN_COMMA_RE = re.compile(r"[(),]")


@dataclass
class LineMapping:
    """Maps a 1-based line in expanded output back to its original source."""

    source_file: str
    source_line: int
    macro_trace: tuple[str, ...] = ()


@dataclass(frozen=True)
class MacroParam:
    name: str
    wrap: bool = False


@dataclass
class MacroDef:
    name: str
    params: list[MacroParam]
    has_parens: bool
    wrap_body: bool
    body: str
    def_pos: StreamPos
    source_file: str
    source_line: int

    @property
    def arity(self) -> int:
        return len(self.params)


@dataclass
class ListMacroDef:
    name: str
    wrap_result: bool
    extra_params: list[MacroParam]
    cells: list[str]
    def_pos: StreamPos
    source_file: str
    source_line: int

    @property
    def arity(self) -> int:
        return 1 + len(self.extra_params)


# ---------------------------------------------------------------------------
# SegmentedText: preserves exact LineMapping + stream_pos across edits
# ---------------------------------------------------------------------------


class SegmentedText:
    """Immutable string paired with per-span LineMapping and hierarchical stream_pos."""

    __slots__ = ("text", "_starts", "_origins")

    def __init__(
        self,
        text: str,
        starts: list[int],
        origins: list[tuple[LineMapping, StreamPos]],
    ) -> None:
        self.text = text
        self._starts = starts
        self._origins = origins

    @classmethod
    def empty(cls) -> SegmentedText:
        return cls("", [], [])

    @classmethod
    def from_string(
        cls,
        text: str,
        mapping: LineMapping,
        stream_pos: StreamPos = (0,),
    ) -> SegmentedText:
        if not text:
            return cls.empty()
        return cls(text, [0], [(mapping, stream_pos)])

    @classmethod
    def from_source(
        cls,
        text: str,
        source_file: str,
        start_line: int = 1,
        macro_trace: tuple[str, ...] = (),
        stream_pos: StreamPos = (0,),
    ) -> SegmentedText:
        if not text:
            return cls.empty()
        lines = text.split("\n")
        if text.endswith("\n"):
            lines.pop()
        starts: list[int] = []
        origins: list[tuple[LineMapping, StreamPos]] = []
        offset = 0
        for idx, ln in enumerate(lines):
            starts.append(offset)
            origins.append((LineMapping(source_file, start_line + idx, macro_trace), stream_pos))
            offset += len(ln) + 1
        return cls(text, starts, origins)

    @classmethod
    def concat(cls, parts: list[SegmentedText]) -> SegmentedText:
        if len(parts) == 1:
            p0 = parts[0]
            return p0 if p0.text else cls.empty()
        buf: list[str] = []
        starts: list[int] = []
        origins: list[tuple[LineMapping, StreamPos]] = []
        offset = 0
        for part in parts:
            if not part.text:
                continue
            buf.append(part.text)
            n = len(part.text)
            for idx, st in enumerate(part._starts):
                end = part._starts[idx + 1] if idx + 1 < len(part._starts) else n
                orig = part._origins[idx]
                if origins and origins[-1] == orig:
                    pass
                else:
                    starts.append(offset + st)
                    origins.append(orig)
            offset += n
        if not buf:
            return cls.empty()
        return cls("".join(buf), starts, origins)

    def origin_at(self, idx: int) -> tuple[LineMapping, StreamPos]:
        if not self._starts:
            return LineMapping("<unknown>", 1, ()), (0,)
        pos = bisect.bisect_right(self._starts, idx) - 1
        if pos < 0:
            pos = 0
        return self._origins[pos]

    def slice(self, start: int, end: int) -> SegmentedText:
        if start >= end or start >= len(self.text):
            return SegmentedText.empty()
        if start < 0:
            start = 0
        if end > len(self.text):
            end = len(self.text)
        sub = self.text[start:end]
        if len(self._starts) == 1:
            return SegmentedText(sub, [0], [self._origins[0]])
        i0 = max(0, bisect.bisect_right(self._starts, start) - 1)
        i1 = bisect.bisect_left(self._starts, end)
        starts: list[int] = []
        origins: list[tuple[LineMapping, StreamPos]] = []
        for idx in range(i0, i1):
            st = max(self._starts[idx], start) - start
            if st < len(sub):
                orig = self._origins[idx]
                if origins and origins[-1] == orig:
                    continue
                starts.append(st)
                origins.append(orig)
        return SegmentedText(sub, starts, origins)

    def add_macro_trace(self, macro_name: str) -> SegmentedText:
        if not self.text:
            return self
        new_origins = [
            (LineMapping(m.source_file, m.source_line, m.macro_trace + (macro_name,)), sp)
            for m, sp in self._origins
        ]
        return SegmentedText(self.text, list(self._starts), new_origins)

    def strip(self) -> SegmentedText:
        if not self.text:
            return self
        l = 0
        r = len(self.text)
        while l < r and self.text[l].isspace():
            l += 1
        while r > l and self.text[r - 1].isspace():
            r -= 1
        if l == 0 and r == len(self.text):
            return self
        return self.slice(l, r)

    def build_line_map(self) -> list[LineMapping]:
        if not self.text:
            return []
        lines = self.text.split("\n")
        if self.text.endswith("\n"):
            lines.pop()
        result: list[LineMapping] = []
        pos = 0
        n = len(self.text)
        for line in lines:
            line_len = len(line)
            # Find first non-whitespace char on this line for accurate provenance
            non_ws = pos
            end = pos + line_len
            while non_ws < end and self.text[non_ws].isspace():
                non_ws += 1
            pick = non_ws if non_ws < end else pos
            if pick >= n:
                pick = max(0, n - 1)
            mapping, _ = self.origin_at(pick)
            result.append(mapping)
            # Advance past line + '\n' separator
            pos = end + 1
        return result


# ---------------------------------------------------------------------------
# Macro Table (overloading, order-independence within epochs, #delete_macros)
# ---------------------------------------------------------------------------


class MacroTable:
    """Stores macro and #list definitions with hierarchical epoch-based #delete_macros."""

    def __init__(self) -> None:
        self._macros: dict[str, list[MacroDef]] = {}
        self._lists: dict[str, list[ListMacroDef]] = {}
        self._deletions: dict[str, list[StreamPos]] = {}
        self._validation_table: MacroTable | None = None
        self._validated_epochs: set[tuple[str, StreamPos, StreamPos, int]] = set()

    def delete_macros(self, names: list[str], del_pos: StreamPos) -> bool:
        changed = False
        for name in names:
            dels = self._deletions.setdefault(name, [])
            idx = bisect.bisect_left(dels, del_pos)
            if idx < len(dels) and dels[idx] == del_pos:
                continue
            dels.insert(idx, del_pos)
            changed = True
        if changed:
            self._validated_epochs.clear()
        return changed

    def _epoch_bounds(self, name: str, pos: StreamPos) -> tuple[StreamPos, StreamPos]:
        dels = self._deletions.get(name)
        if not dels:
            return _MIN_POS, _MAX_POS
        idx = bisect.bisect_right(dels, pos)
        last_del = dels[idx - 1] if idx > 0 else _MIN_POS
        next_del = dels[idx] if idx < len(dels) else _MAX_POS
        return last_del, next_del

    @staticmethod
    def _validate_epoch_entries(
        entries: list[tuple[StreamPos, int, MacroDef | ListMacroDef]],
    ) -> None:
        entries.sort(key=lambda item: (item[0], item[1]))
        seen_macros: list[MacroDef] = []
        seen_lists: list[ListMacroDef] = []
        for _, kind, obj in entries:
            if kind == 0:
                mdef = obj
                assert isinstance(mdef, MacroDef)
                if not mdef.has_parens:
                    if any(m.has_parens for m in seen_macros) or seen_lists:
                        raise PreprocessorError(
                            f"A macro defined with arguments cannot be redefined without arguments: {mdef.name}",
                            mdef.source_file,
                            mdef.source_line,
                        )
                    if seen_macros:
                        raise PreprocessorError(
                            f"Macro already defined: {mdef.name}",
                            mdef.source_file,
                            mdef.source_line,
                        )
                else:
                    if any(not m.has_parens for m in seen_macros):
                        raise PreprocessorError(
                            f"A macro defined without arguments cannot be redefined with arguments: {mdef.name}",
                            mdef.source_file,
                            mdef.source_line,
                        )
                    eff_arity = 1 if (mdef.has_parens and mdef.arity == 0) else mdef.arity
                    if any(
                        (1 if (m.has_parens and m.arity == 0) else m.arity) == eff_arity
                        for m in seen_macros
                    ) or any(l.arity == eff_arity for l in seen_lists):
                        raise PreprocessorError(
                            f"Macro already defined: {mdef.name}",
                            mdef.source_file,
                            mdef.source_line,
                        )
                seen_macros.append(mdef)
            else:
                ldef = obj
                assert isinstance(ldef, ListMacroDef)
                if any(not m.has_parens for m in seen_macros):
                    raise PreprocessorError(
                        f"A macro defined without arguments cannot be redefined with arguments: {ldef.name}",
                        ldef.source_file,
                        ldef.source_line,
                    )
                if any(
                    (1 if (m.has_parens and m.arity == 0) else m.arity) == ldef.arity
                    for m in seen_macros
                ) or any(l.arity == ldef.arity for l in seen_lists):
                    raise PreprocessorError(
                        f"#list macro already defined: {ldef.name}",
                        ldef.source_file,
                        ldef.source_line,
                    )
                seen_lists.append(ldef)

    def define_macro(self, mdef: MacroDef) -> bool:
        lst = self._macros.setdefault(mdef.name, [])
        for existing in lst:
            if existing.def_pos == mdef.def_pos:
                return False
        bisect.insort(lst, mdef, key=lambda m: m.def_pos)
        self._validated_epochs.clear()
        return True

    def define_list(self, ldef: ListMacroDef) -> bool:
        lst = self._lists.setdefault(ldef.name, [])
        for existing in lst:
            if existing.def_pos == ldef.def_pos:
                return False
        bisect.insort(lst, ldef, key=lambda l: l.def_pos)
        self._validated_epochs.clear()
        return True

    def merge_from(self, other: MacroTable) -> None:
        for name, dels in other._deletions.items():
            for dp in dels:
                self.delete_macros([name], dp)
        for mlist in other._macros.values():
            for m in mlist:
                self.define_macro(m)
        for llist in other._lists.values():
            for l in llist:
                self.define_list(l)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MacroTable):
            return NotImplemented
        return (
            self._macros == other._macros
            and self._lists == other._lists
            and self._deletions == other._deletions
        )

    def validate_definitions(self) -> None:
        """Reject duplicate or arity-conflicting definitions that lack an intervening #delete_macros."""
        names = set(self._macros.keys()) | set(self._lists.keys())
        for name in names:
            dels = self._deletions.get(name, [])
            macros = self._macros.get(name, [])
            lists = self._lists.get(name, [])
            if len(macros) + len(lists) <= 1:
                continue
            epochs: dict[int, list[tuple[StreamPos, int, MacroDef | ListMacroDef]]] = {}
            for m in macros:
                ep = bisect.bisect_right(dels, m.def_pos)
                epochs.setdefault(ep, []).append((m.def_pos, 0, m))
            for l in lists:
                ep = bisect.bisect_right(dels, l.def_pos)
                epochs.setdefault(ep, []).append((l.def_pos, 1, l))
            for entries in epochs.values():
                if len(entries) > 1:
                    self._validate_epoch_entries(entries)

    def lookup(self, name: str, call_pos: StreamPos) -> tuple[list[MacroDef], list[ListMacroDef]]:
        last_del, next_del = self._epoch_bounds(name, call_pos)
        ms = [m for m in self._macros.get(name, []) if last_del < m.def_pos < next_del]
        ls = [l for l in self._lists.get(name, []) if last_del < l.def_pos < next_del]
        vtable = self._validation_table if self._validation_table is not None else self
        if vtable is self:
            v_ms, v_ls = ms, ls
            v_last, v_next = last_del, next_del
        else:
            v_last, v_next = vtable._epoch_bounds(name, call_pos)
            v_ms = [m for m in vtable._macros.get(name, []) if v_last < m.def_pos < v_next]
            v_ls = [l for l in vtable._lists.get(name, []) if v_last < l.def_pos < v_next]
        if len(v_ms) + len(v_ls) > 1:
            before_entries: list[tuple[StreamPos, int, MacroDef | ListMacroDef]] = [
                (m.def_pos, 0, m) for m in v_ms if m.def_pos <= call_pos
            ] + [(l.def_pos, 1, l) for l in v_ls if l.def_pos <= call_pos]
            n_before = len(before_entries)
            if n_before > 1:
                v_key = (name, v_last, v_next, n_before)
                if v_key not in vtable._validated_epochs:
                    self._validate_epoch_entries(before_entries)
                    vtable._validated_epochs.add(v_key)
        return ms, ls

    def all_defined_names(self) -> set[str]:
        names = set(self._macros.keys()) | set(self._lists.keys())
        # Filter out names whose latest epoch has no definitions
        active: set[str] = set()
        for name in names:
            dels = self._deletions.get(name, [])
            last_del = dels[-1] if dels else _MIN_POS
            if any(m.def_pos > last_del for m in self._macros.get(name, [])) or any(
                l.def_pos > last_del for l in self._lists.get(name, [])
            ):
                active.add(name)
        return active

    def clone(self) -> MacroTable:
        copy = MacroTable()
        copy._macros = {k: list(v) for k, v in self._macros.items()}
        copy._lists = {k: list(v) for k, v in self._lists.items()}
        copy._deletions = {k: list(v) for k, v in self._deletions.items()}
        return copy


# ---------------------------------------------------------------------------
# #m_ifarg Predicates & String Utilities
# ---------------------------------------------------------------------------

_MEQN_CHARS = frozenset("+-*/^(=;")


def is_m_one_word(arg: str) -> bool:
    return not any(ch.isspace() for ch in arg.strip())


def is_m_eqn(arg: str) -> bool:
    trimmed = arg.rstrip(" ")
    if " " in trimmed:
        return True
    return any(ch in _MEQN_CHARS for ch in trimmed)


def is_m_code(arg: str) -> bool:
    if not arg or is_m_eqn(arg):
        return False
    return arg[0].isalpha() or arg[0] == "!"


def is_m_code_refine(arg: str) -> bool:
    if not arg or is_m_eqn(arg):
        return False
    return arg[0].isalpha()


def find_same_line_quote_end(text: str, open_quote_idx: int) -> int | None:
    """Return index of closing '\"' on the same line, or None if unpaired (e.g. Double_Quote)."""
    j = open_quote_idx + 1
    n = len(text)
    while j < n and text[j] != "\n":
        if text[j] == '"':
            return j
        j += 1
    return None


def apply_token_pasting(seg: SegmentedText) -> SegmentedText:
    """Resolve ``##`` token pasting in a SegmentedText while preserving provenance."""
    text = seg.text
    if "##" not in text:
        return seg
    parts: list[SegmentedText] = []
    n = len(text)
    last_emit = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch == '"':
            end_q = find_same_line_quote_end(text, i)
            if end_q is not None:
                # Check for `"left"##"right"` immediately after this closing quote
                if end_q + 2 < n and text[end_q + 1 : end_q + 3] == "##":
                    if end_q + 3 < n and text[end_q + 3] == '"':
                        right_end = find_same_line_quote_end(text, end_q + 3)
                        if right_end is not None:
                            # Merge `"left"##"right"` -> `"leftright"`
                            parts.append(seg.slice(last_emit, end_q))
                            last_emit = end_q + 4
                            i = end_q + 4
                            continue
                i = end_q + 1
                continue
        if text[i : i + 2] == "##":
            parts.append(seg.slice(last_emit, i))
            i += 2
            last_emit = i
            continue
        i += 1
    if last_emit == 0:
        return seg
    if last_emit < n:
        parts.append(seg.slice(last_emit, n))
    return SegmentedText.concat(parts)


# ---------------------------------------------------------------------------
# Macro Expander Runtime Interface
# ---------------------------------------------------------------------------


@dataclass
class ExpanderCallbacks:
    """Pass-1 / state callbacks needed when expanding directives inside macro bodies."""

    defines: dict[str, str]
    global_prms: PrmStore
    macros: MacroTable
    rng: random.Random
    inp_stem: str
    run_number: int
    file_can_open: Callable[[str, str], bool]
    include_handler: Callable[[str, str, int, tuple[str, ...], StreamPos], SegmentedText]
    alloc_unique: Callable[[], str]
    alloc_child_pos: Callable[[StreamPos], StreamPos]
    defer_arity_errors: bool = False
    deferred_arity_error: PreprocessorError | None = None


def _read_ident(text: str, idx: int) -> tuple[str, int]:
    m = _IDENT_RE.match(text, idx)
    if not m:
        return "", idx
    return m.group(0), m.end()


def _skip_hspace(text: str, idx: int) -> int:
    n = len(text)
    while idx < n and text[idx] in (" ", "\t"):
        idx += 1
    return idx


def _skip_ws(text: str, idx: int) -> int:
    n = len(text)
    while idx < n and text[idx].isspace():
        idx += 1
    return idx


def _match_directive(text: str, idx: int, kw: str) -> bool:
    if not text.startswith(kw, idx):
        return False
    end = idx + len(kw)
    if end < len(text) and (text[end].isalnum() or text[end] in ("_", "$")):
        return False
    return True


def _extract_if_condition(
    text: str,
    idx: int,
    source_file: str,
    source_line: int,
) -> tuple[str, int]:
    """Extract condition expression after #if/#elseif/#m_if/#m_elseif."""
    n = len(text)
    p = _skip_hspace(text, idx)
    had_eq = False
    if p < n and text[p] == "=":
        had_eq = True
        p += 1
        p = _skip_hspace(text, p)

    if not had_eq and p < n and text[p] == "(":
        depth = 0
        q = p
        while q < n:
            c = text[q]
            if c == '"':
                qe = find_same_line_quote_end(text, q)
                if qe is not None:
                    q = qe + 1
                    continue
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    q += 1
                    break
            q += 1
        if depth != 0:
            raise PreprocessorError("Unclosed '(' in #if condition", source_file, source_line)
        after = _skip_hspace(text, q)
        if after < n and text[after] == ";":
            return text[p:after], after + 1
        if after < n and (
            text[after : after + 2] in ("==", "!=", "<=", ">=")
            or text[after] in "+-*/^<>"
        ):
            p_scan = after
        else:
            return text[p:q], q
    else:
        p_scan = p

    depth = 0
    while p_scan < n:
        c = text[p_scan]
        if c == '"':
            qe = find_same_line_quote_end(text, p_scan)
            if qe is not None:
                p_scan = qe + 1
                continue
        elif c == "(":
            depth += 1
        elif c == ")":
            if depth > 0:
                depth -= 1
        elif c == ";" and depth == 0:
            return text[p:p_scan], p_scan + 1
        p_scan += 1

    raise PreprocessorError("Missing ';' in #if / #m_if condition", source_file, source_line)


def _extract_paren_args(
    seg: SegmentedText,
    open_paren_idx: int,
    source_file: str,
    source_line: int,
) -> tuple[list[SegmentedText], int]:
    """Parse balanced `(...)` call arguments starting at open_paren_idx.

    Per TOPAS semantics, only `(...)` protects commas (NOT `"..."` or `{...}`),
    leading whitespace of each argument is trimmed, trailing whitespace is kept.
    """
    text = seg.text
    depth = 1
    i = open_paren_idx + 1
    arg_start = i
    args: list[SegmentedText] = []
    while True:
        m = _PAREN_COMMA_RE.search(text, i)
        if m is None:
            break
        hit = m.start()
        ch = m.group(0)
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                l = arg_start
                while l < hit and text[l].isspace():
                    l += 1
                args.append(seg.slice(l, hit))
                return args, hit + 1
        elif depth == 1:
            l = arg_start
            while l < hit and text[l].isspace():
                l += 1
            args.append(seg.slice(l, hit))
            arg_start = hit + 1
        i = hit + 1
    raise PreprocessorError("Unclosed '(' in macro call", source_file, source_line)


def _read_include_target(
    text: str,
    idx: int,
    source_file: str,
    source_line: int,
) -> tuple[str, int]:
    """Read ONLY the single filename / macro-expr token after #include."""
    n = len(text)
    p = _skip_hspace(text, idx)
    if p >= n or text[p] == "\n":
        raise PreprocessorError("Missing filename after #include", source_file, source_line)
    start = p
    if text[p] == '"':
        qe = find_same_line_quote_end(text, p)
        if qe is None:
            raise PreprocessorError("Unterminated string after #include", source_file, source_line)
        p = qe + 1
        # Continue if immediately chained with `##` (e.g. `"dir/"##name` or `"dir/"##Pick(1, 2)##"/a.inc"`)
        while text[p : p + 2] == "##":
            p += 2
            if p < n and text[p] == '"':
                qe2 = find_same_line_quote_end(text, p)
                if qe2 is None:
                    break
                p = qe2 + 1
            else:
                while p < n:
                    ch = text[p]
                    if ch.isspace() or ch in ";{},":
                        break
                    if text[p : p + 2] == "##":
                        break
                    if ch == '"':
                        qe2 = find_same_line_quote_end(text, p)
                        if qe2 is not None:
                            p = qe2 + 1
                            continue
                    if ch == "(":
                        depth = 1
                        p += 1
                        while p < n and depth > 0:
                            if text[p] == '"':
                                qe2 = find_same_line_quote_end(text, p)
                                if qe2 is not None:
                                    p = qe2 + 1
                                    continue
                            elif text[p] == "(":
                                depth += 1
                            elif text[p] == ")":
                                depth -= 1
                            p += 1
                        continue
                    p += 1
        return text[start:p], p

    # Unquoted token: stops at whitespace, ;, }, {, , — unless identifier followed by `(` or quoted piece
    while p < n:
        ch = text[p]
        if ch.isspace() or ch in ";{},":
            break
        if ch == '"':
            qe = find_same_line_quote_end(text, p)
            if qe is not None:
                p = qe + 1
                continue
        if ch == "(":
            depth = 1
            p += 1
            while p < n and depth > 0:
                if text[p] == '"':
                    qe = find_same_line_quote_end(text, p)
                    if qe is not None:
                        p = qe + 1
                        continue
                elif text[p] == "(":
                    depth += 1
                elif text[p] == ")":
                    depth -= 1
                p += 1
            continue
        p += 1
    return text[start:p], p


def _normalize_include_target(raw: str) -> str:
    s = raw.strip().replace('"', "")
    return s.replace("\\", "/")


def _expand_inline_str(
    text: str,
    mapping: LineMapping,
    stream_pos: StreamPos,
    cb: ExpanderCallbacks,
    depth: int,
) -> str:
    seg = SegmentedText.from_string(text, mapping, stream_pos)
    out = expand_segmented(seg, cb, depth=depth)
    out = apply_token_pasting(out)
    return out.text


def _read_prm_rhs(
    text: str,
    idx: int,
    source_file: str,
    source_line: int,
) -> tuple[str, int]:
    """Read RHS of #prm / #m_prm (either `= expr;` or single value token)."""
    n = len(text)
    p = _skip_hspace(text, idx)
    if p < n and text[p] == "=":
        p += 1
        start = p
        depth = 0
        while p < n:
            ch = text[p]
            if ch == '"':
                qe = find_same_line_quote_end(text, p)
                if qe is not None:
                    p = qe + 1
                    continue
            elif ch == "(":
                depth += 1
            elif ch == ")":
                if depth > 0:
                    depth -= 1
            elif ch == ";" and depth == 0:
                return text[start:p], p + 1
            p += 1
        raise PreprocessorError("Missing ';' in #prm / #m_prm definition", source_file, source_line)

    # Space-separated value form: `#prm name val`
    if p >= n or text[p] == "\n":
        raise PreprocessorError("Missing value in #prm / #m_prm definition", source_file, source_line)
    start = p
    if text[p] == '"':
        qe = find_same_line_quote_end(text, p)
        if qe is None:
            raise PreprocessorError("Unterminated string in #prm", source_file, source_line)
        return text[start : qe + 1], qe + 1
    while p < n and not text[p].isspace() and text[p] != ";":
        p += 1
    return text[start:p], p


def _read_pasted_ident(text: str, idx: int) -> tuple[str, int]:
    """Read an identifier that may contain `##` segments (e.g. `c##_next`)."""
    n = len(text)
    p = _skip_hspace(text, idx)
    start = p
    while p < n:
        if text[p : p + 2] == "##":
            p += 2
            continue
        if text[p].isalnum() or text[p] in ("_", "$"):
            p += 1
            continue
        break
    return text[start:p], p


def _parts_have_line_tokens(parts: list[SegmentedText]) -> bool:
    """Return True if any non-whitespace character was emitted on the current line."""
    for seg in reversed(parts):
        t = seg.text
        nl = t.rfind("\n")
        tail = t[nl + 1 :] if nl != -1 else t
        if any(not ch.isspace() for ch in tail):
            return True
        if nl != -1:
            return False
    return False


def _has_topas_tokens_after_unique(
    body: str,
    start: int,
    line_end: int,
    source_file: str,
    source_line: int,
) -> bool:
    """Return True if non-directive TOPAS tokens appear after #m_unique on the same line."""
    k = start
    while k < line_end:
        while k < line_end and body[k].isspace():
            k += 1
        if k >= line_end:
            return False
        if body[k] != "#" or body[k : k + 2] == "##":
            return True
        if (
            _match_directive(body, k, "#m_else")
            or _match_directive(body, k, "#m_elseif")
            or _match_directive(body, k, "#else")
            or _match_directive(body, k, "#elseif")
        ):
            return False
        if _match_directive(body, k, "#m_endif"):
            k += len("#m_endif")
            continue
        if _match_directive(body, k, "#endif"):
            k += len("#endif")
            continue
        if _match_directive(body, k, "#seed"):
            k += len("#seed")
            continue
        if _match_directive(body, k, "#m_argu"):
            _, k = _read_ident(body, _skip_hspace(body, k + len("#m_argu")))
            continue
        if _match_directive(body, k, "#m_unique_not_refine"):
            _, k = _read_ident(body, _skip_hspace(body, k + len("#m_unique_not_refine")))
            continue
        if _match_directive(body, k, "#m_first_word"):
            _, k = _read_ident(body, _skip_hspace(body, k + len("#m_first_word")))
            continue
        if _match_directive(body, k, "#m_unique"):
            q = _skip_hspace(body, k + len("#m_unique"))
            if q < line_end and body[q] == "!":
                q += 1
            _, k = _read_ident(body, q)
            continue
        if _match_directive(body, k, "#define") or _match_directive(body, k, "#undef"):
            kw_len = len("#define") if _match_directive(body, k, "#define") else len("#undef")
            _, k = _read_ident(body, _skip_hspace(body, k + kw_len))
            continue
        if _match_directive(body, k, "#ifdef") or _match_directive(body, k, "#ifndef"):
            kw_len = len("#ifdef") if _match_directive(body, k, "#ifdef") else len("#ifndef")
            q = _skip_hspace(body, k + kw_len)
            if q < line_end and body[q] == "!":
                q = _skip_hspace(body, q + 1)
            _, k = _read_ident(body, q)
            continue
        if _match_directive(body, k, "#m_ifarg"):
            q = _skip_hspace(body, k + len("#m_ifarg"))
            _, q = _read_ident(body, q)
            q_after = _skip_hspace(body, q)
            if q_after < line_end and body[q_after] == '"':
                qe = find_same_line_quote_end(body, q_after)
                k = (qe + 1) if qe is not None else line_end
            else:
                matched_pred = False
                for pred in ("#m_code_refine", "#m_code", "#m_eqn", "#m_one_word"):
                    if _match_directive(body, q_after, pred):
                        k = q_after + len(pred)
                        matched_pred = True
                        break
                if not matched_pred:
                    k = q
            continue
        if _match_directive(body, k, "#m_if") or _match_directive(body, k, "#if"):
            kw_len = len("#m_if") if _match_directive(body, k, "#m_if") else len("#if")
            try:
                _, k = _extract_if_condition(body, k + kw_len, source_file, source_line)
            except PreprocessorError:
                return False
            continue
        if _match_directive(body, k, "#m_prm") or _match_directive(body, k, "#prm"):
            kw_len = len("#m_prm") if _match_directive(body, k, "#m_prm") else len("#prm")
            _, q = _read_pasted_ident(body, k + kw_len)
            try:
                _, k = _read_prm_rhs(body, q, source_file, source_line)
            except PreprocessorError:
                return False
            continue
        return True
    return False


def _expand_macro_body(
    mdef: MacroDef,
    exp_args: list[str],
    call_mapping: LineMapping,
    call_pos: StreamPos,
    cb: ExpanderCallbacks,
    depth: int,
) -> SegmentedText:
    """Process `#m_*` and `#*` directives, parameter substitution, `##`, and recursion."""
    arg_vals: dict[str, str] = {p.name: val for p, val in zip(mdef.params, exp_args)}
    param_wrap: dict[str, bool] = {p.name: p.wrap for p in mdef.params}
    unique_vars: dict[str, str] = {}
    local_prms = PrmStore()
    next_trace = call_mapping.macro_trace + (mdef.name,)
    body_mapping = LineMapping(call_mapping.source_file, call_mapping.source_line, next_trace)
    cur_body_pos: StreamPos = call_pos

    body = mdef.body
    n = len(body)
    parts: list[SegmentedText] = []
    str_buf: list[str] = []
    # Stack of (tag: "if" | "m_if", parent_active, any_taken, currently_active, in_else, start_line)
    cond_stack: list[list[object]] = []

    def is_active() -> bool:
        return not cond_stack or bool(cond_stack[-1][3])

    def _flush_buf() -> None:
        if str_buf:
            parts.append(SegmentedText.from_string("".join(str_buf), body_mapping, cur_body_pos))
            str_buf.clear()

    def subst_params_and_uniques(raw: str) -> str:
        """Substitute macro args and #m_unique names outside string literals."""
        if not arg_vals and not unique_vars:
            return raw
        out_buf: list[str] = []
        last = 0
        ln = len(raw)
        k = 0
        while k < ln:
            m = _SCAN_RE.search(raw, k)
            if m is None:
                break
            pos = m.start()
            tok = m.group(0)
            if tok == '"':
                qe = find_same_line_quote_end(raw, pos)
                if qe is not None:
                    k = qe + 1
                    continue
                k = pos + 1
                continue
            k_end = m.end()
            preceded_by_paste = pos >= 2 and raw[pos - 2 : pos] == "##"
            preceded_by_ident_or_digit = (
                pos > 0
                and (raw[pos - 1].isalnum() or raw[pos - 1] in ("_", "$"))
                and not preceded_by_paste
            )
            if not preceded_by_ident_or_digit:
                if tok in unique_vars:
                    out_buf.append(raw[last:pos])
                    out_buf.append(unique_vars[tok])
                    last = k_end
                elif tok in arg_vals:
                    out_buf.append(raw[last:pos])
                    val = arg_vals[tok]
                    out_buf.append(f"({val})" if param_wrap[tok] else val)
                    last = k_end
            k = k_end
        if last == 0:
            return raw
        if last < ln:
            out_buf.append(raw[last:])
        return "".join(out_buf)

    if "#" not in body:
        sub_body = body if (not unique_vars and not arg_vals) else subst_params_and_uniques(body)
        expanded = expand_segmented(
            SegmentedText.from_string(sub_body, body_mapping, cur_body_pos),
            cb,
            depth=depth + 1,
        ).strip()
        if mdef.wrap_body:
            expanded = SegmentedText.concat([
                SegmentedText.from_string("(", body_mapping, call_pos),
                expanded,
                SegmentedText.from_string(")", body_mapping, cur_body_pos),
            ])
        return expanded

    def eval_cond_in_body(cond_raw: str, store: PrmStore) -> bool:
        sub = subst_params_and_uniques(cond_raw)
        # Expand #out / #m_out inside condition
        sub = _expand_out_directives_in_str(sub, local_prms, cb, body_mapping, cur_body_pos, depth)
        exp = _expand_inline_str(sub, body_mapping, cur_body_pos, cb, depth + 1)
        val = eval_pre_expr(exp, store, cb.rng, mdef.source_file, mdef.source_line)
        return is_truthy(val)

    i = 0
    while i < n:
        ch = body[i]

        # Skip same-line quoted strings verbatim when active or inactive
        if ch == '"':
            qe = find_same_line_quote_end(body, i)
            if qe is not None:
                if not cond_stack or cond_stack[-1][3]:
                    str_buf.append(body[i : qe + 1])
                i = qe + 1
                continue

        if ch == "#":
            # Skip ## pasting marker (handled after parameter substitution)
            if body[i : i + 2] == "##":
                if not cond_stack or cond_stack[-1][3]:
                    str_buf.append("##")
                i += 2
                continue

            # Conditional directives (tracked even in skipped branches)
            m_dir = _IDENT_RE.match(body, i + 1)
            kw = m_dir.group(0) if m_dir is not None else ""
            if kw and m_dir is not None and m_dir.end() < n and body[m_dir.end()].isalnum():
                kw = ""

            if kw == "m_ifarg":
                if not is_active():
                    cond_stack.append(["m_if", False, True, False, False, mdef.source_line])
                    i += 8
                    continue
                p = _skip_hspace(body, i + 8)
                arg_name, p = _read_ident(body, p)
                if arg_name not in arg_vals:
                    raise PreprocessorError(
                        f"Unknown argument {arg_name!r} in #m_ifarg of macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                val = arg_vals[arg_name]
                p_after = _skip_hspace(body, p)
                cond = False
                if p_after < n and body[p_after] == '"':
                    qe = find_same_line_quote_end(body, p_after)
                    if qe is None:
                        raise PreprocessorError(
                            f"Unterminated string in #m_ifarg of {mdef.name}",
                            mdef.source_file,
                            mdef.source_line,
                        )
                    expected = body[p_after + 1 : qe]
                    cond = val == expected
                    p = qe + 1
                elif _match_directive(body, p_after, "#m_code_refine"):
                    cond = is_m_code_refine(val)
                    p = p_after + len("#m_code_refine")
                elif _match_directive(body, p_after, "#m_code"):
                    cond = is_m_code(val)
                    p = p_after + len("#m_code")
                elif _match_directive(body, p_after, "#m_eqn"):
                    cond = is_m_eqn(val)
                    p = p_after + len("#m_eqn")
                elif _match_directive(body, p_after, "#m_one_word"):
                    cond = is_m_one_word(val)
                    p = p_after + len("#m_one_word")
                else:
                    # 1-arg form: `#m_ifarg arg` -> true iff non-empty
                    cond = bool(val.strip())
                cond_stack.append(["m_if", True, cond, cond, False, mdef.source_line])
                i = _skip_hspace(body, p)
                continue

            if kw == "m_if":
                if not is_active():
                    cond_stack.append(["m_if", False, True, False, False, mdef.source_line])
                    i += 5
                    continue
                cond_raw, i = _extract_if_condition(body, i + 5, mdef.source_file, mdef.source_line)
                cond = eval_cond_in_body(cond_raw, local_prms)
                cond_stack.append(["m_if", True, cond, cond, False, mdef.source_line])
                i = _skip_hspace(body, i)
                continue

            if kw == "m_elseif":
                if not cond_stack or cond_stack[-1][0] != "m_if":
                    raise PreprocessorError(
                        f"Unexpected #m_elseif in macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                frame = cond_stack[-1]
                if frame[4]:
                    raise PreprocessorError(
                        f"Unexpected #m_elseif after #m_else in macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                if not frame[1] or frame[2]:
                    # parent inactive or already took an earlier branch
                    if frame[1]:
                        # still need to consume condition syntax cleanly
                        _, i = _extract_if_condition(body, i + 9, mdef.source_file, mdef.source_line)
                    else:
                        i += 9
                    frame[3] = False
                    continue
                cond_raw, i = _extract_if_condition(body, i + 9, mdef.source_file, mdef.source_line)
                cond = eval_cond_in_body(cond_raw, local_prms)
                frame[2] = cond
                frame[3] = cond
                i = _skip_hspace(body, i)
                continue

            if kw == "m_else":
                if not cond_stack or cond_stack[-1][0] != "m_if":
                    raise PreprocessorError(
                        f"Unexpected #m_else in macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                frame = cond_stack[-1]
                if frame[4]:
                    raise PreprocessorError(
                        f"Duplicate #m_else in macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                if frame[1] and not frame[2]:
                    frame[2] = True
                    frame[3] = True
                else:
                    frame[3] = False
                frame[4] = True
                i = _skip_hspace(body, i + 7)
                continue

            if kw == "m_endif":
                if not cond_stack or cond_stack[-1][0] != "m_if":
                    raise PreprocessorError(
                        f"Unexpected #m_endif in macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                cond_stack.pop()
                i = _skip_hspace(body, i + 8)
                continue

            if kw in ("ifdef", "ifndef"):
                is_ndef = kw == "ifndef"
                kw_len = 7 if is_ndef else 6
                if not is_active():
                    cond_stack.append(["if", False, True, False, False, mdef.source_line])
                    i += kw_len
                    continue
                p = _skip_hspace(body, i + kw_len)
                neg = False
                if p < n and body[p] == "!":
                    neg = True
                    p = _skip_hspace(body, p + 1)
                flag, p = _read_ident(body, p)
                cond = (flag not in cb.defines) if is_ndef else (flag in cb.defines)
                if neg:
                    cond = not cond
                cond_stack.append(["if", True, cond, cond, False, mdef.source_line])
                i = _skip_hspace(body, p)
                continue

            if kw == "if":
                if not is_active():
                    cond_stack.append(["if", False, True, False, False, mdef.source_line])
                    i += 3
                    continue
                cond_raw, i = _extract_if_condition(body, i + 3, mdef.source_file, mdef.source_line)
                cond = eval_cond_in_body(cond_raw, cb.global_prms)
                cond_stack.append(["if", True, cond, cond, False, mdef.source_line])
                i = _skip_hspace(body, i)
                continue

            if kw == "elseif":
                if not cond_stack or cond_stack[-1][0] != "if":
                    raise PreprocessorError(
                        f"Unexpected #elseif in macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                frame = cond_stack[-1]
                if frame[4]:
                    raise PreprocessorError(
                        f"Unexpected #elseif after #else in macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                if not frame[1] or frame[2]:
                    if frame[1]:
                        _, i = _extract_if_condition(body, i + 7, mdef.source_file, mdef.source_line)
                    else:
                        i += 7
                    frame[3] = False
                    continue
                cond_raw, i = _extract_if_condition(body, i + 7, mdef.source_file, mdef.source_line)
                cond = eval_cond_in_body(cond_raw, cb.global_prms)
                frame[2] = cond
                frame[3] = cond
                i = _skip_hspace(body, i)
                continue

            if kw == "else":
                if not cond_stack or cond_stack[-1][0] != "if":
                    raise PreprocessorError(
                        f"Unexpected #else in macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                frame = cond_stack[-1]
                if frame[4]:
                    raise PreprocessorError(
                        f"Duplicate #else in macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                if frame[1] and not frame[2]:
                    frame[2] = True
                    frame[3] = True
                else:
                    frame[3] = False
                frame[4] = True
                i = _skip_hspace(body, i + 5)
                continue

            if kw == "endif":
                if not cond_stack or cond_stack[-1][0] != "if":
                    raise PreprocessorError(
                        f"Unexpected #endif in macro {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                cond_stack.pop()
                i = _skip_hspace(body, i + 6)
                continue

            # All other `#` directives are only executed when active
            if not is_active():
                i += 1
                continue

            if kw == "m_argu":
                p = _skip_hspace(body, i + 7)
                arg_name, p = _read_ident(body, p)
                if arg_name not in arg_vals:
                    raise PreprocessorError(
                        f"Unknown argument {arg_name!r} in #m_argu of {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                if arg_vals[arg_name].startswith("@"):
                    arg_vals[arg_name] = cb.alloc_unique()
                i = p
                continue

            if kw == "m_unique_not_refine":
                p = _skip_hspace(body, i + 20)
                arg_name, p = _read_ident(body, p)
                if arg_name not in arg_vals:
                    raise PreprocessorError(
                        f"Unknown argument {arg_name!r} in #m_unique_not_refine of {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                arg_vals[arg_name] = "!" + cb.alloc_unique()
                i = p
                continue

            if kw == "m_first_word":
                p = _skip_hspace(body, i + 13)
                arg_name, p = _read_ident(body, p)
                if arg_name not in arg_vals:
                    raise PreprocessorError(
                        f"Unknown argument {arg_name!r} in #m_first_word of {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                stripped = arg_vals[arg_name].strip()
                arg_vals[arg_name] = stripped.split(None, 1)[0] if stripped else ""
                i = p
                continue

            if kw == "m_unique":
                p = _skip_hspace(body, i + 9)
                had_bang = False
                if p < n and body[p] == "!":
                    had_bang = True
                    p += 1
                uname, p = _read_ident(body, p)
                if not uname:
                    raise PreprocessorError(
                        f"Missing identifier after #m_unique in {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                uval = cb.alloc_unique()
                unique_vars[uname] = uval
                # Determine if standalone on its line vs inline (ignoring #m_* / #if* directives)
                line_end = body.find("\n", p)
                if line_end == -1:
                    line_end = n
                _flush_buf()
                has_before = _parts_have_line_tokens(parts)
                has_after = _has_topas_tokens_after_unique(
                    body, p, line_end, mdef.source_file, mdef.source_line
                )
                if has_before or has_after:
                    # Inline form: emit [!]<unique_id>
                    emitted = f"!{uval}" if had_bang else uval
                    str_buf.append(emitted)
                else:
                    # Standalone form: emit nothing; consume trailing newline only if nothing else follows on this line
                    if not body[p:line_end].strip() and line_end < n and body[line_end] == "\n":
                        p = line_end + 1
                i = p
                continue

            if kw in ("m_prm", "prm"):
                is_local = kw == "m_prm"
                kw_len = 6 if is_local else 4
                raw_name, p = _read_pasted_ident(body, i + kw_len)
                pname = _expand_inline_str(
                    subst_params_and_uniques(raw_name), body_mapping, cur_body_pos, cb, depth + 1
                ).strip()
                if not pname:
                    raise PreprocessorError(
                        f"Missing parameter name after {'#m_prm' if is_local else '#prm'} in {mdef.name}",
                        mdef.source_file,
                        mdef.source_line,
                    )
                rhs_raw, p = _read_prm_rhs(body, p, mdef.source_file, mdef.source_line)
                rhs_sub = subst_params_and_uniques(rhs_raw)
                rhs_sub = _expand_inline_includes(rhs_sub, body_mapping, cur_body_pos, cb)
                rhs_sub = _expand_out_directives_in_str(rhs_sub, local_prms, cb, body_mapping, cur_body_pos, depth)
                rhs_exp = _expand_inline_str(rhs_sub, body_mapping, cur_body_pos, cb, depth + 1)
                node = parse_pre_expr(rhs_exp, mdef.source_file, mdef.source_line)
                target_store = local_prms if is_local else cb.global_prms
                target_store.define(pname, node, cb.rng)
                i = p
                continue

            if kw in ("m_out", "out"):
                is_local = kw == "m_out"
                kw_len = 6 if is_local else 4
                raw_name, p = _read_pasted_ident(body, i + kw_len)
                pname = _expand_inline_str(
                    subst_params_and_uniques(raw_name), body_mapping, cur_body_pos, cb, depth + 1
                ).strip()
                target_store = local_prms if is_local else cb.global_prms
                val = target_store.eval_var(pname, cb.rng, mdef.source_file, mdef.source_line)
                str_buf.append(format_prm_value(val))
                i = p
                continue

            if kw == "include":
                raw_target, p = _read_include_target(body, i + 8, mdef.source_file, mdef.source_line)
                sub_target = subst_params_and_uniques(raw_target)
                exp_target = _expand_inline_str(sub_target, body_mapping, cur_body_pos, cb, depth + 1)
                norm_target = _normalize_include_target(exp_target)
                inc_pos = cb.alloc_child_pos(call_pos)
                inc_seg = cb.include_handler(
                    norm_target,
                    call_mapping.source_file,
                    call_mapping.source_line,
                    next_trace,
                    inc_pos,
                )
                _flush_buf()
                parts.append(inc_seg)
                cur_body_pos = cb.alloc_child_pos(call_pos)
                i = p
                continue

            if kw == "define":
                p = _skip_hspace(body, i + 7)
                flag, p = _read_ident(body, p)
                if flag:
                    cb.defines[flag] = ""
                i = p
                continue

            if kw == "undef":
                p = _skip_hspace(body, i + 6)
                flag, p = _read_ident(body, p)
                cb.defines.pop(flag, None)
                i = p
                continue

        if cond_stack and not cond_stack[-1][3]:
            i += 1
            continue

        # Trim horizontal whitespace immediately before #m_else/#m_elseif/#m_endif on same line
        if ch in (" ", "\t"):
            j = _skip_hspace(body, i)
            if j < n and body[j] == "#" and (
                _match_directive(body, j, "#m_else")
                or _match_directive(body, j, "#m_elseif")
                or _match_directive(body, j, "#m_endif")
            ):
                i = j
                continue
            str_buf.append(body[i:j])
            i = j
            continue

        if ch.isalpha() or ch == "_":
            ident, i_end = _read_ident(body, i)
            preceded_by_paste = i >= 2 and body[i - 2 : i] == "##"
            preceded_by_ident_or_digit = (
                i > 0
                and (body[i - 1].isalnum() or body[i - 1] in ("_", "$"))
                and not preceded_by_paste
            )
            if preceded_by_ident_or_digit:
                str_buf.append(ident)
            elif ident in unique_vars:
                str_buf.append(unique_vars[ident])
            elif ident in arg_vals:
                val = arg_vals[ident]
                out_str = f"({val})" if param_wrap[ident] else val
                str_buf.append(out_str)
            else:
                str_buf.append(ident)
            i = i_end
            continue

        # Copy non-identifier run up to next special char
        j = i + 1
        while j < n and body[j] not in ('"', "#", " ", "\t") and not (body[j].isalpha() or body[j] == "_"):
            j += 1
        str_buf.append(body[i:j])
        i = j

    if cond_stack:
        raise PreprocessorError(
            f"Unterminated conditional directive in macro {mdef.name}",
            mdef.source_file,
            mdef.source_line,
        )

    if not parts:
        assembled = SegmentedText.from_string("".join(str_buf), body_mapping, cur_body_pos)
    else:
        _flush_buf()
        assembled = SegmentedText.concat(parts)
    if "##" in assembled.text:
        assembled = apply_token_pasting(assembled)
    expanded = expand_segmented(assembled, cb, depth=depth + 1)
    if "##" in expanded.text:
        expanded = apply_token_pasting(expanded)
    expanded = expanded.strip()
    if mdef.wrap_body:
        expanded = SegmentedText.concat([
            SegmentedText.from_string("(", body_mapping, call_pos),
            expanded,
            SegmentedText.from_string(")", body_mapping, cur_body_pos),
        ])
    return expanded


def _expand_inline_includes(
    text: str,
    mapping: LineMapping,
    call_pos: StreamPos,
    cb: ExpanderCallbacks,
) -> str:
    if "#include" not in text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            qe = find_same_line_quote_end(text, i)
            if qe is not None:
                out.append(text[i : qe + 1])
                i = qe + 1
                continue
        if _match_directive(text, i, "#include"):
            raw_target, p = _read_include_target(text, i + len("#include"), mapping.source_file, mapping.source_line)
            inc_pos = cb.alloc_child_pos(call_pos)
            exp_target = _expand_inline_str(raw_target, mapping, call_pos, cb, depth=1)
            norm = _normalize_include_target(exp_target)
            inc_seg = cb.include_handler(norm, mapping.source_file, mapping.source_line, mapping.macro_trace, inc_pos)
            out.append(inc_seg.text)
            i = p
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _expand_out_directives_in_str(
    text: str,
    local_prms: PrmStore,
    cb: ExpanderCallbacks,
    mapping: LineMapping,
    call_pos: StreamPos,
    depth: int,
) -> str:
    if "#out" not in text and "#m_out" not in text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            qe = find_same_line_quote_end(text, i)
            if qe is not None:
                out.append(text[i : qe + 1])
                i = qe + 1
                continue
        if _match_directive(text, i, "#m_out") or _match_directive(text, i, "#out"):
            is_local = _match_directive(text, i, "#m_out")
            kw_len = len("#m_out") if is_local else len("#out")
            raw_name, p = _read_pasted_ident(text, i + kw_len)
            pname = _expand_inline_str(raw_name, mapping, call_pos, cb, depth + 1).strip()
            store = local_prms if is_local else cb.global_prms
            val = store.eval_var(pname, cb.rng, mapping.source_file, mapping.source_line)
            out.append(format_prm_value(val))
            i = p
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _expand_list_call(
    ldef: ListMacroDef,
    raw_args: list[SegmentedText],
    call_mapping: LineMapping,
    call_pos: StreamPos,
    cb: ExpanderCallbacks,
    depth: int,
) -> SegmentedText:
    if depth > MAX_MACRO_DEPTH:
        raise PreprocessorError(
            f"Macro recursion depth exceeded for #list {ldef.name}",
            call_mapping.source_file,
            call_mapping.source_line,
        )
    exp_args = [expand_segmented(a, cb, depth + 1) for a in raw_args]
    idx_str = apply_token_pasting(exp_args[0]).text.strip()
    if not re.fullmatch(r"\d+", idx_str):
        raise PreprocessorError(
            f"*** list error: argument for {ldef.name} need to be an integer, got {idx_str!r}",
            call_mapping.source_file,
            call_mapping.source_line,
        )
    row_idx = int(idx_str)
    if row_idx < 0 or row_idx >= len(ldef.cells):
        raise PreprocessorError(
            f"*** list error: {ldef.name} : argument out of bounds ({row_idx} >= {len(ldef.cells)})",
            call_mapping.source_file,
            call_mapping.source_line,
        )
    cell = ldef.cells[row_idx]
    next_trace = call_mapping.macro_trace + (ldef.name,)
    cell_mapping = LineMapping(call_mapping.source_file, call_mapping.source_line, next_trace)

    if ldef.extra_params:
        extra_map = {p.name: (p.wrap, exp_args[1 + idx].text) for idx, p in enumerate(ldef.extra_params)}
        out_buf: list[str] = []
        k = 0
        cn = len(cell)
        while k < cn:
            if cell[k] == '"':
                qe = find_same_line_quote_end(cell, k)
                if qe is not None:
                    out_buf.append(cell[k : qe + 1])
                    k = qe + 1
                    continue
            if cell[k].isalpha() or cell[k] == "_":
                ident, k_end = _read_ident(cell, k)
                preceded_by_paste = k >= 2 and cell[k - 2 : k] == "##"
                preceded_by_ident_or_digit = (
                    k > 0
                    and (cell[k - 1].isalnum() or cell[k - 1] in ("_", "$"))
                    and not preceded_by_paste
                )
                if preceded_by_ident_or_digit:
                    out_buf.append(ident)
                elif ident in extra_map:
                    w, v = extra_map[ident]
                    out_buf.append(f"({v})" if w else v)
                else:
                    out_buf.append(ident)
                k = k_end
                continue
            out_buf.append(cell[k])
            k += 1
        cell = "".join(out_buf)

    cell_seg = SegmentedText.from_string(cell, cell_mapping, call_pos)
    cell_seg = apply_token_pasting(cell_seg)
    cell_seg = expand_segmented(cell_seg, cb, depth + 1)
    cell_seg = apply_token_pasting(cell_seg)
    if ldef.wrap_result:
        cell_seg = SegmentedText.concat([
            SegmentedText.from_string("(", cell_mapping, call_pos),
            cell_seg,
            SegmentedText.from_string(")", cell_mapping, call_pos),
        ])
    return cell_seg


def _append_restamped_seg(
    parts: list[SegmentedText] | None,
    slice_seg: SegmentedText,
    pos_bump: dict[StreamPos, StreamPos] | None,
) -> list[SegmentedText]:
    if parts is None:
        parts = []
    if not pos_bump or not slice_seg._origins:
        parts.append(slice_seg)
        return parts
    if any(sp in pos_bump for _, sp in slice_seg._origins):
        new_origins = [(m, pos_bump.get(sp, sp)) for m, sp in slice_seg._origins]
        parts.append(SegmentedText(slice_seg.text, list(slice_seg._starts), new_origins))
    else:
        parts.append(slice_seg)
    return parts


def expand_segmented(
    seg: SegmentedText,
    cb: ExpanderCallbacks,
    depth: int = 0,
) -> SegmentedText:
    """Pass 2: recursively expand macros, built-ins, #list calls, and ## pasting."""
    if not seg.text or _NO_EXPAND_FAST_RE.search(seg.text) is None:
        return seg
    if depth > MAX_MACRO_DEPTH:
        m0, _ = seg.origin_at(0)
        raise PreprocessorError(
            "Macro recursion depth exceeded",
            m0.source_file,
            m0.source_line,
        )

    cur = seg
    # Iterate if a 0-arg alias macro (e.g. Trigonal -> Hexagonal) or `##` forms a new call
    for _pass in range(MAX_MACRO_DEPTH + 1):
        text = cur.text
        n = len(text)
        parts: list[SegmentedText] | None = None
        last_emit = 0
        changed = False
        need_rescan = False
        pos_bump: dict[StreamPos, StreamPos] | None = None
        m_tbl = cb.macros
        sig = (len(m_tbl._macros), len(m_tbl._lists))
        cached = getattr(m_tbl, "_known_names_cache", None)
        if cached is not None and cached[0] == sig:
            known_names, known_or_quote = cached[1], cached[2]
        else:
            known_names = frozenset(
                {"ROOT", "INP_File", "Run_Number", "File_Can_Open"}
                | m_tbl._macros.keys()
                | m_tbl._lists.keys()
            )
            known_or_quote = known_names | {'"'}
            setattr(m_tbl, "_known_names_cache", (sig, known_names, known_or_quote))
        skip_until = 0

        for m_scan in _SCAN_RE.finditer(text):
            tok = m_scan.group(0)
            if tok not in known_or_quote:
                continue
            i = m_scan.start()
            if i < skip_until:
                continue
            if tok == '"':
                qe = find_same_line_quote_end(text, i)
                skip_until = (qe + 1) if qe is not None else (i + 1)
                continue

            ident = tok
            i_end = m_scan.end()

            if True:
                preceded_by_paste = i >= 2 and text[i - 2 : i] == "##"
                # Do not expand filename extensions like `.RAW` or digit/ident-prefixed tokens like `1e-5`, `2M` (unless preceded by `##`)
                preceded_by_dot = i > 0 and text[i - 1] == "." and not preceded_by_paste
                preceded_by_ident_or_digit = (
                    i > 0
                    and (text[i - 1].isalnum() or text[i - 1] in ("_", "$"))
                    and not preceded_by_paste
                )
                if preceded_by_dot or preceded_by_ident_or_digit:
                    continue

                call_mapping, orig_pos = cur.origin_at(i)
                call_pos = pos_bump.get(orig_pos, orig_pos) if pos_bump else orig_pos

                # Built-ins
                if ident == "ROOT":
                    parts = _append_restamped_seg(parts, cur.slice(last_emit, i), pos_bump)
                    # ROOT is empty because bundled inc dir is searched automatically
                    parts.append(SegmentedText.from_string("", call_mapping, call_pos))
                    last_emit = i_end
                    skip_until = i_end
                    changed = True
                    continue
                if ident == "INP_File":
                    parts = _append_restamped_seg(parts, cur.slice(last_emit, i), pos_bump)
                    parts.append(SegmentedText.from_string(cb.inp_stem, call_mapping, call_pos))
                    last_emit = i_end
                    skip_until = i_end
                    changed = True
                    continue
                if ident == "Run_Number":
                    parts = _append_restamped_seg(parts, cur.slice(last_emit, i), pos_bump)
                    parts.append(SegmentedText.from_string(str(cb.run_number), call_mapping, call_pos))
                    last_emit = i_end
                    skip_until = i_end
                    changed = True
                    continue
                if ident == "File_Can_Open":
                    p_ws = _skip_ws(text, i_end)
                    if p_ws < n and text[p_ws] == "(":
                        raw_args, after_paren = _extract_paren_args(
                            cur, p_ws, call_mapping.source_file, call_mapping.source_line
                        )
                        if len(raw_args) != 1:
                            raise PreprocessorError(
                                f"File_Can_Open expects 1 argument, got {len(raw_args)}",
                                call_mapping.source_file,
                                call_mapping.source_line,
                            )
                        exp_arg = apply_token_pasting(expand_segmented(raw_args[0], cb, depth + 1)).text
                        target = _normalize_include_target(exp_arg)
                        ok = cb.file_can_open(target, call_mapping.source_file)
                        parts = _append_restamped_seg(parts, cur.slice(last_emit, i), pos_bump)
                        parts.append(SegmentedText.from_string("1" if ok else "0", call_mapping, call_pos))
                        last_emit = after_paren
                        skip_until = after_paren
                        changed = True
                        continue

                ms, ls = cb.macros.lookup(ident, call_pos)
                if not ms and not ls:
                    continue

                # Bare 0-arg macro
                bare_defs = [m for m in ms if not m.has_parens]
                if bare_defs:
                    mdef = bare_defs[-1]
                    parts = _append_restamped_seg(parts, cur.slice(last_emit, i), pos_bump)
                    exec_pos = cb.alloc_child_pos(orig_pos)
                    exp_body = _expand_macro_body(mdef, [], call_mapping, exec_pos, cb, depth)
                    parts.append(exp_body)
                    if pos_bump is None:
                        pos_bump = {}
                    pos_bump[orig_pos] = cb.alloc_child_pos(orig_pos)
                    last_emit = i_end
                    skip_until = i_end
                    changed = True
                    # Check if a 0-arg alias (like `Trigonal` -> `Hexagonal`) sits right before `(`
                    p_after = _skip_ws(text, i_end)
                    if p_after < n and text[p_after] == "(":
                        need_rescan = True
                    continue

                # Parenthesized macro / #list call
                p_ws = _skip_ws(text, i_end)
                if p_ws < n and text[p_ws] == "(":
                    raw_args, after_paren = _extract_paren_args(
                        cur, p_ws, call_mapping.source_file, call_mapping.source_line
                    )
                    # Determine call arity: `Foo()` matches 0-arg `(has_parens=True)` if defined,
                    # otherwise 1-arg `Foo(a)` with empty string `""`.
                    matching_macros = [m for m in ms if m.arity == len(raw_args)]
                    matching_lists = [l for l in ls if l.arity == len(raw_args)]
                    if not matching_macros and not matching_lists and len(raw_args) == 1 and raw_args[0].text == "":
                        matching_zero_paren = [m for m in ms if m.has_parens and m.arity == 0]
                        if matching_zero_paren:
                            matching_macros = matching_zero_paren
                            raw_args = []

                    if matching_macros:
                        mdef = matching_macros[-1]
                        exp_args: list[str] = []
                        for a in raw_args:
                            atxt = a.text
                            if _NO_EXPAND_FAST_RE.search(atxt) is None:
                                exp_args.append(atxt)
                            else:
                                ea = expand_segmented(a, cb, depth + 1)
                                if "##" in ea.text:
                                    ea = apply_token_pasting(ea)
                                exp_args.append(ea.text)
                        parts = _append_restamped_seg(parts, cur.slice(last_emit, i), pos_bump)
                        exec_pos = cb.alloc_child_pos(orig_pos)
                        exp_body = _expand_macro_body(mdef, exp_args, call_mapping, exec_pos, cb, depth)
                        assert parts is not None
                        parts.append(exp_body)
                        if pos_bump is None:
                            pos_bump = {}
                        pos_bump[orig_pos] = cb.alloc_child_pos(orig_pos)
                        last_emit = after_paren
                        skip_until = after_paren
                        changed = True
                        continue

                    if matching_lists:
                        ldef = matching_lists[-1]
                        parts = _append_restamped_seg(parts, cur.slice(last_emit, i), pos_bump)
                        exec_pos = cb.alloc_child_pos(orig_pos)
                        exp_cell = _expand_list_call(ldef, raw_args, call_mapping, exec_pos, cb, depth)
                        assert parts is not None
                        parts.append(exp_cell)
                        if pos_bump is None:
                            pos_bump = {}
                        pos_bump[orig_pos] = cb.alloc_child_pos(orig_pos)
                        last_emit = after_paren
                        skip_until = after_paren
                        changed = True
                        continue

                    # Wrong arity error!
                    expected_arities = sorted({m.arity for m in ms} | {l.arity for l in ls})
                    err = PreprocessorError(
                        f"Cannot find match for macro {ident} with {len(raw_args)} argument(s) "
                        f"(expected {expected_arities})",
                        call_mapping.source_file,
                        call_mapping.source_line,
                    )
                    if cb.defer_arity_errors:
                        if cb.deferred_arity_error is None:
                            cb.deferred_arity_error = err
                        continue
                    raise err

                # Parameterized macro name without '(' (e.g., alias macro body like `Trigonal { Hexagonal }`):
                # leave untouched so outer call site can supply `(...)` on rescan.
                continue

        if changed:
            if last_emit < n:
                parts = _append_restamped_seg(parts, cur.slice(last_emit, n), pos_bump)
            assert parts is not None
            cur = SegmentedText.concat(parts)
        if "##" in cur.text:
            pasted = apply_token_pasting(cur)
            if pasted.text != cur.text:
                cur = pasted
                need_rescan = True

        if not need_rescan:
            return cur
        if _pass >= MAX_MACRO_DEPTH:
            m0, _ = cur.origin_at(0)
            raise PreprocessorError(
                "Macro recursion depth exceeded",
                m0.source_file,
                m0.source_line,
            )

    return cur
