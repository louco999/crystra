"""Phase 1 TOPAS .inp preprocessor and macro expander.

Implements UTF-8 / Latin-1 decoding, comment stripping (``'`` and nested
``/* ... */``), ``crystra_std.inc`` + ``local_std.inc`` auto-prepend, ``#include``
resolution with cycle detection, ``#define`` / ``#undef`` / ``#ifdef`` /
``#ifndef`` / ``#if`` / ``#elseif`` / ``#else`` / ``#endif``, ``#prm`` /
``#out`` / ``#seed`` / ``Constant()``, ``#list``, ``macro`` arity overloading,
``#delete_macros``, ``&``, ``##``, ``#m_*``, built-in macros, and ``aac$``.
"""

from __future__ import annotations

import gc
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from crystra.inp.macros import (
    ExpanderCallbacks,
    LineMapping,
    ListMacroDef,
    MacroDef,
    MacroParam,
    MacroTable,
    SegmentedText,
    StreamPos,
    _expand_inline_includes,
    _expand_out_directives_in_str,
    _extract_if_condition,
    _match_directive,
    _normalize_include_target,
    _read_ident,
    _read_include_target,
    _read_pasted_ident,
    _read_prm_rhs,
    _skip_hspace,
    _skip_ws,
    apply_token_pasting,
    expand_segmented,
    find_same_line_quote_end,
)
from crystra.inp.pre_expr import (
    PreprocessorError,
    PrmStore,
    eval_pre_expr,
    format_prm_value,
    is_truthy,
    parse_pre_expr,
)

__all__ = [
    "LineMapping",
    "PreprocessedInp",
    "PreprocessorError",
    "preprocess_inp",
]

_DEFAULT_SEED = 12345


@dataclass
class PreprocessedInp:
    """Result of preprocessing a TOPAS .inp file."""

    expanded_text: str
    line_map: list[LineMapping]
    log_text: str
    source_path: Path | None
    defines: dict[str, str]
    preprocessor_prms: dict[str, float | str]
    macros_defined: set[str]


def _decode_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


_CMT_START_RE = re.compile(r"'|/\*")


def strip_comments(
    text: str,
    *,
    raise_on_unclosed: bool = False,
    source_file: str | None = None,
) -> str:
    """Strip ``'`` line comments and nested ``/* ... */`` block comments.

    Replaces stripped characters with spaces while preserving ``\\n`` so line
    numbers remain 1-to-1 with the original source file.
    """
    if "'" not in text and "/*" not in text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_line = False
    line_no = 1
    open_lines: list[int] = []
    while i < n:
        if in_line:
            nl = text.find("\n", i)
            if nl == -1:
                out.append(" " * (n - i))
                i = n
            else:
                if nl > i:
                    out.append(" " * (nl - i))
                out.append("\n")
                in_line = False
                line_no += 1
                i = nl + 1
        elif block_depth > 0:
            ch = text[i]
            if text[i : i + 2] == "/*":
                block_depth += 1
                open_lines.append(line_no)
                out.append("  ")
                i += 2
            elif text[i : i + 2] == "*/":
                block_depth -= 1
                if open_lines:
                    open_lines.pop()
                out.append("  ")
                i += 2
            elif ch == "\n":
                line_no += 1
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        else:
            m = _CMT_START_RE.search(text, i)
            if m is None:
                out.append(text[i:])
                break
            hit = m.start()
            if hit > i:
                chunk = text[i:hit]
                line_no += chunk.count("\n")
                out.append(chunk)
            if m.group(0) == "/*":
                block_depth = 1
                open_lines.append(line_no)
                out.append("  ")
                i = hit + 2
            else:
                in_line = True
                out.append(" ")
                i = hit + 1
    if raise_on_unclosed and block_depth > 0:
        raise PreprocessorError(
            "Unterminated nested/block comment '/*' (unclosed at EOF)",
            source_file or "<inline>",
            open_lines[-1] if open_lines else 1,
        )
    return "".join(out)


def _find_ci_in_dir(base_dir: Path, rel_path: Path) -> Path | None:
    """Resolve ``rel_path`` inside ``base_dir`` case-insensitively."""
    cur = base_dir
    for part in rel_path.parts:
        if part in ("", "."):
            continue
        if part == "..":
            cur = cur.parent
            continue
        direct = cur / part
        if direct.exists():
            cur = direct
            continue
        if not cur.is_dir():
            return None
        lower = part.lower()
        match = next((entry for entry in cur.iterdir() if entry.name.lower() == lower), None)
        if match is None:
            return None
        cur = match
    return cur if cur.is_file() else None


class _PreprocessorState:
    def __init__(
        self,
        inp_dir: Path | None,
        inc_dir: Path,
        inp_stem: str,
        run_number: int,
    ) -> None:
        self.defines: dict[str, str] = {}
        self.global_prms = PrmStore()
        self.macros = MacroTable()
        self.rng = random.Random(_DEFAULT_SEED)
        self.inp_dir = inp_dir
        self.inc_dir = inc_dir
        self.inp_stem = inp_stem
        self.run_number = run_number
        self.include_stack: list[Path] = []
        self._pos = 0
        self._child_counters: dict[StreamPos, int] = {}
        self._unique_counter = 0
        self._p2_mirror: MacroTable | None = None
        self._round_mirror: MacroTable | None = None

    def record_macro(self, mdef: MacroDef) -> None:
        self.macros.define_macro(mdef)
        if self._p2_mirror is not None:
            self._p2_mirror.define_macro(mdef)
        if self._round_mirror is not None:
            self._round_mirror.define_macro(mdef)

    def record_list(self, ldef: ListMacroDef) -> None:
        self.macros.define_list(ldef)
        if self._p2_mirror is not None:
            self._p2_mirror.define_list(ldef)
        if self._round_mirror is not None:
            self._round_mirror.define_list(ldef)

    def record_delete(self, names: list[str], del_pos: StreamPos) -> None:
        self.macros.delete_macros(names, del_pos)
        if self._p2_mirror is not None:
            self._p2_mirror.delete_macros(names, del_pos)
        if self._round_mirror is not None:
            self._round_mirror.delete_macros(names, del_pos)

    def next_pos(self) -> StreamPos:
        p = self._pos
        self._pos += 1
        return (p,)

    def alloc_child_pos(self, parent_pos: StreamPos) -> StreamPos:
        idx = self._child_counters.get(parent_pos, 0)
        self._child_counters[parent_pos] = idx + 1
        return parent_pos + (idx,)

    def alloc_unique(self) -> str:
        uid = f"m_{self.run_number:x}_{self._unique_counter}"
        self._unique_counter += 1
        return uid

    def resolve_include(
        self,
        target: str,
        current_file: str,
    ) -> Path | None:
        p = Path(target)
        if p.is_absolute():
            return p if p.is_file() else None

        search_dirs: list[Path] = []
        if current_file and current_file not in ("<inline>", "<extra_macros>", "<unknown>"):
            cur_dir = Path(current_file).parent
            search_dirs.append(cur_dir)
        if self.inp_dir is not None and self.inp_dir not in search_dirs:
            search_dirs.append(self.inp_dir)
        if self.inc_dir not in search_dirs:
            search_dirs.append(self.inc_dir)

        for d in search_dirs:
            cand = d / p
            if cand.is_file():
                return cand
            if d == self.inc_dir:
                ci = _find_ci_in_dir(self.inc_dir, p)
                if ci is not None:
                    return ci
        return None

    def file_can_open(self, target: str, current_file: str) -> bool:
        if not target:
            return False
        resolved = self.resolve_include(target, current_file)
        if resolved is None:
            return False
        try:
            with resolved.open("rb"):
                return True
        except OSError:
            return False

    def make_callbacks(
        self,
        record_includes: bool = True,
        defer_arity_errors: bool = False,
    ) -> ExpanderCallbacks:
        def _inc_handler(
            target: str,
            call_file: str,
            call_line: int,
            macro_trace: tuple[str, ...],
            call_pos: StreamPos,
        ) -> SegmentedText:
            return self.process_include(
                target=target,
                current_file=call_file,
                call_line=call_line,
                macro_trace=macro_trace,
                record_output=record_includes,
                origin_stream_pos=call_pos,
            )

        return ExpanderCallbacks(
            defines=self.defines,
            global_prms=self.global_prms,
            macros=self.macros,
            rng=self.rng,
            inp_stem=self.inp_stem,
            run_number=self.run_number,
            file_can_open=self.file_can_open,
            include_handler=_inc_handler,
            alloc_unique=self.alloc_unique,
            alloc_child_pos=self.alloc_child_pos,
            defer_arity_errors=defer_arity_errors,
        )

    def process_include(
        self,
        target: str,
        current_file: str,
        call_line: int,
        macro_trace: tuple[str, ...] = (),
        record_output: bool = True,
        origin_stream_pos: StreamPos | None = None,
    ) -> SegmentedText:
        if not target:
            raise PreprocessorError("Empty #include target", current_file, call_line)
        resolved = self.resolve_include(target, current_file)
        if resolved is None:
            raise PreprocessorError(
                f"Cannot open include file {target!r}",
                current_file,
                call_line,
            )
        canon = resolved.resolve()
        if canon in self.include_stack:
            cycle = " -> ".join(str(x.name) for x in [*self.include_stack, canon])
            raise PreprocessorError(
                f"Circular #include detected for {target!r}: {cycle}",
                current_file,
                call_line,
            )

        raw = resolved.read_bytes()
        decoded = _normalize_newlines(_decode_bytes(raw))
        src_str = str(resolved)
        cleaned = strip_comments(decoded, raise_on_unclosed=True, source_file=src_str)
        self.include_stack.append(canon)
        try:
            seg = SegmentedText.from_source(
                cleaned,
                source_file=src_str,
                start_line=1,
                macro_trace=macro_trace,
                stream_pos=origin_stream_pos if origin_stream_pos is not None else self.next_pos(),
            )
            return run_pass1(
                seg,
                self,
                record_output=record_output,
                origin_stream_pos=origin_stream_pos,
            )
        finally:
            self.include_stack.pop()


@dataclass
class _CondFrame:
    parent_active: bool
    any_taken: bool
    currently_active: bool
    in_else: bool
    start_file: str
    start_line: int


def _parse_macro_def(
    text: str,
    kw_idx: int,
    source_file: str,
    source_line: int,
    def_pos: StreamPos,
) -> tuple[MacroDef, int]:
    """Parse `macro [&] Name [( params )] { body }` starting at `macro` keyword."""
    n = len(text)
    p = _skip_ws(text, kw_idx + len("macro"))
    wrap_body = False
    if p < n and text[p] == "&":
        wrap_body = True
        p = _skip_ws(text, p + 1)

    name, p = _read_ident(text, p)
    if not name:
        raise PreprocessorError("Expected macro name after 'macro'", source_file, source_line)

    p = _skip_ws(text, p)
    params: list[MacroParam] = []
    has_parens = False
    if p < n and text[p] == "(":
        has_parens = True
        p += 1
        close_idx = text.find(")", p)
        if close_idx == -1:
            raise PreprocessorError(
                f"Unterminated parameter list in macro {name}",
                source_file,
                source_line,
            )
        raw_params = text[p:close_idx]
        p = close_idx + 1
        if raw_params.strip():
            for chunk in raw_params.split(","):
                c = chunk.strip()
                if not c:
                    raise PreprocessorError(
                        f"Empty parameter in macro {name}",
                        source_file,
                        source_line,
                    )
                wrap_arg = False
                if c.startswith("&"):
                    wrap_arg = True
                    c = c[1:].strip()
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", c):
                    raise PreprocessorError(
                        f"Invalid parameter name {c!r} in macro {name}",
                        source_file,
                        source_line,
                    )
                params.append(MacroParam(name=c, wrap=wrap_arg))

    p = _skip_ws(text, p)
    if p >= n or text[p] != "{":
        raise PreprocessorError(
            f"Expected '{{' to begin body of macro {name}",
            source_file,
            source_line,
        )

    body_start = p + 1
    p += 1
    depth = 1
    while p < n and depth > 0:
        ch = text[p]
        if ch == '"':
            qe = find_same_line_quote_end(text, p)
            if qe is not None:
                p = qe + 1
                continue
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                body = text[body_start:p].strip()
                return (
                    MacroDef(
                        name=name,
                        params=params,
                        has_parens=has_parens,
                        wrap_body=wrap_body,
                        body=body,
                        def_pos=def_pos,
                        source_file=source_file,
                        source_line=source_line,
                    ),
                    p + 1,
                )
        p += 1

    raise PreprocessorError(
        f"Unterminated macro body for '{name}' (missing '}}')",
        source_file,
        source_line,
    )


def _parse_list_def(
    text: str,
    kw_idx: int,
    source_file: str,
    source_line: int,
    def_pos: StreamPos,
) -> tuple[list[ListMacroDef], int]:
    """Parse `#list NAME1 [& NAME2(, ...)] { rows... }`."""
    n = len(text)
    p = _skip_ws(text, kw_idx + len("#list"))
    # Parse column specifications until '{'
    cols: list[tuple[str, bool, list[MacroParam]]] = []
    while p < n and text[p] != "{":
        wrap_col = False
        if text[p] == "&":
            wrap_col = True
            p = _skip_ws(text, p + 1)
        col_name, p = _read_ident(text, p)
        if not col_name:
            raise PreprocessorError("Expected column name in #list", source_file, source_line)
        p = _skip_ws(text, p)
        extra_params: list[MacroParam] = []
        if p < n and text[p] == "(":
            p += 1
            close_idx = text.find(")", p)
            if close_idx == -1:
                raise PreprocessorError(
                    f"Unterminated parameter list in #list column {col_name}",
                    source_file,
                    source_line,
                )
            raw_p = text[p:close_idx]
            p = close_idx + 1
            parts = [x.strip() for x in raw_p.split(",")]
            if not parts or parts[0] != "":
                raise PreprocessorError(
                    f"#list error at: {col_name} - num args needs to be >= 1 with the first arg being empty",
                    source_file,
                    source_line,
                )
            for item in parts[1:]:
                wrap_arg = False
                if item.startswith("&"):
                    wrap_arg = True
                    item = item[1:].strip()
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", item):
                    raise PreprocessorError(
                        f"Invalid parameter {item!r} in #list column {col_name}",
                        source_file,
                        source_line,
                    )
                extra_params.append(MacroParam(name=item, wrap=wrap_arg))
            p = _skip_ws(text, p)
        cols.append((col_name, wrap_col, extra_params))

    if not cols:
        raise PreprocessorError("#list requires at least one column name", source_file, source_line)
    if p >= n or text[p] != "{":
        raise PreprocessorError("Expected '{' in #list definition", source_file, source_line)

    p += 1
    cells: list[str] = []
    while p < n:
        p = _skip_ws(text, p)
        if p >= n:
            raise PreprocessorError("Unterminated #list '{' block", source_file, source_line)
        if text[p] == "}":
            p += 1
            break
        if text[p] == "{":
            # Multi-token `{ ... }` cell
            p += 1
            cell_start = p
            bdepth = 1
            while p < n and bdepth > 0:
                if text[p] == '"':
                    qe = find_same_line_quote_end(text, p)
                    if qe is not None:
                        p = qe + 1
                        continue
                elif text[p] == "{":
                    bdepth += 1
                elif text[p] == "}":
                    bdepth -= 1
                    if bdepth == 0:
                        cells.append(text[cell_start:p].strip())
                        p += 1
                        break
                p += 1
            if bdepth != 0:
                raise PreprocessorError("Unterminated '{' inside #list cell", source_file, source_line)
            continue
        if text[p] == '"':
            qe = find_same_line_quote_end(text, p)
            if qe is not None:
                cells.append(text[p : qe + 1])
                p = qe + 1
                continue
        start = p
        while p < n and not text[p].isspace() and text[p] not in ("{", "}"):
            p += 1
        cells.append(text[start:p])
    else:
        raise PreprocessorError("Unterminated #list '{' block", source_file, source_line)

    ncols = len(cols)
    if len(cells) % ncols != 0:
        raise PreprocessorError(
            f"#list cell count ({len(cells)}) is not divisible by column count ({ncols})",
            source_file,
            source_line,
        )

    defs: list[ListMacroDef] = []
    for col_idx, (col_name, wrap_col, extra_params) in enumerate(cols):
        col_cells = [cells[r * ncols + col_idx] for r in range(len(cells) // ncols)]
        defs.append(
            ListMacroDef(
                name=col_name,
                wrap_result=wrap_col,
                extra_params=extra_params,
                cells=col_cells,
                def_pos=def_pos,
                source_file=source_file,
                source_line=source_line,
            )
        )
    return defs, p


def run_pass1(
    seg: SegmentedText,
    state: _PreprocessorState,
    record_output: bool = True,
    origin_stream_pos: StreamPos | None = None,
) -> SegmentedText:
    """Pass 1: execute #include, #define/#ifdef/#if, #prm/#out, #list, macro, #delete_macros."""
    text = seg.text
    n = len(text)
    parts: list[SegmentedText] = []
    cond_stack: list[_CondFrame] = []

    def alloc_pos() -> StreamPos:
        if origin_stream_pos is not None:
            return state.alloc_child_pos(origin_stream_pos)
        return state.next_pos()

    cur_pos = alloc_pos()

    def is_active() -> bool:
        return not cond_stack or cond_stack[-1].currently_active

    def eval_top_cond(cond_raw: str, mapping: LineMapping) -> bool:
        cb = state.make_callbacks(record_includes=True)
        expanded_inc = _expand_inline_includes(cond_raw, mapping, cur_pos, cb)
        expanded_out = _expand_out_directives_in_str(
            expanded_inc, state.global_prms, cb, mapping, cur_pos, depth=0
        )
        cond_seg = SegmentedText.from_string(expanded_out, mapping, cur_pos)
        exp_seg = apply_token_pasting(expand_segmented(cond_seg, cb, depth=0))
        val = eval_pre_expr(
            exp_seg.text,
            state.global_prms,
            state.rng,
            mapping.source_file,
            mapping.source_line,
        )
        return is_truthy(val)

    i = 0
    last_emit = 0

    def flush_until(end_idx: int) -> None:
        nonlocal last_emit
        if record_output and is_active() and end_idx > last_emit:
            chunk = seg.slice(last_emit, end_idx)
            # Re-stamp stream_pos to cur_pos while preserving original LineMapping
            new_origins = [(m, cur_pos) for m, _ in chunk._origins]
            parts.append(SegmentedText(chunk.text, list(chunk._starts), new_origins))
        last_emit = end_idx

    while i < n:
        ch = text[i]

        if ch == '"':
            qe = find_same_line_quote_end(text, i)
            if qe is not None:
                i = qe + 1
                continue

        if ch == "#":
            # Skip `##` token-pasting markers cleanly (so e.g. `r###out n` hits `#out`!)
            if text[i : i + 2] == "##":
                i += 2
                continue

            mapping, _ = seg.origin_at(i)

            if _match_directive(text, i, "#ifdef") or _match_directive(text, i, "#ifndef"):
                flush_until(i)
                is_ndef = _match_directive(text, i, "#ifndef")
                kw_len = len("#ifndef") if is_ndef else len("#ifdef")
                if not is_active():
                    cond_stack.append(
                        _CondFrame(False, True, False, False, mapping.source_file, mapping.source_line)
                    )
                    i += kw_len
                    last_emit = i
                    continue
                p = _skip_hspace(text, i + kw_len)
                neg = False
                if p < n and text[p] == "!":
                    neg = True
                    p = _skip_hspace(text, p + 1)
                flag, p = _read_ident(text, p)
                if not flag:
                    raise PreprocessorError(
                        "Expected identifier after #ifdef/#ifndef",
                        mapping.source_file,
                        mapping.source_line,
                    )
                cond = (flag not in state.defines) if is_ndef else (flag in state.defines)
                if neg:
                    cond = not cond
                cond_stack.append(
                    _CondFrame(True, cond, cond, False, mapping.source_file, mapping.source_line)
                )
                i = p
                last_emit = i
                continue

            if _match_directive(text, i, "#if"):
                flush_until(i)
                if not is_active():
                    cond_stack.append(
                        _CondFrame(False, True, False, False, mapping.source_file, mapping.source_line)
                    )
                    i += len("#if")
                    last_emit = i
                    continue
                cond_raw, p = _extract_if_condition(
                    text, i + len("#if"), mapping.source_file, mapping.source_line
                )
                cond = eval_top_cond(cond_raw, mapping)
                cond_stack.append(
                    _CondFrame(True, cond, cond, False, mapping.source_file, mapping.source_line)
                )
                cur_pos = alloc_pos()
                i = p
                last_emit = i
                continue

            if _match_directive(text, i, "#elseif"):
                flush_until(i)
                if not cond_stack:
                    raise PreprocessorError(
                        "Unexpected #elseif without matching #if/#ifdef",
                        mapping.source_file,
                        mapping.source_line,
                    )
                frame = cond_stack[-1]
                if frame.in_else:
                    raise PreprocessorError(
                        "Unexpected #elseif after #else",
                        mapping.source_file,
                        mapping.source_line,
                    )
                if not frame.parent_active or frame.any_taken:
                    if frame.parent_active:
                        _, p = _extract_if_condition(
                            text, i + len("#elseif"), mapping.source_file, mapping.source_line
                        )
                    else:
                        p = i + len("#elseif")
                    frame.currently_active = False
                    i = p
                    last_emit = i
                    continue
                cond_raw, p = _extract_if_condition(
                    text, i + len("#elseif"), mapping.source_file, mapping.source_line
                )
                cond = eval_top_cond(cond_raw, mapping)
                frame.any_taken = cond
                frame.currently_active = cond
                cur_pos = alloc_pos()
                i = p
                last_emit = i
                continue

            if _match_directive(text, i, "#else"):
                flush_until(i)
                if not cond_stack:
                    raise PreprocessorError(
                        "Unexpected #else without matching #if/#ifdef",
                        mapping.source_file,
                        mapping.source_line,
                    )
                frame = cond_stack[-1]
                if frame.in_else:
                    raise PreprocessorError(
                        "Duplicate #else in conditional block",
                        mapping.source_file,
                        mapping.source_line,
                    )
                if frame.parent_active and not frame.any_taken:
                    frame.any_taken = True
                    frame.currently_active = True
                else:
                    frame.currently_active = False
                frame.in_else = True
                i += len("#else")
                last_emit = i
                continue

            if _match_directive(text, i, "#endif"):
                flush_until(i)
                if not cond_stack:
                    raise PreprocessorError(
                        "Unexpected #endif without matching #if/#ifdef",
                        mapping.source_file,
                        mapping.source_line,
                    )
                cond_stack.pop()
                i += len("#endif")
                last_emit = i
                continue

            if not is_active():
                i += 1
                last_emit = i
                continue

            if _match_directive(text, i, "#define"):
                flush_until(i)
                p = _skip_hspace(text, i + len("#define"))
                flag, p = _read_ident(text, p)
                if not flag:
                    raise PreprocessorError(
                        "Expected flag name after #define",
                        mapping.source_file,
                        mapping.source_line,
                    )
                state.defines[flag] = ""
                i = p
                last_emit = i
                continue

            if _match_directive(text, i, "#undef"):
                flush_until(i)
                p = _skip_hspace(text, i + len("#undef"))
                flag, p = _read_ident(text, p)
                if not flag:
                    raise PreprocessorError(
                        "Expected flag name after #undef",
                        mapping.source_file,
                        mapping.source_line,
                    )
                state.defines.pop(flag, None)
                i = p
                last_emit = i
                continue

            if _match_directive(text, i, "#seed"):
                flush_until(i)
                state.rng = random.Random()
                i += len("#seed")
                last_emit = i
                continue

            if _match_directive(text, i, "#prm"):
                flush_until(i)
                raw_name, p = _read_pasted_ident(text, i + len("#prm"))
                cb = state.make_callbacks(record_includes=True)
                pname_seg = apply_token_pasting(
                    expand_segmented(SegmentedText.from_string(raw_name, mapping, cur_pos), cb, depth=0)
                )
                pname = pname_seg.text.strip()
                if not pname:
                    raise PreprocessorError(
                        "Missing parameter name after #prm",
                        mapping.source_file,
                        mapping.source_line,
                    )
                rhs_raw, p = _read_prm_rhs(text, p, mapping.source_file, mapping.source_line)
                rhs_inc = _expand_inline_includes(rhs_raw, mapping, cur_pos, cb)
                rhs_out = _expand_out_directives_in_str(
                    rhs_inc, state.global_prms, cb, mapping, cur_pos, depth=0
                )
                rhs_exp = apply_token_pasting(
                    expand_segmented(SegmentedText.from_string(rhs_out, mapping, cur_pos), cb, depth=0)
                ).text
                node = parse_pre_expr(rhs_exp, mapping.source_file, mapping.source_line)
                state.global_prms.define(pname, node, state.rng)
                cur_pos = alloc_pos()
                i = p
                last_emit = i
                continue

            if _match_directive(text, i, "#out"):
                flush_until(i)
                raw_name, p = _read_pasted_ident(text, i + len("#out"))
                cb = state.make_callbacks(record_includes=True)
                pname = apply_token_pasting(
                    expand_segmented(SegmentedText.from_string(raw_name, mapping, cur_pos), cb, depth=0)
                ).text.strip()
                val = state.global_prms.eval_var(
                    pname, state.rng, mapping.source_file, mapping.source_line
                )
                if record_output:
                    parts.append(SegmentedText.from_string(format_prm_value(val), mapping, cur_pos))
                cur_pos = alloc_pos()
                i = p
                last_emit = i
                continue

            if _match_directive(text, i, "#include"):
                flush_until(i)
                raw_target, p = _read_include_target(
                    text, i + len("#include"), mapping.source_file, mapping.source_line
                )
                cb = state.make_callbacks(record_includes=record_output)
                exp_target = apply_token_pasting(
                    expand_segmented(SegmentedText.from_string(raw_target, mapping, cur_pos), cb, depth=0)
                ).text
                norm_target = _normalize_include_target(exp_target)
                inc_origin = alloc_pos() if origin_stream_pos is not None else None
                inc_seg = state.process_include(
                    target=norm_target,
                    current_file=mapping.source_file,
                    call_line=mapping.source_line,
                    macro_trace=mapping.macro_trace,
                    record_output=record_output,
                    origin_stream_pos=inc_origin,
                )
                if record_output and inc_seg.text:
                    parts.append(inc_seg)
                cur_pos = alloc_pos()
                i = p
                last_emit = i
                continue

            if _match_directive(text, i, "#list"):
                flush_until(i)
                def_pos = alloc_pos()
                ldefs, p = _parse_list_def(
                    text, i, mapping.source_file, mapping.source_line, def_pos
                )
                for ldef in ldefs:
                    state.record_list(ldef)
                cur_pos = alloc_pos()
                i = p
                last_emit = i
                continue

            if _match_directive(text, i, "#delete_macros"):
                flush_until(i)
                p = _skip_ws(text, i + len("#delete_macros"))
                if p >= n or text[p] != "{":
                    raise PreprocessorError(
                        "Expected '{' after #delete_macros",
                        mapping.source_file,
                        mapping.source_line,
                    )
                close_idx = text.find("}", p + 1)
                if close_idx == -1:
                    raise PreprocessorError(
                        "Unterminated #delete_macros '{' block",
                        mapping.source_file,
                        mapping.source_line,
                    )
                names = [
                    tok
                    for tok in re.split(r"[\s,]+", text[p + 1 : close_idx].strip())
                    if tok
                ]
                del_pos = alloc_pos()
                state.record_delete(names, del_pos)
                cur_pos = alloc_pos()
                i = close_idx + 1
                last_emit = i
                continue

        if not is_active():
            i += 1
            last_emit = i
            continue

        # Detect `macro` definition at identifier boundary
        if ch == "m" and text.startswith("macro", i):
            prev_ok = i == 0 or not (text[i - 1].isalnum() or text[i - 1] in ("_", "$"))
            end_kw = i + len("macro")
            next_ok = end_kw < n and text[end_kw].isspace()
            if prev_ok and next_ok:
                flush_until(i)
                mapping, _ = seg.origin_at(i)
                def_pos = alloc_pos()
                mdef, p = _parse_macro_def(
                    text, i, mapping.source_file, mapping.source_line, def_pos
                )
                state.record_macro(mdef)
                cur_pos = alloc_pos()
                i = p
                last_emit = i
                continue

        i += 1

    if cond_stack:
        unclosed = cond_stack[-1]
        raise PreprocessorError(
            "Unterminated #if / #ifdef / #ifndef directive (missing #endif)",
            unclosed.start_file,
            unclosed.start_line,
        )

    flush_until(n)
    return SegmentedText.concat(parts) if record_output else SegmentedText.empty()


@lru_cache(maxsize=4)
def _load_std_template(
    std_path_str: str,
    mtime_ns: int,
    inc_dir_str: str,
) -> tuple[dict[str, str], PrmStore, MacroTable, int]:
    """Parse bundled crystra_std.inc (+ local_std.inc) once and cache immutable defs."""
    del mtime_ns
    std_path = Path(std_path_str)
    inc_dir = Path(inc_dir_str)
    std_state = _PreprocessorState(
        inp_dir=None,
        inc_dir=inc_dir,
        inp_stem="",
        run_number=0,
    )
    std_raw = _normalize_newlines(_decode_bytes(std_path.read_bytes()))
    std_clean = strip_comments(std_raw, raise_on_unclosed=True, source_file=std_path_str)
    std_state.include_stack.append(std_path.resolve())
    try:
        std_seg = SegmentedText.from_source(
            std_clean,
            source_file=std_path_str,
            start_line=1,
            stream_pos=std_state.next_pos(),
        )
        run_pass1(std_seg, std_state, record_output=False)
        std_state.macros.validate_definitions()
    finally:
        std_state.include_stack.pop()
    return (
        std_state.defines,
        std_state.global_prms,
        std_state.macros,
        std_state._pos,
    )


def _resolve_bundled_inc_dir() -> Path:
    """Resolve bundled ``data/inc`` directory directly without importing ``numpy``-heavy ``data.registry``."""
    cand = Path(__file__).resolve().parent.parent / "data" / "inc"
    if (cand / "crystra_std.inc").is_file():
        return cand
    from crystra.data.registry import get_default_registry

    return get_default_registry().get_inc_dir()


def preprocess_inp(
    inp_path: Path | str,
    extra_macros: Sequence[str] | None = None,
    run_number: int = 0,
    include_std: bool = True,
    text_override: str | None = None,
) -> PreprocessedInp:
    """Preprocess a TOPAS ``.inp`` file and expand all directives and macros."""
    gc_was = gc.isenabled()
    if gc_was:
        gc.disable()
    try:
        return _preprocess_inp_impl(
            inp_path,
            extra_macros=extra_macros,
            run_number=run_number,
            include_std=include_std,
            text_override=text_override,
        )
    finally:
        if gc_was:
            gc.enable()


def _preprocess_inp_impl(
    inp_path: Path | str,
    extra_macros: Sequence[str] | None = None,
    run_number: int = 0,
    include_std: bool = True,
    text_override: str | None = None,
) -> PreprocessedInp:
    inc_dir = _resolve_bundled_inc_dir()

    path_str = str(inp_path).strip() if inp_path is not None else ""
    if path_str:
        source_path: Path | None = Path(path_str)
        inp_dir = source_path.parent
        inp_stem = source_path.stem
        display_source = str(source_path)
    else:
        source_path = None
        inp_dir = Path.cwd()
        inp_stem = ""
        display_source = "<inline>"

    if text_override is None:
        if source_path is None or not source_path.is_file():
            raise PreprocessorError(
                f"Input file not found: {inp_path!r}",
                display_source,
                1,
            )
        raw_text = _decode_bytes(source_path.read_bytes())
    else:
        raw_text = text_override

    state = _PreprocessorState(
        inp_dir=inp_dir,
        inc_dir=inc_dir,
        inp_stem=inp_stem,
        run_number=run_number,
    )

    # 1. Auto-prepend bundled crystra_std.inc (includes local_std.inc)
    if include_std:
        std_path = inc_dir / "crystra_std.inc"
        defs, prms, macros, pos = _load_std_template(
            str(std_path),
            std_path.stat().st_mtime_ns,
            str(inc_dir),
        )
        state.defines = dict(defs)
        state.global_prms = prms.clone()
        state.macros = macros.clone()
        state._pos = pos

    user_parts: list[SegmentedText] = []

    # 2. Inject extra_macros (e.g. CLI defines or `macro aac$ { ... }`)
    if extra_macros:
        extra_joined = _normalize_newlines("\n".join(extra_macros) + "\n")
        extra_clean = strip_comments(extra_joined, raise_on_unclosed=True, source_file="<extra_macros>")
        extra_seg = SegmentedText.from_source(
            extra_clean,
            source_file="<extra_macros>",
            start_line=1,
            stream_pos=state.next_pos(),
        )
        extra_out = run_pass1(extra_seg, state, record_output=True)
        if extra_out.text.strip():
            user_parts.append(extra_out)

    # 3. Pass 1 on user .inp
    norm_user = _normalize_newlines(raw_text)
    clean_user = strip_comments(norm_user, raise_on_unclosed=True, source_file=display_source)
    if source_path is not None:
        state.include_stack.append(source_path.resolve())
    try:
        user_seg = SegmentedText.from_source(
            clean_user,
            source_file=display_source,
            start_line=1,
            stream_pos=state.next_pos(),
        )
        user_out = run_pass1(user_seg, state, record_output=True)
        if user_out.text:
            user_parts.append(user_out)
    finally:
        if source_path is not None and state.include_stack:
            state.include_stack.pop()

    # 4. Prepare optional `aac$` invocation at the bottom of the INP (evaluated per Pass-2 round
    #    so `aac$` defined or deleted inside a Pass-2 #include is handled consistently)
    pass1_base = SegmentedText.concat(user_parts)
    aac_pos = state.next_pos()
    last_line = max(1, norm_user.count("\n") + (0 if not norm_user or norm_user.endswith("\n") else 1))
    prefix_nl = "\n" if (user_parts and not user_parts[-1].text.endswith("\n")) else ""
    aac_seg = SegmentedText.from_string(
        f"{prefix_nl}aac$\n",
        LineMapping(display_source, last_line, ()),
        stream_pos=aac_pos,
    )

    # Snapshot Pass-1 state for deterministic Pass-2 fixed-point replay
    pass1_macros = state.macros.clone()
    pass1_defines = dict(state.defines)
    pass1_prms = state.global_prms.clone()
    pass1_rng_state = state.rng.getstate()
    pass1_pos = state._pos
    pass1_child_counters = dict(state._child_counters)
    pass1_unique_counter = state._unique_counter

    def _restore_pass1_state() -> None:
        state.defines = dict(pass1_defines)
        state.global_prms = pass1_prms.clone()
        state.rng = random.Random()
        state.rng.setstate(pass1_rng_state)
        state._pos = pass1_pos
        state._child_counters = dict(pass1_child_counters)
        state._unique_counter = pass1_unique_counter

    def _build_round_input() -> SegmentedText:
        aac_ms, _ = state.macros.lookup("aac$", aac_pos)
        if any(not m.has_parens for m in aac_ms):
            return SegmentedText.concat([pass1_base, aac_seg]) if pass1_base.text else aac_seg
        return pass1_base

    # 5. Pass 2: Fixed-point Pass-2 #include discovery + macro expansion & ## token pasting
    max_pass2_rounds = 12
    prev_p2 = MacroTable()
    expanded_seg = SegmentedText.empty()
    converged = False

    for round_idx in range(max_pass2_rounds):
        if round_idx > 0:
            _restore_pass1_state()
            state.macros = pass1_macros.clone()
            state.macros.merge_from(prev_p2)
            round_macros = pass1_macros.clone()
            state.macros._validation_table = round_macros
            state._round_mirror = round_macros
        else:
            state._round_mirror = None

        cur_p2 = MacroTable()
        state._p2_mirror = cur_p2
        round_input = _build_round_input()
        cb = state.make_callbacks(record_includes=True, defer_arity_errors=True)
        try:
            expanded_seg = expand_segmented(round_input, cb, depth=0)
            expanded_seg = apply_token_pasting(expanded_seg)
        except PreprocessorError:
            state._p2_mirror = None
            state._round_mirror = None
            state.macros._validation_table = None
            if cur_p2 == prev_p2 and cb.deferred_arity_error is not None:
                raise cb.deferred_arity_error
            raise
        finally:
            state._p2_mirror = None
            state._round_mirror = None
            state.macros._validation_table = None

        if cur_p2 == prev_p2:
            if cb.deferred_arity_error is not None:
                _restore_pass1_state()
                state.macros = pass1_macros.clone()
                state.macros.merge_from(cur_p2)
                strict_input = _build_round_input()
                strict_cb = state.make_callbacks(record_includes=True, defer_arity_errors=False)
                expanded_seg = expand_segmented(strict_input, strict_cb, depth=0)
                expanded_seg = apply_token_pasting(expanded_seg)
                raise cb.deferred_arity_error
            converged = True
            break
        prev_p2 = cur_p2

    if not converged:
        raise PreprocessorError(
            "Pass-2 macro expansion did not converge within maximum rounds",
            display_source,
            1,
        )

    # Validate macro/#list definitions per epoch after Pass-2 #include/#delete_macros complete
    state.macros.validate_definitions()

    expanded_text = expanded_seg.text
    line_map = expanded_seg.build_line_map()

    body_for_log = expanded_text
    if body_for_log and not body_for_log.endswith("\n"):
        body_for_log += "\n"
    log_text = (
        f"\n*** Start of expanded input file: {display_source} ***\n"
        f"{body_for_log}"
        f"*** End of expanded input file: {display_source} ***\n"
    )

    return PreprocessedInp(
        expanded_text=expanded_text,
        line_map=line_map,
        log_text=log_text,
        source_path=source_path,
        defines=dict(state.defines),
        preprocessor_prms=state.global_prms.snapshot(),
        macros_defined=state.macros.all_defined_names(),
    )
