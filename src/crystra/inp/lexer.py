"""Phase 2 TOPAS .inp lexer with encoding fallback, nested comments, and .out suffix stripping."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from crystra.inp.macros import LineMapping
    from crystra.inp.preprocessor import PreprocessedInp


class InpParseError(Exception):
    """Error raised during .inp lexing, AST parsing, or static validation."""

    def __init__(
        self,
        message: str,
        source_file: str | None = None,
        source_line: int | None = None,
        col: int | None = None,
        macro_trace: tuple[str, ...] = (),
    ) -> None:
        self.message = message
        self.source_file = source_file
        self.source_line = source_line
        self.col = col
        self.macro_trace = macro_trace
        if source_file and source_line is not None:
            formatted = f"{source_file}:{source_line}: {message}"
        elif source_file:
            formatted = f"{source_file}: {message}"
        elif source_line is not None:
            formatted = f"line {source_line}: {message}"
        else:
            formatted = message
        super().__init__(formatted)


class TokenKind(str, Enum):
    NUM = "NUM"
    STR = "STR"
    IDENT = "IDENT"
    OP = "OP"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    LBRACE = "LBRACE"
    RBRACE = "RBRACE"
    COMMA = "COMMA"
    SEMI = "SEMI"
    COLON = "COLON"
    AT = "AT"
    BANG = "BANG"
    PERCENT = "PERCENT"
    DOT = "DOT"
    BACKSLASH = "BACKSLASH"
    EOF = "EOF"


_IDENT_CONT_RE = re.compile(r"[\w$]+")
_WS_HORIZ_RE = re.compile(r"[ \t]+")
_NUM_FAST_RE = re.compile(r"\d+(?:\.\d*)?(?:[eE][+-]?\d+)?(?=[ \t\r\n,;{}()+\-*/^=<>!&|\]]|$)")

_SINGLE_CHAR_TOKEN_KINDS: dict[str, TokenKind] = {
    "(": TokenKind.LPAREN,
    ")": TokenKind.RPAREN,
    "{": TokenKind.LBRACE,
    "}": TokenKind.RBRACE,
    ",": TokenKind.COMMA,
    ";": TokenKind.SEMI,
    ":": TokenKind.COLON,
    "@": TokenKind.AT,
    "!": TokenKind.BANG,
    "%": TokenKind.PERCENT,
    ".": TokenKind.DOT,
}


@dataclass(frozen=True, slots=True)
class Token:
    """Single lexical token with exact source span and optional .out numeric metadata."""

    kind: TokenKind
    lexeme: str
    start: int
    end: int
    line: int
    col: int
    origin: LineMapping | None = None
    num_value: float | None = None
    str_value: str | None = None
    has_backtick: bool = False
    esd: float | None = None
    limit_kind: str | None = None
    limit_val: float | None = None
    limit_tag: str | None = None

    @property
    def value_span(self) -> tuple[int, int]:
        return (self.start, self.end)


def String(token: Token | str) -> str:
    """Return unquoted string representation of a Token or raw string."""
    if isinstance(token, str):
        return token
    if token.kind == TokenKind.STR:
        return token.str_value if token.str_value is not None else token.lexeme.strip('"')
    return token.lexeme


def decode_inp_bytes(raw: bytes) -> str:
    """Decode .inp/.out bytes using UTF-8 with Latin-1 fallback."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


_TWO_CHAR_OPS = frozenset({"==", "!=", "<=", ">=", "+=", "-=", "*=", "/=", "^=", ":=", "&&", "||"})
_SINGLE_CHAR_OPS = frozenset({"+", "-", "*", "/", "^", "=", "<", ">"})


_FLOAT_UNSIGNED_RE = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_FLOAT_SIGNED_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _scan_float_digits(text: str, pos: int, n: int, allow_sign: bool = False) -> tuple[str | None, int]:
    """Scan a float literal (optional sign, mantissa, optional exponent) starting at pos."""
    m = (_FLOAT_SIGNED_RE if allow_sign else _FLOAT_UNSIGNED_RE).match(text, pos, n)
    if m is None:
        return None, pos
    return m.group(0), m.end()


_LEX_STR_CACHE: OrderedDict[tuple[str, str], tuple[list[Token], str]] = OrderedDict()
_LEX_LARGE_CACHE: OrderedDict[tuple[str, str], tuple[list[Token], str]] = OrderedDict()


def tokenize_inp(
    source: PreprocessedInp | str | bytes | Path,
    source_name: str = "<inline>",
) -> tuple[list[Token], str]:
    """Tokenize a TOPAS .inp / .out / PreprocessedInp stream.

    Returns ``(tokens, normalized_text)`` where every ``Token`` carries exact
    character spans ``(start, end)`` into ``normalized_text``.
    """
    cache_key: tuple[str, str] | None = None
    line_map: list[LineMapping] = []
    if isinstance(source, Path):
        text = _normalize_newlines(decode_inp_bytes(source.read_bytes()))
        source_name = str(source)
    elif isinstance(source, bytes):
        text = _normalize_newlines(decode_inp_bytes(source))
    elif isinstance(source, str):
        tgt_cache = _LEX_LARGE_CACHE if len(source) >= 2048 else _LEX_STR_CACHE
        cached_hit = tgt_cache.get((source, source_name))
        if cached_hit is not None:
            tgt_cache.move_to_end((source, source_name))
            return cached_hit[0].copy(), cached_hit[1]
        text = _normalize_newlines(source)
        cache_key = (source, source_name)
    else:
        # Duck-typed PreprocessedInp
        text = _normalize_newlines(source.expanded_text)
        line_map = list(getattr(source, "line_map", ()))
        if getattr(source, "source_path", None) is not None:
            source_name = str(source.source_path)

    n_lm = len(line_map)
    origin: LineMapping | None = line_map[0] if n_lm >= 1 else None

    def _err_origin(orig: LineMapping | None, line_no: int) -> tuple[str, int, tuple[str, ...]]:
        if orig is not None:
            return orig.source_file, orig.source_line, orig.macro_trace
        return source_name, line_no, ()

    tokens: list[Token] = []
    n = len(text)
    i = 0
    line = 1
    line_start = 0

    while i < n:
        ch = text[i]

        if ch == "\n":
            line += 1
            i += 1
            line_start = i
            origin = line_map[line - 1] if line <= n_lm else None
            continue

        if ch == " " or ch == "\t":
            m_ws = _WS_HORIZ_RE.match(text, i)
            i = m_ws.end() if m_ws is not None else (i + 1)
            continue

        if ch.isspace():
            i += 1
            continue

        col = i - line_start + 1

        # Line comment: '...'
        if ch == "'":
            nl = text.find("\n", i + 1)
            if nl == -1:
                i = n
            else:
                i = nl
            continue

        # Nestable block comment: /* ... */
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            cmt_file, cmt_line, cmt_trace = _err_origin(origin, line)
            cmt_col = col
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text[i : i + 2] == "/*":
                    depth += 1
                    i += 2
                elif text[i : i + 2] == "*/":
                    depth -= 1
                    i += 2
                elif text[i] == "\n":
                    line += 1
                    i += 1
                    line_start = i
                    origin = line_map[line - 1] if line <= n_lm else None
                else:
                    i += 1
            if depth > 0:
                raise InpParseError(
                    "Unterminated block comment '/*'",
                    source_file=cmt_file,
                    source_line=cmt_line,
                    col=cmt_col,
                    macro_trace=cmt_trace,
                )
            continue

        # Quoted string literal "..." (TOPAS strings do not unescape \", so trailing '\' in Windows paths closes on '"')
        if ch == '"':
            j = i + 1
            while j < n and text[j] != '"' and text[j] != "\n":
                j += 1
            if j >= n or text[j] == "\n":
                src_file, src_line, m_trace = _err_origin(origin, line)
                raise InpParseError(
                    "Unterminated string literal",
                    source_file=src_file,
                    source_line=src_line,
                    col=col,
                    macro_trace=m_trace,
                )
            str_val = text[i + 1 : j]
            j += 1
            tokens.append(
                Token(
                    kind=TokenKind.STR,
                    lexeme=text[i:j],
                    start=i,
                    end=j,
                    line=line,
                    col=col,
                    origin=origin,
                    str_value=str_val,
                )
            )
            i = j
            continue

        # Numeric literal (plus optional .out backtick / _esd / _LIMIT_MIN|MAX_val suffixes)
        if ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit()):
            if ch != ".":
                m_nf = _NUM_FAST_RE.match(text, i)
                if m_nf is not None:
                    j_nf = m_nf.end()
                    lex_nf = text[i:j_nf]
                    try:
                        nv_nf = float(lex_nf)
                    except ValueError:
                        nv_nf = None
                    if nv_nf is not None:
                        tokens.append(
                            Token(
                                kind=TokenKind.NUM,
                                lexeme=lex_nf,
                                start=i,
                                end=j_nf,
                                line=line,
                                col=col,
                                origin=origin,
                                num_value=nv_nf,
                            )
                        )
                        i = j_nf
                        continue
            base_str, j = _scan_float_digits(text, i, n, allow_sign=False)
            assert base_str is not None
            if j < n and text[j] == ".":
                src_file, src_line, m_trace = _err_origin(origin, line)
                raise InpParseError(
                    f"Too many dots in numeric literal near {text[i : min(n, j + 5)]!r}",
                    source_file=src_file,
                    source_line=src_line,
                    col=col,
                    macro_trace=m_trace,
                )
            try:
                num_val = float(base_str)
            except ValueError as exc:
                src_file, src_line, m_trace = _err_origin(origin, line)
                raise InpParseError(
                    f"Invalid numeric literal {base_str!r}",
                    source_file=src_file,
                    source_line=src_line,
                    col=col,
                    macro_trace=m_trace,
                ) from exc

            has_backtick = False
            esd_val: float | None = None
            limit_kind: str | None = None
            limit_val: float | None = None
            limit_tag: str | None = None

            if j < n and text[j] == "`":
                has_backtick = True
                j += 1

            # Optional _<float> ESD (must not consume _LIMIT_...)
            if j < n and text[j] == "_" and not text.startswith("_LIMIT_", j):
                esd_str, j_next = _scan_float_digits(text, j + 1, n, allow_sign=False)
                if esd_str is not None:
                    try:
                        esd_val = float(esd_str)
                    except ValueError as exc:
                        src_file, src_line, m_trace = _err_origin(origin, line)
                        raise InpParseError(
                            f"Invalid ESD suffix {esd_str!r}",
                            source_file=src_file,
                            source_line=src_line,
                            col=col,
                            macro_trace=m_trace,
                        ) from exc
                    j = j_next

            # Optional _LIMIT_MIN_<val> or _LIMIT_MAX_<val>
            if j < n and (text.startswith("_LIMIT_MIN_", j) or text.startswith("_LIMIT_MAX_", j)):
                tag_start = j
                limit_kind = "MIN" if text.startswith("_LIMIT_MIN_", j) else "MAX"
                val_start = j + 11  # len("_LIMIT_MIN_")
                lim_str, j_next = _scan_float_digits(text, val_start, n, allow_sign=True)
                if lim_str is None:
                    src_file, src_line, m_trace = _err_origin(origin, line)
                    raise InpParseError(
                        f"Expected numeric value after {text[tag_start:val_start]!r}",
                        source_file=src_file,
                        source_line=src_line,
                        col=col,
                        macro_trace=m_trace,
                    )
                try:
                    limit_val = float(lim_str)
                except ValueError as exc:
                    src_file, src_line, m_trace = _err_origin(origin, line)
                    raise InpParseError(
                        f"Invalid limit value {lim_str!r}",
                        source_file=src_file,
                        source_line=src_line,
                        col=col,
                        macro_trace=m_trace,
                    ) from exc
                j = j_next
                limit_tag = text[tag_start:j]

            tokens.append(
                Token(
                    kind=TokenKind.NUM,
                    lexeme=text[i:j],
                    start=i,
                    end=j,
                    line=line,
                    col=col,
                    origin=origin,
                    num_value=num_val,
                    has_backtick=has_backtick,
                    esd=esd_val,
                    limit_kind=limit_kind,
                    limit_val=limit_val,
                    limit_tag=limit_tag,
                )
            )
            i = j
            continue

        # Identifiers: [A-Za-z_][A-Za-z0-9_$]* or $[A-Za-z_][A-Za-z0-9_$]*
        if ch.isalpha() or ch == "_" or (ch == "$" and i + 1 < n and (text[i + 1].isalpha() or text[i + 1] == "_")):
            m_id = _IDENT_CONT_RE.match(text, i + 1)
            j = m_id.end() if m_id is not None else (i + 1)
            tokens.append(
                Token(
                    kind=TokenKind.IDENT,
                    lexeme=text[i:j],
                    start=i,
                    end=j,
                    line=line,
                    col=col,
                    origin=origin,
                )
            )
            i = j
            continue

        # Two-character operators
        two = text[i : i + 2]
        if two in _TWO_CHAR_OPS:
            tokens.append(
                Token(
                    kind=TokenKind.OP,
                    lexeme=two,
                    start=i,
                    end=i + 2,
                    line=line,
                    col=col,
                    origin=origin,
                )
            )
            i += 2
            continue

        # Single-character operators and delimiters
        if ch in _SINGLE_CHAR_OPS:
            tokens.append(Token(TokenKind.OP, ch, i, i + 1, line, col, origin))
            i += 1
            continue
        skind = _SINGLE_CHAR_TOKEN_KINDS.get(ch)
        if skind is not None:
            tokens.append(Token(skind, ch, i, i + 1, line, col, origin))
            i += 1
            continue
        if ch == "\\":
            tokens.append(Token(TokenKind.BACKSLASH, ch, i, i + 1, line, col, origin))
            i += 1
            continue

        src_file, src_line, m_trace = _err_origin(origin, line)
        raise InpParseError(
            f"Unexpected character {ch!r}",
            source_file=src_file,
            source_line=src_line,
            col=col,
            macro_trace=m_trace,
        )

    eof_col = n - line_start + 1
    tokens.append(Token(TokenKind.EOF, "", n, n, line, eof_col, origin))
    if cache_key is not None:
        if len(cache_key[0]) >= 2048:
            if len(_LEX_LARGE_CACHE) >= 32:
                _LEX_LARGE_CACHE.popitem(last=False)
            _LEX_LARGE_CACHE[cache_key] = (tokens.copy(), text)
        else:
            if len(_LEX_STR_CACHE) >= 512:
                _LEX_STR_CACHE.popitem(last=False)
            _LEX_STR_CACHE[cache_key] = (tokens.copy(), text)
    elif len(text) >= 2048 and (text, "<inline>") not in _LEX_LARGE_CACHE:
        no_origin_tokens = [
            t
            if t.origin is None
            else Token(
                kind=t.kind,
                lexeme=t.lexeme,
                start=t.start,
                end=t.end,
                line=t.line,
                col=t.col,
                origin=None,
                num_value=t.num_value,
                str_value=t.str_value,
                has_backtick=t.has_backtick,
                esd=t.esd,
                limit_kind=t.limit_kind,
                limit_val=t.limit_val,
                limit_tag=t.limit_tag,
            )
            for t in tokens
        ]
        if len(_LEX_LARGE_CACHE) >= 32:
            _LEX_LARGE_CACHE.popitem(last=False)
        _LEX_LARGE_CACHE[(text, "<inline>")] = (no_origin_tokens, text)
    return tokens, text


__all__ = [
    "InpParseError",
    "String",
    "Token",
    "TokenKind",
    "decode_inp_bytes",
    "tokenize_inp",
]
