"""Compile-time preprocessor expression parser, evaluator, and parameter store.

Handles TOPAS ``#prm``, ``#m_prm``, ``#out``, ``#m_out``, ``#if``, ``#elseif``,
``#m_if``, ``#m_elseif``, ``#seed``, ``Constant(...)``, and ``Rand(...)``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Union

PrmValue = Union[float, str]


class PreprocessorError(Exception):
    """Error raised during .inp preprocessing or macro expansion."""

    def __init__(
        self,
        message: str,
        source_file: str | None = None,
        source_line: int | None = None,
    ) -> None:
        self.message = message
        self.source_file = source_file
        self.source_line = source_line
        if source_file and source_line is not None:
            formatted = f"{source_file}:{source_line}: {message}"
        elif source_file:
            formatted = f"{source_file}: {message}"
        else:
            formatted = message
        super().__init__(formatted)


def format_prm_value(val: PrmValue) -> str:
    """Format a compile-time parameter value for ``#out`` / ``#m_out`` emission."""
    if isinstance(val, str):
        return val
    if val == 0.0:
        return "0"
    return f"{val:.15g}"


def is_truthy(val: PrmValue) -> bool:
    """Return TOPAS compile-time truthiness for a numeric or string value."""
    if isinstance(val, str):
        return len(val) > 0
    return val != 0.0


# ---------------------------------------------------------------------------
# AST Nodes
# ---------------------------------------------------------------------------


class ExprNode:
    """Base class for compiled preprocessor expression AST nodes."""

    def eval(self, store: PrmStore, rng: random.Random) -> PrmValue:
        raise NotImplementedError


@dataclass
class LiteralNode(ExprNode):
    value: PrmValue

    def eval(self, store: PrmStore, rng: random.Random) -> PrmValue:
        return self.value


@dataclass
class VarNode(ExprNode):
    name: str
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, store: PrmStore, rng: random.Random) -> PrmValue:
        return store.eval_var(
            self.name,
            rng,
            source_file=self.source_file,
            source_line=self.source_line,
        )


@dataclass
class UnaryOpNode(ExprNode):
    op: str
    operand: ExprNode
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, store: PrmStore, rng: random.Random) -> PrmValue:
        val = self.operand.eval(store, rng)
        if isinstance(val, str):
            raise PreprocessorError(
                f"Cannot apply unary {self.op!r} to string {val!r}",
                self.source_file,
                self.source_line,
            )
        if self.op == "-":
            return -val
        if self.op == "+":
            return +val
        if self.op == "!":
            return 0.0 if is_truthy(val) else 1.0
        raise PreprocessorError(
            f"Unknown unary operator {self.op!r}",
            self.source_file,
            self.source_line,
        )


@dataclass
class BinaryOpNode(ExprNode):
    op: str
    left: ExprNode
    right: ExprNode
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, store: PrmStore, rng: random.Random) -> PrmValue:
        lv = self.left.eval(store, rng)
        rv = self.right.eval(store, rng)
        op = self.op

        if op == "==":
            if isinstance(lv, str) and isinstance(rv, str):
                return 1.0 if lv == rv else 0.0
            if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                return 1.0 if float(lv) == float(rv) else 0.0
            return 0.0
        if op == "!=":
            if isinstance(lv, str) and isinstance(rv, str):
                return 1.0 if lv != rv else 0.0
            if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                return 1.0 if float(lv) != float(rv) else 0.0
            return 1.0

        if isinstance(lv, str) and isinstance(rv, str):
            if op == "<":
                return 1.0 if lv < rv else 0.0
            if op == "<=":
                return 1.0 if lv <= rv else 0.0
            if op == ">":
                return 1.0 if lv > rv else 0.0
            if op == ">=":
                return 1.0 if lv >= rv else 0.0
            if op == "+":
                return lv + rv
            raise PreprocessorError(
                f"Operator {op!r} not supported on strings",
                self.source_file,
                self.source_line,
            )

        if isinstance(lv, str) or isinstance(rv, str):
            raise PreprocessorError(
                f"Cannot mix string and numeric values with {op!r}",
                self.source_file,
                self.source_line,
            )

        lf = float(lv)
        rf = float(rv)
        if op == "+":
            return lf + rf
        if op == "-":
            return lf - rf
        if op == "*":
            return lf * rf
        if op == "/":
            if rf == 0.0:
                raise PreprocessorError(
                    "Division by zero in preprocessor expression",
                    self.source_file,
                    self.source_line,
                )
            return lf / rf
        if op == "^":
            try:
                return math.pow(lf, rf)
            except (ValueError, OverflowError) as exc:
                raise PreprocessorError(
                    f"Invalid exponentiation {lf} ^ {rf}: {exc}",
                    self.source_file,
                    self.source_line,
                ) from exc
        if op == "<":
            return 1.0 if lf < rf else 0.0
        if op == "<=":
            return 1.0 if lf <= rf else 0.0
        if op == ">":
            return 1.0 if lf > rf else 0.0
        if op == ">=":
            return 1.0 if lf >= rf else 0.0

        raise PreprocessorError(
            f"Unknown binary operator {op!r}",
            self.source_file,
            self.source_line,
        )


@dataclass
class ConstantNode(ExprNode):
    """Evaluates its inner expression once and caches the result."""

    inner: ExprNode
    _cached: PrmValue | None = field(default=None, init=False, repr=False)

    def eval(self, store: PrmStore, rng: random.Random) -> PrmValue:
        if self._cached is None:
            self._cached = self.inner.eval(store, rng)
        return self._cached


def _require_num(val: PrmValue, func: str, src: str | None, line: int | None) -> float:
    if isinstance(val, str):
        raise PreprocessorError(f"{func}() requires numeric argument, got {val!r}", src, line)
    return float(val)


@dataclass
class CallNode(ExprNode):
    func: str
    args: list[ExprNode]
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, store: PrmStore, rng: random.Random) -> PrmValue:
        fn = self.func
        src = self.source_file
        line = self.source_line

        if fn == "If":
            if len(self.args) != 3:
                raise PreprocessorError("If() requires 3 arguments", src, line)
            cond = self.args[0].eval(store, rng)
            return self.args[1].eval(store, rng) if is_truthy(cond) else self.args[2].eval(store, rng)

        if fn == "And":
            if not self.args:
                raise PreprocessorError("And() requires at least 1 argument", src, line)
            for a in self.args:
                if not is_truthy(a.eval(store, rng)):
                    return 0.0
            return 1.0

        if fn == "Or":
            if not self.args:
                raise PreprocessorError("Or() requires at least 1 argument", src, line)
            for a in self.args:
                if is_truthy(a.eval(store, rng)):
                    return 1.0
            return 0.0

        vals = [a.eval(store, rng) for a in self.args]

        if fn == "Rand":
            if len(vals) != 2:
                raise PreprocessorError("Rand() requires 2 arguments", src, line)
            lo = _require_num(vals[0], fn, src, line)
            hi = _require_num(vals[1], fn, src, line)
            return rng.uniform(lo, hi)

        if fn == "Rand_Normal":
            if len(vals) != 2:
                raise PreprocessorError("Rand_Normal() requires 2 arguments", src, line)
            mu = _require_num(vals[0], fn, src, line)
            sigma = _require_num(vals[1], fn, src, line)
            return rng.gauss(mu, sigma)

        if fn == "Min":
            if not vals:
                raise PreprocessorError("Min() requires at least 1 argument", src, line)
            return min(_require_num(v, fn, src, line) for v in vals)

        if fn == "Max":
            if not vals:
                raise PreprocessorError("Max() requires at least 1 argument", src, line)
            return max(_require_num(v, fn, src, line) for v in vals)

        if fn == "Mod":
            if len(vals) != 2:
                raise PreprocessorError("Mod() requires 2 arguments", src, line)
            a = _require_num(vals[0], fn, src, line)
            b = _require_num(vals[1], fn, src, line)
            if b == 0.0:
                raise PreprocessorError("Mod() divisor cannot be zero", src, line)
            return a % b

        if fn == "Pow":
            if len(vals) != 2:
                raise PreprocessorError("Pow() requires 2 arguments", src, line)
            base = _require_num(vals[0], fn, src, line)
            exp = _require_num(vals[1], fn, src, line)
            try:
                return math.pow(base, exp)
            except (ValueError, OverflowError) as exc:
                raise PreprocessorError(
                    f"Pow({base}, {exp}) domain or overflow error: {exc}",
                    src,
                    line,
                ) from exc

        if fn in ("ArcTan2", "Atan2"):
            if len(vals) != 2:
                raise PreprocessorError(f"{fn}() requires 2 arguments", src, line)
            return math.atan2(_require_num(vals[0], fn, src, line), _require_num(vals[1], fn, src, line))

        # Single-argument math functions
        if len(vals) != 1:
            raise PreprocessorError(f"{fn}() requires 1 argument, got {len(vals)}", src, line)
        x = _require_num(vals[0], fn, src, line)

        try:
            if fn == "Abs":
                return abs(x)
            if fn == "Sqrt":
                if x < 0.0:
                    raise PreprocessorError("Sqrt() of negative number", src, line)
                return math.sqrt(x)
            if fn == "Sin":
                return math.sin(x)
            if fn == "Cos":
                return math.cos(x)
            if fn == "Tan":
                return math.tan(x)
            if fn in ("ArcSin", "Asin"):
                return math.asin(x)
            if fn in ("ArcCos", "Acos"):
                return math.acos(x)
            if fn in ("ArcTan", "Atan"):
                return math.atan(x)
            if fn == "Ln":
                if x <= 0.0:
                    raise PreprocessorError("Ln() of non-positive number", src, line)
                return math.log(x)
            if fn in ("Log", "Log10"):
                if x <= 0.0:
                    raise PreprocessorError(f"{fn}() of non-positive number", src, line)
                return math.log10(x)
            if fn == "Exp":
                return math.exp(x)
            if fn == "Round":
                return float(round(x))
            if fn == "Floor":
                return float(math.floor(x))
            if fn == "Ceil":
                return float(math.ceil(x))
            if fn == "Int":
                return float(int(x))
            if fn == "Sign":
                return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)
        except (ValueError, OverflowError) as exc:
            raise PreprocessorError(
                f"{fn}({x}) domain or overflow error: {exc}",
                src,
                line,
            ) from exc

        raise PreprocessorError(f"Unknown preprocessor function {fn!r}", src, line)


_BUILTIN_FUNCS = frozenset({
    "Constant",
    "Rand",
    "Rand_Normal",
    "And",
    "Or",
    "If",
    "Abs",
    "Sqrt",
    "Sin",
    "Cos",
    "Tan",
    "ArcSin",
    "Asin",
    "ArcCos",
    "Acos",
    "ArcTan",
    "Atan",
    "ArcTan2",
    "Atan2",
    "Ln",
    "Log",
    "Log10",
    "Exp",
    "Min",
    "Max",
    "Mod",
    "Round",
    "Floor",
    "Ceil",
    "Int",
    "Sign",
    "Pow",
})


# ---------------------------------------------------------------------------
# Parameter Store
# ---------------------------------------------------------------------------


class PrmStore:
    """Stores compile-time ``#prm`` (or macro-local ``#m_prm``) expressions."""

    def __init__(self) -> None:
        self._exprs: dict[str, ExprNode] = {}
        self._values: dict[str, PrmValue] = {}
        self._evaluating: set[str] = set()

    def define(self, name: str, expr: ExprNode, rng: random.Random) -> PrmValue:
        val = expr.eval(self, rng)
        self._exprs[name] = expr
        self._values[name] = val
        return val

    def has(self, name: str) -> bool:
        return name in self._exprs

    def eval_var(
        self,
        name: str,
        rng: random.Random,
        source_file: str | None = None,
        source_line: int | None = None,
    ) -> PrmValue:
        if name not in self._exprs:
            raise PreprocessorError(
                f"#prm [{name}] not defined",
                source_file=source_file,
                source_line=source_line,
            )
        if name in self._evaluating:
            raise PreprocessorError(
                f"Circular #prm reference involving [{name}]",
                source_file=source_file,
                source_line=source_line,
            )
        self._evaluating.add(name)
        try:
            val = self._exprs[name].eval(self, rng)
        finally:
            self._evaluating.discard(name)
        self._values[name] = val
        return val

    def snapshot(self) -> dict[str, PrmValue]:
        return dict(self._values)

    def clone(self) -> PrmStore:
        copy = PrmStore()
        copy._exprs = dict(self._exprs)
        copy._values = dict(self._values)
        copy._evaluating = set()
        return copy


# ---------------------------------------------------------------------------
# Lexer & Recursive-Descent Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tok:
    kind: str  # NUM, STR, IDENT, OP, LPAREN, RPAREN, COMMA, EOF
    val: str


def _tokenize_expr(
    text: str,
    source_file: str | None = None,
    source_line: int | None = None,
) -> list[_Tok]:
    toks: list[_Tok] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == '"':
            j = i + 1
            buf: list[str] = []
            while j < n and text[j] != '"':
                buf.append(text[j])
                j += 1
            if j >= n:
                raise PreprocessorError("Unterminated string in preprocessor expression", source_file, source_line)
            toks.append(_Tok("STR", "".join(buf)))
            i = j + 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit()):
            j = i
            if text[j] != ".":
                while j < n and text[j].isdigit():
                    j += 1
                if j < n and text[j] == ".":
                    j += 1
                    while j < n and text[j].isdigit():
                        j += 1
            else:
                j += 1
                while j < n and text[j].isdigit():
                    j += 1
            if j < n and text[j] in ("e", "E"):
                k = j + 1
                if k < n and text[k] in ("+", "-"):
                    k += 1
                if k < n and text[k].isdigit():
                    while k < n and text[k].isdigit():
                        k += 1
                    j = k
            toks.append(_Tok("NUM", text[i:j]))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in ("_", "$")):
                j += 1
            toks.append(_Tok("IDENT", text[i:j]))
            i = j
            continue
        if text[i : i + 2] in ("==", "!=", "<=", ">="):
            toks.append(_Tok("OP", text[i : i + 2]))
            i += 2
            continue
        if ch in ("+", "-", "*", "/", "^", "<", ">", "!"):
            toks.append(_Tok("OP", ch))
            i += 1
            continue
        if ch == "(":
            toks.append(_Tok("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            toks.append(_Tok("RPAREN", ")"))
            i += 1
            continue
        if ch == ",":
            toks.append(_Tok("COMMA", ","))
            i += 1
            continue
        raise PreprocessorError(
            f"Unexpected character {ch!r} in preprocessor expression: {text!r}",
            source_file,
            source_line,
        )
    toks.append(_Tok("EOF", ""))
    return toks


class _ExprParser:
    def __init__(
        self,
        toks: list[_Tok],
        source_file: str | None = None,
        source_line: int | None = None,
    ) -> None:
        self.toks = toks
        self.pos = 0
        self.source_file = source_file
        self.source_line = source_line

    @property
    def cur(self) -> _Tok:
        return self.toks[self.pos]

    def advance(self) -> _Tok:
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def parse(self) -> ExprNode:
        if self.cur.kind == "EOF":
            raise PreprocessorError("Empty preprocessor expression", self.source_file, self.source_line)
        node = self._parse_cmp()
        if self.cur.kind != "EOF":
            raise PreprocessorError(
                f"Unexpected token {self.cur.val!r} in preprocessor expression",
                self.source_file,
                self.source_line,
            )
        return node

    def _parse_cmp(self) -> ExprNode:
        left = self._parse_add()
        while self.cur.kind == "OP" and self.cur.val in ("==", "!=", "<", "<=", ">", ">="):
            op = self.advance().val
            right = self._parse_add()
            left = BinaryOpNode(op, left, right, self.source_file, self.source_line)
        return left

    def _parse_add(self) -> ExprNode:
        left = self._parse_mul()
        while self.cur.kind == "OP" and self.cur.val in ("+", "-"):
            op = self.advance().val
            right = self._parse_mul()
            left = BinaryOpNode(op, left, right, self.source_file, self.source_line)
        return left

    def _parse_mul(self) -> ExprNode:
        left = self._parse_unary()
        while True:
            if self.cur.kind == "OP" and self.cur.val in ("*", "/"):
                op = self.advance().val
                right = self._parse_unary()
                left = BinaryOpNode(op, left, right, self.source_file, self.source_line)
            elif self.cur.kind in ("NUM", "STR", "IDENT", "LPAREN"):
                # Implicit multiplication (e.g. `3 e`, `2 (x + 1)`)
                right = self._parse_unary()
                left = BinaryOpNode("*", left, right, self.source_file, self.source_line)
            else:
                break
        return left

    def _parse_unary(self) -> ExprNode:
        if self.cur.kind == "OP" and self.cur.val in ("+", "-", "!"):
            op = self.advance().val
            operand = self._parse_unary()
            return UnaryOpNode(op, operand, self.source_file, self.source_line)
        return self._parse_pow()

    def _parse_exponent(self) -> ExprNode:
        if self.cur.kind == "OP" and self.cur.val in ("+", "-", "!"):
            op = self.advance().val
            operand = self._parse_exponent()
            return UnaryOpNode(op, operand, self.source_file, self.source_line)
        return self._parse_primary()

    def _parse_pow(self) -> ExprNode:
        left = self._parse_primary()
        # TOPAS exponentiation `^` is left-associative
        while self.cur.kind == "OP" and self.cur.val == "^":
            self.advance()
            right = self._parse_exponent()
            left = BinaryOpNode("^", left, right, self.source_file, self.source_line)
        return left

    def _parse_primary(self) -> ExprNode:
        t = self.cur
        if t.kind == "NUM":
            self.advance()
            return LiteralNode(float(t.val))
        if t.kind == "STR":
            self.advance()
            return LiteralNode(t.val)
        if t.kind == "LPAREN":
            self.advance()
            node = self._parse_cmp()
            if self.cur.kind != "RPAREN":
                raise PreprocessorError("Missing ')' in preprocessor expression", self.source_file, self.source_line)
            self.advance()
            return node
        if t.kind == "IDENT":
            name = self.advance().val
            if name in _BUILTIN_FUNCS and self.cur.kind == "LPAREN":
                self.advance()
                args: list[ExprNode] = []
                if self.cur.kind != "RPAREN":
                    args.append(self._parse_cmp())
                    while self.cur.kind == "COMMA":
                        self.advance()
                        args.append(self._parse_cmp())
                if self.cur.kind != "RPAREN":
                    raise PreprocessorError(
                        f"Missing ')' in call to {name}()",
                        self.source_file,
                        self.source_line,
                    )
                self.advance()
                if name == "Constant":
                    if len(args) != 1:
                        raise PreprocessorError(
                            "Constant() requires 1 argument",
                            self.source_file,
                            self.source_line,
                        )
                    return ConstantNode(args[0])
                return CallNode(name, args, self.source_file, self.source_line)
            return VarNode(name, self.source_file, self.source_line)

        raise PreprocessorError(
            f"Unexpected token {t.val!r} in preprocessor expression",
            self.source_file,
            self.source_line,
        )


def parse_pre_expr(
    text: str,
    source_file: str | None = None,
    source_line: int | None = None,
) -> ExprNode:
    """Parse a compile-time preprocessor expression string into an AST node."""
    toks = _tokenize_expr(text, source_file=source_file, source_line=source_line)
    return _ExprParser(toks, source_file=source_file, source_line=source_line).parse()


def eval_pre_expr(
    text: str,
    store: PrmStore,
    rng: random.Random,
    source_file: str | None = None,
    source_line: int | None = None,
) -> PrmValue:
    """Parse and evaluate a compile-time preprocessor expression immediately."""
    node = parse_pre_expr(text, source_file=source_file, source_line=source_line)
    return node.eval(store, rng)
