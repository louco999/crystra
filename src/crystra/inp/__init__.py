"""TOPAS .inp preprocessing, macro expansion, AST parsing, CAS expressions, and output writing."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from crystra.inp.ast_nodes import (
        AstNode,
        BkgNode,
        ChargeFlippingNode,
        ConvNode,
        DIsNode,
        DirectiveNode,
        FitObjNode,
        HklIsNode,
        IndexingNode,
        InpDocument,
        LamNode,
        OutNode,
        OutRecordNode,
        ParamAttr,
        ParamDef,
        ParamTable,
        PeakTypeNode,
        RestraintNode,
        RigidNode,
        SiteNode,
        StrNode,
        TopNode,
        XddNode,
        XddScrNode,
        XoIsNode,
        get_default_bounds,
    )
    from crystra.inp.expr import (
        BUILTIN_FUNCS,
        RESERVED_PARAM_NAMES,
        BinaryOpNode,
        BlockExprNode,
        CallNode,
        ConstantNode,
        DefStmt,
        EvalContext,
        ExprEvalError,
        ExprNode,
        ExprParser,
        IfBlockStmt,
        LiteralNode,
        LocalFnStmt,
        ReturnStmt,
        ScopedExprNode,
        UnaryOpNode,
        UserFunction,
        VarNode,
        parse_cas_expr,
    )
    from crystra.inp.lexer import (
        InpParseError,
        String,
        Token,
        TokenKind,
        decode_inp_bytes,
        tokenize_inp,
    )
    from crystra.inp.out_writer import (
        OutWriteError,
        format_value_esd_v,
        render_inp_text,
        render_out_text,
        resolve_out_path,
        write_custom_outputs,
        write_out,
        write_prm_vals,
    )
    from crystra.inp.parser import parse_inp
    from crystra.inp.preprocessor import (
        LineMapping,
        PreprocessedInp,
        PreprocessorError,
        preprocess_inp,
    )

_SUBMODULE_EXPORTS: dict[str, str] = {
    # M1.2 Preprocessor
    "LineMapping": "preprocessor",
    "PreprocessedInp": "preprocessor",
    "PreprocessorError": "preprocessor",
    "preprocess_inp": "preprocessor",
    # M1.3 Lexer
    "InpParseError": "lexer",
    "String": "lexer",
    "Token": "lexer",
    "TokenKind": "lexer",
    "decode_inp_bytes": "lexer",
    "tokenize_inp": "lexer",
    # M1.3 CAS Expression Engine
    "BUILTIN_FUNCS": "expr",
    "BinaryOpNode": "expr",
    "BlockExprNode": "expr",
    "CallNode": "expr",
    "ConstantNode": "expr",
    "DefStmt": "expr",
    "EvalContext": "expr",
    "ExprEvalError": "expr",
    "ExprNode": "expr",
    "ExprParser": "expr",
    "IfBlockStmt": "expr",
    "LiteralNode": "expr",
    "LocalFnStmt": "expr",
    "RESERVED_PARAM_NAMES": "expr",
    "ReturnStmt": "expr",
    "ScopedExprNode": "expr",
    "UnaryOpNode": "expr",
    "UserFunction": "expr",
    "VarNode": "expr",
    "parse_cas_expr": "expr",
    # M1.3 AST & Parser
    "AstNode": "ast_nodes",
    "BkgNode": "ast_nodes",
    "ChargeFlippingNode": "ast_nodes",
    "ConvNode": "ast_nodes",
    "DIsNode": "ast_nodes",
    "DirectiveNode": "ast_nodes",
    "FitObjNode": "ast_nodes",
    "HklIsNode": "ast_nodes",
    "IndexingNode": "ast_nodes",
    "InpDocument": "ast_nodes",
    "LamNode": "ast_nodes",
    "OutNode": "ast_nodes",
    "OutRecordNode": "ast_nodes",
    "ParamAttr": "ast_nodes",
    "ParamDef": "ast_nodes",
    "ParamTable": "ast_nodes",
    "PeakTypeNode": "ast_nodes",
    "RestraintNode": "ast_nodes",
    "RigidNode": "ast_nodes",
    "SiteNode": "ast_nodes",
    "StrNode": "ast_nodes",
    "TopNode": "ast_nodes",
    "XddNode": "ast_nodes",
    "XddScrNode": "ast_nodes",
    "XoIsNode": "ast_nodes",
    "get_default_bounds": "ast_nodes",
    "parse_inp": "parser",
    # M1.4 Output Writer
    "OutWriteError": "out_writer",
    "format_value_esd_v": "out_writer",
    "render_inp_text": "out_writer",
    "render_out_text": "out_writer",
    "resolve_out_path": "out_writer",
    "write_custom_outputs": "out_writer",
    "write_out": "out_writer",
    "write_prm_vals": "out_writer",
}

__all__ = list(_SUBMODULE_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    submod = _SUBMODULE_EXPORTS.get(name)
    if submod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f"{__name__}.{submod}")
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
