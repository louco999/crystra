"""Core crystallographic analysis modules shipped in Crystra v0.1.0."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from crystra.modules.indexing import (
        DetectedPeak,
        IndexingConfig,
        IndexingEngine,
        IndexingError,
        IndexingResult,
        IndexingSolution,
        LpSearchEngine,
        LpSearchResult,
        PeakSearchEngine,
        handle_indexing,
        has_lp_search,
        validate_indexing_inp,
    )
    from crystra.modules.quant import (
        ElementalCompEntry,
        PhaseQuantResult,
        QuantCalculator,
        QuantError,
        QuantResult,
        QuantSummary,
        handle_quant,
    )
    from crystra.modules.single_crystal import (
        SingleCrystalDataset,
        SingleCrystalEngine,
        SingleCrystalResult,
        handle_single_crystal,
    )

_SUBMODULE_EXPORTS: dict[str, str] = {
    "DetectedPeak": "indexing",
    "IndexingConfig": "indexing",
    "IndexingEngine": "indexing",
    "IndexingError": "indexing",
    "IndexingResult": "indexing",
    "IndexingSolution": "indexing",
    "LpSearchEngine": "indexing",
    "LpSearchResult": "indexing",
    "PeakSearchEngine": "indexing",
    "handle_indexing": "indexing",
    "has_lp_search": "indexing",
    "validate_indexing_inp": "indexing",
    "ElementalCompEntry": "quant",
    "PhaseQuantResult": "quant",
    "QuantCalculator": "quant",
    "QuantError": "quant",
    "QuantResult": "quant",
    "QuantSummary": "quant",
    "handle_quant": "quant",
    "SingleCrystalDataset": "single_crystal",
    "SingleCrystalEngine": "single_crystal",
    "SingleCrystalResult": "single_crystal",
    "handle_single_crystal": "single_crystal",
}

__all__ = sorted(_SUBMODULE_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    sub = _SUBMODULE_EXPORTS.get(name)
    if sub is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f"{__name__}.{sub}")
    return getattr(mod, name)
