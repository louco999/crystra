"""Public profile-simulator contract re-exporting ``PatternSimulator`` and simulation contexts."""

from __future__ import annotations

from crystra.physics.simulator import (
    PatternSimulationResult,
    PatternSimulator,
    PeakRecord,
    PhaseContext,
    PhaseProfile,
    XddContext,
    simulate_document,
)

__all__ = [
    "PatternSimulationResult",
    "PatternSimulator",
    "PeakRecord",
    "PhaseContext",
    "PhaseProfile",
    "XddContext",
    "simulate_document",
]
