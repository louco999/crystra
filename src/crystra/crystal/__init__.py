"""Independent crystallographic symmetry, Wyckoff, scattering, and I/O package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from crystra.crystal.hkl import (
        HklTable,
        UnitCell,
        generate_hkls,
    )
    from crystra.crystal.io_formats import (
        CifModel,
        CifSite,
        PatternData,
        SingleCrystalData,
        cif_to_str_ast,
        parse_inline_xdd,
        read_cif,
        read_scr,
        read_xdd,
        write_cif_adps,
        write_cif_bonds_angles,
        write_cif_str,
        write_fcf,
        write_ticks,
    )
    from crystra.crystal.scattering import (
        AtomAnomOverride,
        ScatteringFactorProvider,
    )
    from crystra.crystal.structure_factor import (
        SiteModel,
        StructureFactorResult,
        compute_structure_factors,
    )
    from crystra.crystal.symmetry import (
        LatticeConstraints,
        MagSymOp,
        ShubnikovGroup,
        SpaceGroup,
        SymOp,
        cartesian_moment,
        crystal_axis_moment,
        format_sym_op_xyz,
        parse_hall_symbol,
        parse_sym_op,
    )
    from crystra.crystal.wyckoff import (
        AdpConstraintResult,
        MomentSymmetryResult,
        SiteSymmetryResult,
        constrain_adp,
        constrain_adp_pd,
        constrain_moment,
        constrain_site,
        enforce_adp_pd,
        mat_to_u6,
        periodic_diff,
        u6_to_mat,
        wrap_frac,
    )

_SUBMODULE_EXPORTS: dict[str, str] = {
    "AdpConstraintResult": "wyckoff",
    "AtomAnomOverride": "scattering",
    "CifModel": "io_formats",
    "CifSite": "io_formats",
    "HklTable": "hkl",
    "LatticeConstraints": "symmetry",
    "MagSymOp": "symmetry",
    "MomentSymmetryResult": "wyckoff",
    "PatternData": "io_formats",
    "ScatteringFactorProvider": "scattering",
    "ShubnikovGroup": "symmetry",
    "SingleCrystalData": "io_formats",
    "SiteModel": "structure_factor",
    "SiteSymmetryResult": "wyckoff",
    "SpaceGroup": "symmetry",
    "StructureFactorResult": "structure_factor",
    "SymOp": "symmetry",
    "UnitCell": "hkl",
    "cartesian_moment": "symmetry",
    "cif_to_str_ast": "io_formats",
    "compute_structure_factors": "structure_factor",
    "constrain_adp": "wyckoff",
    "constrain_adp_pd": "wyckoff",
    "constrain_moment": "wyckoff",
    "constrain_site": "wyckoff",
    "crystal_axis_moment": "symmetry",
    "enforce_adp_pd": "wyckoff",
    "format_sym_op_xyz": "symmetry",
    "generate_hkls": "hkl",
    "mat_to_u6": "wyckoff",
    "parse_hall_symbol": "symmetry",
    "parse_inline_xdd": "io_formats",
    "parse_sym_op": "symmetry",
    "periodic_diff": "wyckoff",
    "read_cif": "io_formats",
    "read_scr": "io_formats",
    "read_xdd": "io_formats",
    "u6_to_mat": "wyckoff",
    "wrap_frac": "wyckoff",
    "write_cif_adps": "io_formats",
    "write_cif_bonds_angles": "io_formats",
    "write_cif_str": "io_formats",
    "write_fcf": "io_formats",
    "write_ticks": "io_formats",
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
