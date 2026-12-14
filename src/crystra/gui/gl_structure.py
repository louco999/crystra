"""PyOpenGL 3D crystal structure, coordination polyhedra, magnetic moments & density cloud viewer."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np

from crystra.gui._gl_compat import bind_pyopengl_if_software

bind_pyopengl_if_software()

from OpenGL import GL as gl
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QFont, QMatrix4x4, QMouseEvent, QPainter, QVector3D, QWheelEvent
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from scipy.spatial import ConvexHull, QhullError

from crystra.crystal.hkl import UnitCell
from crystra.crystal.symmetry import SpaceGroup
from crystra.crystal.wyckoff import constrain_site
from crystra.data.registry import get_atom_visual
from crystra.inp.ast_nodes import AstNode, InpDocument, ParamDef, SiteNode, StrNode
from crystra.solver.runner import RefinementResult, StructureResult


# ---------------------------------------------------------------------------
# Pure-NumPy Geometry Mesh Builders (Zero GLUT / GLU dependency)
# ---------------------------------------------------------------------------


def _build_uv_sphere_mesh(stacks: int = 10, slices: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """Return `(vertices, normals)` of shape `(N, 3)` for a unit sphere using GL_TRIANGLES."""
    verts: list[tuple[float, float, float]] = []
    for i in range(stacks):
        phi0 = math.pi * (i / stacks - 0.5)
        phi1 = math.pi * ((i + 1) / stacks - 0.5)
        c0, s0 = math.cos(phi0), math.sin(phi0)
        c1, s1 = math.cos(phi1), math.sin(phi1)
        for j in range(slices):
            th0 = 2.0 * math.pi * (j / slices)
            th1 = 2.0 * math.pi * ((j + 1) / slices)
            ct0, st0 = math.cos(th0), math.sin(th0)
            ct1, st1 = math.cos(th1), math.sin(th1)

            p00 = (c0 * ct0, c0 * st0, s0)
            p10 = (c1 * ct0, c1 * st0, s1)
            p11 = (c1 * ct1, c1 * st1, s1)
            p01 = (c0 * ct1, c0 * st1, s0)

            if i > 0:
                verts.extend((p00, p10, p11))
            if i < stacks - 1:
                verts.extend((p00, p11, p01))

    arr = np.asarray(verts, dtype=np.float32)
    return arr, arr


def _build_unit_cylinder_mesh(slices: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return `(vertices, normals)` for a unit-radius cylinder along +Z in `[0, 1]`."""
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    for j in range(slices):
        th0 = 2.0 * math.pi * (j / slices)
        th1 = 2.0 * math.pi * ((j + 1) / slices)
        c0, s0 = math.cos(th0), math.sin(th0)
        c1, s1 = math.cos(th1), math.sin(th1)

        p00 = (c0, s0, 0.0)
        p01 = (c0, s0, 1.0)
        p11 = (c1, s1, 1.0)
        p10 = (c1, s1, 0.0)
        n0 = (c0, s0, 0.0)
        n1 = (c1, s1, 0.0)

        verts.extend((p00, p10, p11, p00, p11, p01))
        norms.extend((n0, n1, n1, n0, n1, n0))

    return np.asarray(verts, dtype=np.float32), np.asarray(norms, dtype=np.float32)


def _build_unit_cone_mesh(slices: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Return `(vertices, normals)` for a unit-radius cone along +Z from `0` to `1`."""
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    inv_len = 1.0 / math.sqrt(2.0)
    for j in range(slices):
        th0 = 2.0 * math.pi * (j / slices)
        th1 = 2.0 * math.pi * ((j + 1) / slices)
        thm = 0.5 * (th0 + th1)
        c0, s0 = math.cos(th0), math.sin(th0)
        c1, s1 = math.cos(th1), math.sin(th1)
        cm, sm = math.cos(thm), math.sin(thm)

        n0 = (c0 * inv_len, s0 * inv_len, inv_len)
        n1 = (c1 * inv_len, s1 * inv_len, inv_len)
        nm = (cm * inv_len, sm * inv_len, inv_len)
        verts.extend(((c0, s0, 0.0), (c1, s1, 0.0), (0.0, 0.0, 1.0)))
        norms.extend((n0, n1, nm))

        verts.extend(((0.0, 0.0, 0.0), (c1, s1, 0.0), (c0, s0, 0.0)))
        norms.extend(((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0)))

    return np.asarray(verts, dtype=np.float32), np.asarray(norms, dtype=np.float32)


_SPHERE_VERTS, _SPHERE_NORMS = _build_uv_sphere_mesh(10, 14)
_CYL_VERTS, _CYL_NORMS = _build_unit_cylinder_mesh(10)
_CONE_VERTS, _CONE_NORMS = _build_unit_cone_mesh(12)


# ---------------------------------------------------------------------------
# Crystal Scene Data Structures & Extraction Helpers
# ---------------------------------------------------------------------------


@dataclass
class AtomSiteVisual:
    label: str
    species: str
    frac: np.ndarray
    cart: np.ndarray
    rgb: tuple[float, float, float]
    radius: float
    covalent_radius: float
    is_boundary_copy: bool = False
    is_magnetic: bool = False
    mag_vec: np.ndarray | None = None


@dataclass
class BondVisual:
    p0: np.ndarray
    p1: np.ndarray
    rgb0: tuple[float, float, float]
    rgb1: tuple[float, float, float]


@dataclass
class PolyhedronVisual:
    triangles: np.ndarray  # (T, 3, 3)
    normals: np.ndarray  # (T, 3)
    edges: np.ndarray  # (E, 2, 3)
    rgba: tuple[float, float, float, float]


@dataclass
class CrystalVisualData:
    phase_idx: int
    phase_name: str
    space_group: str = "P 1"
    cell: UnitCell | None = None
    cell_vectors: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    atoms: list[AtomSiteVisual] = field(default_factory=list)
    bonds: list[BondVisual] = field(default_factory=list)
    polyhedra: list[PolyhedronVisual] = field(default_factory=list)
    cloud_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    cloud_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    bounding_radius: float = 5.0


def _eval_node_float(doc: InpDocument, node: AstNode, key: str, default: float) -> float:
    pdef = node.node_params.get(key)
    if not isinstance(pdef, ParamDef):
        raw = node.attrs.get(key)
        if isinstance(raw, (int, float)):
            return float(raw)
        return default
    if pdef.expr is not None:
        try:
            ctx = doc.make_eval_context(scope_node=pdef.owner_node or node)
            val = float(pdef.expr.eval_float(ctx))
            if math.isfinite(val):
                return val
        except Exception:
            pass
    return float(pdef.initial_value)


def _expand_fractional_with_boundaries(
    orbit: np.ndarray,
    tol: float = 1e-3,
) -> list[tuple[np.ndarray, bool]]:
    """Return unit-cell fractional points in `[0, 1)` plus periodic boundary mirrors at `1.0`."""
    wrapped = np.mod(orbit, 1.0)
    wrapped = np.where(np.isclose(wrapped, 1.0, atol=tol), 0.0, wrapped)

    pts: list[tuple[np.ndarray, bool]] = []
    seen: list[np.ndarray] = []

    def _add(pt: np.ndarray, is_copy: bool) -> None:
        for ex in seen:
            if float(np.linalg.norm(pt - ex)) < tol * 2.0:
                return
        seen.append(pt)
        pts.append((pt, is_copy))

    for row in wrapped:
        _add(row.copy(), False)
        shifts_per_axis = [
            (0.0, 1.0) if abs(float(row[ax])) < tol else (0.0,)
            for ax in range(3)
        ]
        for sx in shifts_per_axis[0]:
            for sy in shifts_per_axis[1]:
                for sz in shifts_per_axis[2]:
                    if sx == 0.0 and sy == 0.0 and sz == 0.0:
                        continue
                    _add(np.array([row[0] + sx, row[1] + sy, row[2] + sz], dtype=np.float64), True)
    return pts


_LIGAND_SPECIES: frozenset[str] = frozenset(
    {"O", "F", "Cl", "Br", "I", "S", "Se", "Te", "N", "P", "As", "C", "H", "B"}
)


def _compute_bonds_and_polyhedra(
    cell: UnitCell,
    atoms: list[AtomSiteVisual],
) -> tuple[list[BondVisual], list[PolyhedronVisual]]:
    """Find periodic-image bonds (`<= 1.25*(r1+r2)`) and coordination polyhedra."""
    if not atoms:
        return [], []

    L = cell.orthogonalization_matrix
    primary_atoms = [a for a in atoms if not a.is_boundary_copy]
    if not primary_atoms:
        primary_atoms = list(atoms)
    if len(primary_atoms) > 250:
        return [], []

    species_set = {a.species for a in primary_atoms}
    has_ligands = len(species_set & _LIGAND_SPECIES) > 0 and len(species_set - _LIGAND_SPECIES) > 0

    # Build 3x3x3 periodic image pool for neighbor search
    shifts = np.array(
        [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=np.float64,
    )
    shift_carts = shifts @ L.T  # (27, 3)

    img_carts: list[np.ndarray] = []
    img_atoms: list[AtomSiteVisual] = []
    for a in primary_atoms:
        for s_cart in shift_carts:
            img_carts.append(a.cart + s_cart)
            img_atoms.append(a)
    img_arr = np.vstack(img_carts) if img_carts else np.zeros((0, 3), dtype=np.float64)

    bonds: list[BondVisual] = []
    bond_keys: set[tuple[int, int, int]] = set()
    polyhedra: list[PolyhedronVisual] = []
    inv_L = np.linalg.inv(L)

    for at in atoms:
        if img_arr.shape[0] == 0:
            continue
        diffs = img_arr - at.cart[None, :]
        dists = np.linalg.norm(diffs, axis=1)
        neighbors: list[tuple[np.ndarray, AtomSiteVisual, float]] = []
        for idx_b, d_val in enumerate(dists):
            if d_val <= 0.3:
                continue
            nb = img_atoms[idx_b]
            # In ionic/mixed structures, avoid spurious cation-cation bonds across anions
            if has_ligands and (at.species not in _LIGAND_SPECIES) and (nb.species not in _LIGAND_SPECIES):
                continue
            cutoff = 1.25 * (at.covalent_radius + nb.covalent_radius)
            if d_val <= cutoff:
                nb_cart = img_arr[idx_b]
                neighbors.append((nb_cart, nb, float(d_val)))
                p_mid = 0.5 * (at.cart + nb_cart)
                mid_key = (
                    int(round(float(p_mid[0]) * 100.0)),
                    int(round(float(p_mid[1]) * 100.0)),
                    int(round(float(p_mid[2]) * 100.0)),
                )
                if mid_key not in bond_keys:
                    nb_frac = inv_L @ nb_cart
                    if np.all((nb_frac >= -0.25) & (nb_frac <= 1.25)):
                        bond_keys.add(mid_key)
                        bonds.append(BondVisual(p0=at.cart.copy(), p1=nb_cart.copy(), rgb0=at.rgb, rgb1=nb.rgb))

        # Coordination polyhedron around primary centers using first coordination shell
        if at.is_boundary_copy or not neighbors:
            continue
        if len(species_set) > 1 and at.species in _LIGAND_SPECIES:
            continue
        min_d = min(n[2] for n in neighbors)
        shell = [n for n in neighbors if n[2] <= min_d * 1.35]
        if 4 <= len(shell) <= 12:
            pts = np.vstack([n[0] for n in shell])
            try:
                hull = ConvexHull(pts)
                tris = pts[hull.simplices]  # (F, 3, 3)
                # Ensure outward normals relative to center
                v1 = tris[:, 1, :] - tris[:, 0, :]
                v2 = tris[:, 2, :] - tris[:, 0, :]
                norms = np.cross(v1, v2)
                n_len = np.linalg.norm(norms, axis=1, keepdims=True)
                norms = np.where(n_len > 1e-8, norms / np.maximum(n_len, 1e-8), 0.0)
                face_centers = np.mean(tris, axis=1)
                flip = np.sum(norms * (face_centers - at.cart[None, :]), axis=1) < 0.0
                if np.any(flip):
                    tris[flip, 1, :], tris[flip, 2, :] = (
                        tris[flip, 2, :].copy(),
                        tris[flip, 1, :].copy(),
                    )
                    norms[flip] *= -1.0

                edge_set: set[tuple[int, int]] = set()
                edge_list: list[tuple[np.ndarray, np.ndarray]] = []
                for s in hull.simplices:
                    for u, v in ((s[0], s[1]), (s[1], s[2]), (s[2], s[0])):
                        ek = (min(int(u), int(v)), max(int(u), int(v)))
                        if ek not in edge_set:
                            edge_set.add(ek)
                            edge_list.append((pts[ek[0]], pts[ek[1]]))
                edges_arr = (
                    np.asarray(edge_list, dtype=np.float64)
                    if edge_list
                    else np.zeros((0, 2, 3), dtype=np.float64)
                )
                rgba = (
                    float(at.rgb[0]),
                    float(at.rgb[1]),
                    float(at.rgb[2]),
                    0.32,
                )
                polyhedra.append(
                    PolyhedronVisual(
                        triangles=tris,
                        normals=norms,
                        edges=edges_arr,
                        rgba=rgba,
                    )
                )
            except QhullError:
                continue
            except Exception:
                continue

    return bonds, polyhedra


def _extract_density_cloud(
    cell: UnitCell | None,
    fourier_maps: Sequence[Any],
    cf_result: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract Cartesian point cloud + RGBA colors from FourierMapResult or ChargeFlippingResult."""
    grid: np.ndarray | None = None
    is_diff_map = False
    for fm in fourier_maps:
        dg = getattr(fm, "density_grid", None)
        if dg is not None:
            arr = np.asarray(dg, dtype=np.float64)
            if arr.ndim == 3 and arr.size > 0:
                grid = arr
                is_diff_map = "diff" in str(getattr(fm, "formula", "")).lower() or float(np.min(arr)) < -1e-6
                break

    if grid is None and cf_result is not None:
        dg = getattr(cf_result, "density_grid", None)
        if dg is not None:
            arr = np.asarray(dg, dtype=np.float64)
            if arr.ndim == 3 and arr.size > 0:
                grid = arr

    if grid is None or grid.size == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 4), dtype=np.float32)

    nx, ny, nz = grid.shape
    L = cell.orthogonalization_matrix if cell is not None else (np.eye(3, dtype=np.float64) * 5.0)
    rho_mean = float(np.mean(grid))
    rho_std = float(np.std(grid))
    rho_max = float(np.max(grid))
    rho_min = float(np.min(grid))

    pos_thr = max(rho_mean + 1.5 * rho_std, 0.35 * rho_max) if rho_max > 0.0 else rho_mean + rho_std
    pos_idx = np.argwhere(grid >= pos_thr)
    if pos_idx.shape[0] == 0 and rho_max > rho_min:
        pos_idx = np.argwhere(grid >= rho_mean + 0.5 * rho_std)

    pts_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []

    if pos_idx.shape[0] > 0:
        if pos_idx.shape[0] > 6000:
            step = max(1, pos_idx.shape[0] // 6000)
            pos_idx = pos_idx[::step]
        frac = np.column_stack(
            [pos_idx[:, 0] / float(nx), pos_idx[:, 1] / float(ny), pos_idx[:, 2] / float(nz)]
        )
        cart = frac @ L.T
        vals = grid[pos_idx[:, 0], pos_idx[:, 1], pos_idx[:, 2]]
        denom = max(rho_max - pos_thr, 1e-9)
        t = np.clip((vals - pos_thr) / denom, 0.0, 1.0)
        rgba = np.column_stack(
            [
                1.0 - 0.05 * t,
                0.85 - 0.55 * t,
                0.15 * (1.0 - t),
                0.35 + 0.55 * t,
            ]
        ).astype(np.float32)
        pts_list.append(cart)
        cols_list.append(rgba)

    if is_diff_map and rho_min < rho_mean - 2.0 * rho_std:
        neg_thr = min(rho_mean - 2.0 * rho_std, 0.4 * rho_min)
        neg_idx = np.argwhere(grid <= neg_thr)
        if neg_idx.shape[0] > 0:
            if neg_idx.shape[0] > 3000:
                step = max(1, neg_idx.shape[0] // 3000)
                neg_idx = neg_idx[::step]
            frac_n = np.column_stack(
                [neg_idx[:, 0] / float(nx), neg_idx[:, 1] / float(ny), neg_idx[:, 2] / float(nz)]
            )
            cart_n = frac_n @ L.T
            vals_n = grid[neg_idx[:, 0], neg_idx[:, 1], neg_idx[:, 2]]
            denom_n = max(neg_thr - rho_min, 1e-9)
            tn = np.clip((neg_thr - vals_n) / denom_n, 0.0, 1.0)
            rgba_n = np.column_stack(
                [
                    0.15 * (1.0 - tn),
                    0.75 - 0.35 * tn,
                    0.95 * np.ones_like(tn),
                    0.35 + 0.50 * tn,
                ]
            ).astype(np.float32)
            pts_list.append(cart_n)
            cols_list.append(rgba_n)

    if not pts_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 4), dtype=np.float32)
    return np.vstack(pts_list), np.vstack(cols_list)


def _build_crystal_from_structure_result(
    st: StructureResult,
    fourier_maps: Sequence[Any],
    cf_result: Any,
) -> CrystalVisualData:
    cell = st.cell_obj
    if cell is None and st.a is not None:
        cell = UnitCell(
            a=float(st.a),
            b=float(st.b or st.a),
            c=float(st.c or st.a),
            al=float(st.al or 90.0),
            be=float(st.be or 90.0),
            ga=float(st.ga or 90.0),
        )
    sg = st.sg_obj
    if sg is None:
        try:
            sg = SpaceGroup.from_symbol(st.sp_grp_char or "P 1")
        except Exception:
            sg = SpaceGroup.from_symbol("P 1")

    L = cell.orthogonalization_matrix if cell is not None else np.eye(3, dtype=np.float64) * 5.0
    center = 0.5 * (L[:, 0] + L[:, 1] + L[:, 2])
    atoms: list[AtomSiteVisual] = []

    for row in st.atoms:
        lbl = str(row.get("site", "X"))
        sp = str(row.get("atom", "X"))
        xyz = (float(row.get("x", 0.0)), float(row.get("y", 0.0)), float(row.get("z", 0.0)))
        vis = get_atom_visual(sp)
        rgb = (vis.rgb[0] / 255.0, vis.rgb[1] / 255.0, vis.rgb[2] / 255.0)
        cov_r = float(vis.covalent_radius or vis.atomic_radius or 1.1)
        disp_r = max(0.22, min(0.65, 0.30 * cov_r))

        is_mag = bool(row.get("is_magnetic", False))
        m_cart_raw = row.get("m_cartesian")
        m_crys_raw = row.get("m_crystal_axis")
        mag_vec: np.ndarray | None = None
        if is_mag:
            if m_cart_raw is not None and len(m_cart_raw) == 3:
                mv = np.asarray(m_cart_raw, dtype=np.float64)
                if float(np.linalg.norm(mv)) > 1e-6:
                    mag_vec = mv
            elif m_crys_raw is not None and len(m_crys_raw) == 3:
                mv = L @ np.asarray(m_crys_raw, dtype=np.float64)
                if float(np.linalg.norm(mv)) > 1e-6:
                    mag_vec = mv

        try:
            orbit = constrain_site(sg, xyz).orbit
        except Exception:
            orbit = np.asarray([xyz], dtype=np.float64)

        for frac_pt, is_copy in _expand_fractional_with_boundaries(orbit):
            cart_pt = L @ frac_pt
            atoms.append(
                AtomSiteVisual(
                    label=lbl,
                    species=sp,
                    frac=frac_pt,
                    cart=cart_pt,
                    rgb=rgb,
                    radius=disp_r,
                    covalent_radius=cov_r,
                    is_boundary_copy=is_copy,
                    is_magnetic=is_mag and (mag_vec is not None),
                    mag_vec=mag_vec.copy() if mag_vec is not None else None,
                )
            )

    bonds, polyhedra = _compute_bonds_and_polyhedra(cell, atoms) if cell is not None else ([], [])
    phase_fms = list(st.fourier_maps) if st.fourier_maps else list(fourier_maps)
    cloud_pts, cloud_cols = _extract_density_cloud(cell, phase_fms, cf_result)

    corners = np.array(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
        dtype=np.float64,
    ) @ L.T
    b_rad = max(3.0, float(np.max(np.linalg.norm(corners - center[None, :], axis=1))))

    return CrystalVisualData(
        phase_idx=int(st.phase_idx),
        phase_name=st.phase_name or f"Phase {st.phase_idx}",
        space_group=st.sp_grp_char or sg.hm_symbol,
        cell=cell,
        cell_vectors=L,
        center=center,
        atoms=atoms,
        bonds=bonds,
        polyhedra=polyhedra,
        cloud_points=cloud_pts,
        cloud_colors=cloud_cols,
        bounding_radius=b_rad,
    )


def extract_crystals_from_state(
    doc: InpDocument | None,
    result: RefinementResult | None = None,
    *,
    selected_indices: set[int] | None = None,
) -> list[CrystalVisualData]:
    """Extract 3D visual models from post-fit `RefinementResult` or pre-fit `InpDocument`."""
    crystals: list[CrystalVisualData] = []
    if result is not None and result.structures:
        fms = list(result.fourier_maps or [])
        cf_res = result.cf_result
        cand_idx = 0
        for st in result.structures:
            if st.is_dummy:
                continue
            if st.cell_obj is None and st.a is None:
                continue
            if selected_indices is not None and cand_idx not in selected_indices:
                cand_idx += 1
                continue
            cand_idx += 1
            phase_fms = [fm for fm in fms if getattr(fm, "phase_idx", None) == st.phase_idx] or fms
            crystals.append(_build_crystal_from_structure_result(st, phase_fms, cf_res))
        if crystals or selected_indices is not None and cand_idx > 0:
            return crystals

    # If charge flipping ran without a `str` block, still expose its density cloud
    if result is not None and result.cf_result is not None:
        dg = getattr(result.cf_result, "density_grid", None)
        if dg is not None and np.asarray(dg).ndim == 3 and np.asarray(dg).size > 0:
            cell_cf: UnitCell | None = None
            if doc is not None:
                for node in doc.root.iter_subtree():
                    if getattr(node, "node_type", "") == "charge_flipping":
                        a = _eval_node_float(doc, node, "a", 5.0)
                        b = _eval_node_float(doc, node, "b", a)
                        c = _eval_node_float(doc, node, "c", a)
                        al = _eval_node_float(doc, node, "al", 90.0)
                        be = _eval_node_float(doc, node, "be", 90.0)
                        ga = _eval_node_float(doc, node, "ga", 90.0)
                        try:
                            cell_cf = UnitCell(a=a, b=b, c=c, al=al, be=be, ga=ga)
                        except Exception:
                            cell_cf = UnitCell(5.0, 5.0, 5.0, 90.0, 90.0, 90.0)
                        break
            if cell_cf is None:
                cell_cf = UnitCell(5.0, 5.0, 5.0, 90.0, 90.0, 90.0)
            L = cell_cf.orthogonalization_matrix
            center = 0.5 * (L[:, 0] + L[:, 1] + L[:, 2])
            cloud_pts, cloud_cols = _extract_density_cloud(cell_cf, [], result.cf_result)
            crystals.append(
                CrystalVisualData(
                    phase_idx=0,
                    phase_name="Charge Flipping Map",
                    space_group="P 1",
                    cell=cell_cf,
                    cell_vectors=L,
                    center=center,
                    cloud_points=cloud_pts,
                    cloud_colors=cloud_cols,
                    bounding_radius=max(3.0, float(np.linalg.norm(center))),
                )
            )
            return crystals

    if doc is None:
        return []

    str_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, StrNode) and not n.is_dummy]
    for p_idx, snode in enumerate(str_nodes):
        if selected_indices is not None and p_idx not in selected_indices:
            continue
        try:
            a = _eval_node_float(doc, snode, "a", 5.0)
            b = _eval_node_float(doc, snode, "b", a)
            c = _eval_node_float(doc, snode, "c", a)
            al = _eval_node_float(doc, snode, "al", 90.0)
            be = _eval_node_float(doc, snode, "be", 90.0)
            ga = _eval_node_float(doc, snode, "ga", 90.0)
            if a <= 0.0 or b <= 0.0 or c <= 0.0:
                continue
            cell = UnitCell(a=a, b=b, c=c, al=al, be=be, ga=ga)
        except Exception:
            continue

        sg_sym = snode.space_group or "P 1"
        try:
            sg = SpaceGroup.from_symbol(sg_sym)
        except Exception:
            sg = SpaceGroup.from_symbol("P 1")

        L = cell.orthogonalization_matrix
        center = 0.5 * (L[:, 0] + L[:, 1] + L[:, 2])
        atoms: list[AtomSiteVisual] = []

        for ch in snode.children:
            if not isinstance(ch, SiteNode):
                continue
            x = _eval_node_float(doc, ch, "x", 0.0)
            y = _eval_node_float(doc, ch, "y", 0.0)
            z = _eval_node_float(doc, ch, "z", 0.0)
            sp = ch.occupancies[0][0] if ch.occupancies else "X"
            lbl = ch.site_name or sp
            vis = get_atom_visual(sp)
            rgb = (vis.rgb[0] / 255.0, vis.rgb[1] / 255.0, vis.rgb[2] / 255.0)
            cov_r = float(vis.covalent_radius or vis.atomic_radius or 1.1)
            disp_r = max(0.22, min(0.65, 0.30 * cov_r))

            mlx = _eval_node_float(doc, ch, "mlx", 0.0)
            mly = _eval_node_float(doc, ch, "mly", 0.0)
            mlz = _eval_node_float(doc, ch, "mlz", 0.0)
            mag_raw = L @ np.array([mlx, mly, mlz], dtype=np.float64)
            is_mag = float(np.linalg.norm(mag_raw)) > 1e-6

            try:
                orbit = constrain_site(sg, (x, y, z)).orbit
            except Exception:
                orbit = np.asarray([(x, y, z)], dtype=np.float64)

            for frac_pt, is_copy in _expand_fractional_with_boundaries(orbit):
                cart_pt = L @ frac_pt
                atoms.append(
                    AtomSiteVisual(
                        label=lbl,
                        species=sp,
                        frac=frac_pt,
                        cart=cart_pt,
                        rgb=rgb,
                        radius=disp_r,
                        covalent_radius=cov_r,
                        is_boundary_copy=is_copy,
                        is_magnetic=is_mag,
                        mag_vec=mag_raw.copy() if is_mag else None,
                    )
                )

        bonds, polyhedra = _compute_bonds_and_polyhedra(cell, atoms)
        corners = np.array(
            [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
            dtype=np.float64,
        ) @ L.T
        b_rad = max(3.0, float(np.max(np.linalg.norm(corners - center[None, :], axis=1))))
        crystals.append(
            CrystalVisualData(
                phase_idx=p_idx,
                phase_name=snode.phase_name or f"Phase {p_idx}",
                space_group=sg_sym,
                cell=cell,
                cell_vectors=L,
                center=center,
                atoms=atoms,
                bonds=bonds,
                polyhedra=polyhedra,
                bounding_radius=b_rad,
            )
        )

    return crystals


# ---------------------------------------------------------------------------
# OpenGL 3D Structure Widget & Panel
# ---------------------------------------------------------------------------


class StructureGLWidget(QOpenGLWidget):
    """Pure PyOpenGL + NumPy 3D crystal structure renderer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("structure_gl_widget")
        self.setMinimumSize(320, 240)

        self._crystal: CrystalVisualData | None = None
        self._show_cell: bool = True
        self._show_atoms: bool = True
        self._show_bonds: bool = True
        self._show_labels: bool = True
        self._show_polyhedra: bool = True
        self._show_magnetic: bool = True
        self._show_cloud: bool = True

        self._yaw: float = 35.0
        self._pitch: float = 24.0
        self._distance: float = 16.0
        self._pan: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_pos: QPoint | None = None
        self._drag_mode: str | None = None

    def set_crystal(self, crystal: CrystalVisualData | None) -> None:
        self._crystal = crystal
        if crystal is not None:
            self._distance = max(7.0, float(crystal.bounding_radius) * 2.55)
        else:
            self._distance = 14.0
        self._pan = np.zeros(3, dtype=np.float64)
        self.update()

    def reset_camera(self) -> None:
        self._yaw = 35.0
        self._pitch = 24.0
        self._pan = np.zeros(3, dtype=np.float64)
        if self._crystal is not None:
            self._distance = max(7.0, float(self._crystal.bounding_radius) * 2.55)
        else:
            self._distance = 14.0
        self.update()

    def set_show_cell(self, visible: bool) -> None:
        self._show_cell = bool(visible)
        self.update()

    def set_show_atoms(self, visible: bool) -> None:
        self._show_atoms = bool(visible)
        self.update()

    def set_show_bonds(self, visible: bool) -> None:
        self._show_bonds = bool(visible)
        self.update()

    def set_show_labels(self, visible: bool) -> None:
        self._show_labels = bool(visible)
        self.update()

    def set_show_polyhedra(self, visible: bool) -> None:
        self._show_polyhedra = bool(visible)
        self.update()

    def set_show_magnetic(self, visible: bool) -> None:
        self._show_magnetic = bool(visible)
        self.update()

    def set_show_cloud(self, visible: bool) -> None:
        self._show_cloud = bool(visible)
        self.update()

    # ------------------------------------------------------------------
    # Mouse Orbit / Pan / Zoom
    # ------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_pos = event.position().toPoint()
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = "orbit"
        elif event.button() == Qt.MouseButton.RightButton:
            self._drag_mode = "pan"
        else:
            self._drag_mode = None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_pos is None or self._drag_mode is None:
            super().mouseMoveEvent(event)
            return
        cur = event.position().toPoint()
        dx = float(cur.x() - self._last_pos.x())
        dy = float(cur.y() - self._last_pos.y())
        self._last_pos = cur
        if self._drag_mode == "orbit":
            self._yaw = (self._yaw + dx * 0.45) % 360.0
            self._pitch = max(-89.0, min(89.0, self._pitch + dy * 0.45))
            self.update()
        elif self._drag_mode == "pan":
            scale = max(0.005, self._distance * 0.002)
            yaw_r = math.radians(self._yaw)
            right = np.array([-math.sin(yaw_r), math.cos(yaw_r), 0.0], dtype=np.float64)
            up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            self._pan = self._pan - right * (dx * scale) + up * (dy * scale)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_mode = None
        self._last_pos = None
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            factor = 0.9 if delta > 0 else 1.11
            self._distance = max(2.0, min(200.0, self._distance * factor))
            self.update()
        super().wheelEvent(event)

    # ------------------------------------------------------------------
    # OpenGL Lifecycle & Drawing
    # ------------------------------------------------------------------

    def _compute_camera_matrices(self) -> tuple[QMatrix4x4, QMatrix4x4]:
        w = max(1, self.width())
        h = max(1, self.height())
        proj = QMatrix4x4()
        proj.perspective(40.0, float(w) / float(h), 0.1, 500.0)

        target = (
            self._crystal.center + self._pan
            if self._crystal is not None
            else self._pan
        )
        yaw_r = math.radians(self._yaw)
        pitch_r = math.radians(self._pitch)
        cx = math.cos(pitch_r) * math.cos(yaw_r)
        cy = math.cos(pitch_r) * math.sin(yaw_r)
        cz = math.sin(pitch_r)
        eye = target + self._distance * np.array([cx, cy, cz], dtype=np.float64)

        mv = QMatrix4x4()
        mv.lookAt(
            QVector3D(float(eye[0]), float(eye[1]), float(eye[2])),
            QVector3D(float(target[0]), float(target[1]), float(target[2])),
            QVector3D(0.0, 0.0, 1.0),
        )
        return proj, mv

    def initializeGL(self) -> None:
        try:
            gl.glClearColor(0.11, 0.13, 0.17, 1.0)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glEnable(gl.GL_NORMALIZE)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glShadeModel(gl.GL_SMOOTH)

            gl.glEnable(gl.GL_LIGHT0)
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_AMBIENT, [0.35, 0.35, 0.38, 1.0])
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, [0.85, 0.85, 0.85, 1.0])
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_SPECULAR, [0.45, 0.45, 0.45, 1.0])
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, [15.0, 20.0, 25.0, 0.0])

            gl.glEnable(gl.GL_COLOR_MATERIAL)
            gl.glColorMaterial(gl.GL_FRONT_AND_BACK, gl.GL_AMBIENT_AND_DIFFUSE)
        except Exception:
            pass

    def resizeGL(self, w: int, h: int) -> None:
        try:
            dpr = float(self.devicePixelRatioF())
            gl.glViewport(0, 0, max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
        except Exception:
            pass

    @staticmethod
    def _draw_mesh(verts: np.ndarray, norms: np.ndarray) -> None:
        gl.glBegin(gl.GL_TRIANGLES)
        for i in range(verts.shape[0]):
            nx, ny, nz = float(norms[i, 0]), float(norms[i, 1]), float(norms[i, 2])
            vx, vy, vz = float(verts[i, 0]), float(verts[i, 1]), float(verts[i, 2])
            gl.glNormal3f(nx, ny, nz)
            gl.glVertex3f(vx, vy, vz)
        gl.glEnd()

    @classmethod
    def _draw_sphere(cls, center: np.ndarray, radius: float, rgb: tuple[float, float, float]) -> None:
        gl.glPushMatrix()
        gl.glTranslatef(float(center[0]), float(center[1]), float(center[2]))
        gl.glScalef(float(radius), float(radius), float(radius))
        gl.glColor3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))
        cls._draw_mesh(_SPHERE_VERTS, _SPHERE_NORMS)
        gl.glPopMatrix()

    @classmethod
    def _draw_oriented_segment(
        cls,
        p0: np.ndarray,
        p1: np.ndarray,
        radius: float,
        rgb: tuple[float, float, float],
        *,
        mesh_verts: np.ndarray,
        mesh_norms: np.ndarray,
    ) -> None:
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length <= 1e-6:
            return
        d = vec / length
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dot = max(-1.0, min(1.0, float(np.dot(z_axis, d))))
        gl.glPushMatrix()
        gl.glTranslatef(float(p0[0]), float(p0[1]), float(p0[2]))
        if dot < -0.9999:
            gl.glRotatef(180.0, 1.0, 0.0, 0.0)
        elif dot < 0.9999:
            axis = np.cross(z_axis, d)
            ang = math.degrees(math.acos(dot))
            gl.glRotatef(float(ang), float(axis[0]), float(axis[1]), float(axis[2]))
        gl.glScalef(float(radius), float(radius), float(length))
        gl.glColor3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))
        cls._draw_mesh(mesh_verts, mesh_norms)
        gl.glPopMatrix()

    @classmethod
    def _draw_arrow(
        cls,
        origin: np.ndarray,
        vec: np.ndarray,
        rgb: tuple[float, float, float],
    ) -> None:
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            return
        d = vec / norm
        arrow_len = max(1.0, min(2.2, 1.3 * norm))
        shaft_end = origin + d * (arrow_len * 0.72)
        tip_end = origin + d * arrow_len
        cls._draw_oriented_segment(
            origin,
            shaft_end,
            0.09,
            rgb,
            mesh_verts=_CYL_VERTS,
            mesh_norms=_CYL_NORMS,
        )
        cls._draw_oriented_segment(
            shaft_end,
            tip_end,
            0.20,
            rgb,
            mesh_verts=_CONE_VERTS,
            mesh_norms=_CONE_NORMS,
        )

    def _draw_reference_axes_and_grid(self, show_grid: bool) -> None:
        gl.glDisable(gl.GL_LIGHTING)
        if show_grid:
            gl.glLineWidth(1.0)
            gl.glColor4f(0.28, 0.32, 0.38, 0.45)
            gl.glBegin(gl.GL_LINES)
            for k in range(-4, 5):
                kf = float(k)
                gl.glVertex3f(kf, -4.0, 0.0)
                gl.glVertex3f(kf, 4.0, 0.0)
                gl.glVertex3f(-4.0, kf, 0.0)
                gl.glVertex3f(4.0, kf, 0.0)
            gl.glEnd()

        # Always draw RGB coordinate axes so framebuffer is always non-uniform & oriented
        gl.glLineWidth(2.4)
        axis_len = 2.6
        gl.glBegin(gl.GL_LINES)
        gl.glColor3f(0.95, 0.25, 0.25)
        gl.glVertex3f(0.0, 0.0, 0.0)
        gl.glVertex3f(axis_len, 0.0, 0.0)

        gl.glColor3f(0.25, 0.90, 0.35)
        gl.glVertex3f(0.0, 0.0, 0.0)
        gl.glVertex3f(0.0, axis_len, 0.0)

        gl.glColor3f(0.30, 0.55, 0.98)
        gl.glVertex3f(0.0, 0.0, 0.0)
        gl.glVertex3f(0.0, 0.0, axis_len)
        gl.glEnd()
        gl.glLineWidth(1.0)

    def _draw_unit_cell_box(self, L: np.ndarray) -> None:
        a_v, b_v, c_v = L[:, 0], L[:, 1], L[:, 2]
        o = np.zeros(3, dtype=np.float64)
        c000 = o
        c100 = a_v
        c010 = b_v
        c001 = c_v
        c110 = a_v + b_v
        c101 = a_v + c_v
        c011 = b_v + c_v
        c111 = a_v + b_v + c_v

        gl.glDisable(gl.GL_LIGHTING)
        gl.glLineWidth(1.8)
        gl.glBegin(gl.GL_LINES)
        # Highlight a (red), b (green), c (blue) basis edges from origin
        for end_pt, col in (
            (c100, (0.95, 0.30, 0.30)),
            (c010, (0.30, 0.92, 0.40)),
            (c001, (0.35, 0.60, 0.98)),
        ):
            gl.glColor3f(*col)
            gl.glVertex3f(float(c000[0]), float(c000[1]), float(c000[2]))
            gl.glVertex3f(float(end_pt[0]), float(end_pt[1]), float(end_pt[2]))

        gl.glColor3f(0.82, 0.85, 0.90)
        for p, q in (
            (c100, c110), (c100, c101),
            (c010, c110), (c010, c011),
            (c001, c101), (c001, c011),
            (c110, c111), (c101, c111), (c011, c111),
        ):
            gl.glVertex3f(float(p[0]), float(p[1]), float(p[2]))
            gl.glVertex3f(float(q[0]), float(q[1]), float(q[2]))
        gl.glEnd()
        gl.glLineWidth(1.0)

    def _project_point(
        self,
        pt: np.ndarray,
        mvp: QMatrix4x4,
        w: int,
        h: int,
    ) -> tuple[float, float] | None:
        clip = mvp * QVector3D(float(pt[0]), float(pt[1]), float(pt[2]))
        if not (-1.0 <= clip.z() <= 1.0):
            return None
        sx = (clip.x() * 0.5 + 0.5) * w
        sy = (1.0 - (clip.y() * 0.5 + 0.5)) * h
        if 0.0 <= sx <= w and 0.0 <= sy <= h:
            return float(sx), float(sy)
        return None

    def paintGL(self) -> None:
        if self.width() <= 0 or self.height() <= 0:
            return

        painter: QPainter | None = None
        try:
            proj, mv = self._compute_camera_matrices()
            mvp = proj * mv

            painter = QPainter(self)
            painter.beginNativePainting()
            pushed = False
            try:
                gl.glPushAttrib(gl.GL_ALL_ATTRIB_BITS)
                gl.glMatrixMode(gl.GL_PROJECTION)
                gl.glPushMatrix()
                gl.glMatrixMode(gl.GL_MODELVIEW)
                gl.glPushMatrix()
                pushed = True

                gl.glClearColor(0.11, 0.13, 0.17, 1.0)
                gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
                gl.glEnable(gl.GL_DEPTH_TEST)
                gl.glEnable(gl.GL_BLEND)
                gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

                gl.glMatrixMode(gl.GL_PROJECTION)
                gl.glLoadMatrixf(np.asarray(proj.data(), dtype=np.float32))
                gl.glMatrixMode(gl.GL_MODELVIEW)
                gl.glLoadMatrixf(np.asarray(mv.data(), dtype=np.float32))

                cryst = self._crystal
                self._draw_reference_axes_and_grid(show_grid=(cryst is None))

                if cryst is not None:
                    if self._show_cell and cryst.cell is not None:
                        self._draw_unit_cell_box(cryst.cell_vectors)

                    if self._show_bonds and cryst.bonds:
                        gl.glEnable(gl.GL_LIGHTING)
                        for b in cryst.bonds:
                            mid = 0.5 * (b.p0 + b.p1)
                            self._draw_oriented_segment(
                                b.p0,
                                mid,
                                0.08,
                                b.rgb0,
                                mesh_verts=_CYL_VERTS,
                                mesh_norms=_CYL_NORMS,
                            )
                            self._draw_oriented_segment(
                                mid,
                                b.p1,
                                0.08,
                                b.rgb1,
                                mesh_verts=_CYL_VERTS,
                                mesh_norms=_CYL_NORMS,
                            )

                    if self._show_atoms and cryst.atoms:
                        gl.glEnable(gl.GL_LIGHTING)
                        for at in cryst.atoms:
                            self._draw_sphere(at.cart, at.radius, at.rgb)

                    if self._show_magnetic and cryst.atoms:
                        gl.glEnable(gl.GL_LIGHTING)
                        for at in cryst.atoms:
                            if at.is_magnetic and at.mag_vec is not None:
                                self._draw_arrow(at.cart, at.mag_vec, (1.0, 0.55, 0.08))

                    if self._show_polyhedra and cryst.polyhedra:
                        gl.glEnable(gl.GL_LIGHTING)
                        gl.glDepthMask(gl.GL_FALSE)
                        for poly in cryst.polyhedra:
                            r, g, b_c, a = poly.rgba
                            gl.glColor4f(r, g, b_c, a)
                            gl.glBegin(gl.GL_TRIANGLES)
                            for ti in range(poly.triangles.shape[0]):
                                nx, ny, nz = poly.normals[ti]
                                gl.glNormal3f(float(nx), float(ny), float(nz))
                                for vi in range(3):
                                    vx, vy, vz = poly.triangles[ti, vi]
                                    gl.glVertex3f(float(vx), float(vy), float(vz))
                            gl.glEnd()

                            gl.glDisable(gl.GL_LIGHTING)
                            gl.glLineWidth(1.2)
                            gl.glColor4f(r, g, b_c, 0.78)
                            gl.glBegin(gl.GL_LINES)
                            for ei in range(poly.edges.shape[0]):
                                p_a, p_b = poly.edges[ei, 0], poly.edges[ei, 1]
                                gl.glVertex3f(float(p_a[0]), float(p_a[1]), float(p_a[2]))
                                gl.glVertex3f(float(p_b[0]), float(p_b[1]), float(p_b[2]))
                            gl.glEnd()
                            gl.glEnable(gl.GL_LIGHTING)
                        gl.glDepthMask(gl.GL_TRUE)

                    if self._show_cloud and cryst.cloud_points.shape[0] > 0:
                        gl.glDisable(gl.GL_LIGHTING)
                        gl.glPointSize(4.5)
                        gl.glBegin(gl.GL_POINTS)
                        pts = cryst.cloud_points
                        cols = cryst.cloud_colors
                        for idx in range(pts.shape[0]):
                            gl.glColor4f(
                                float(cols[idx, 0]),
                                float(cols[idx, 1]),
                                float(cols[idx, 2]),
                                float(cols[idx, 3]),
                            )
                            gl.glVertex3f(
                                float(pts[idx, 0]),
                                float(pts[idx, 1]),
                                float(pts[idx, 2]),
                            )
                        gl.glEnd()
                        gl.glPointSize(1.0)
            finally:
                if pushed:
                    gl.glMatrixMode(gl.GL_MODELVIEW)
                    gl.glPopMatrix()
                    gl.glMatrixMode(gl.GL_PROJECTION)
                    gl.glPopMatrix()
                    gl.glPopAttrib()
                gl.glDisable(gl.GL_DEPTH_TEST)
                gl.glDisable(gl.GL_LIGHTING)
                gl.glDisable(gl.GL_CULL_FACE)
                gl.glMatrixMode(gl.GL_MODELVIEW)
                painter.endNativePainting()

            # 2D crisp atom & axis labels via QPainter
            if self._show_labels:
                w, h = self.width(), self.height()
                font = QFont("Segoe UI", 8)
                painter.setFont(font)
                for lbl_txt, pos_3d, col in (
                    ("X", np.array([2.8, 0.0, 0.0]), QColor(245, 90, 90)),
                    ("Y", np.array([0.0, 2.8, 0.0]), QColor(90, 235, 110)),
                    ("Z", np.array([0.0, 0.0, 2.8]), QColor(100, 165, 250)),
                ):
                    xy = self._project_point(pos_3d, mvp, w, h)
                    if xy is not None:
                        painter.setPen(col)
                        painter.drawText(int(xy[0]) + 2, int(xy[1]) - 2, lbl_txt)

                if self._crystal is not None and self._crystal.atoms:
                    painter.setPen(QColor(235, 240, 248))
                    drawn = 0
                    for at in self._crystal.atoms:
                        if at.is_boundary_copy or drawn >= 64:
                            continue
                        xy = self._project_point(at.cart, mvp, w, h)
                        if xy is not None:
                            painter.drawText(int(xy[0]) + 6, int(xy[1]) - 4, at.label)
                            drawn += 1
        except Exception:
            pass
        finally:
            if painter is not None and painter.isActive():
                painter.end()


class Structure3DPanel(QWidget):
    """3D Crystal Structure panel with phase selector and layer visibility checkboxes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("structure_3d_widget")
        self.setWindowTitle("3D Structure")

        self._crystals: list[CrystalVisualData | None] = []
        self._lazy_doc: InpDocument | None = None
        self._lazy_result: RefinementResult | None = None
        self._pending_show_sync: bool = False
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        row1.addWidget(QLabel("Phase:", self))
        self.phase_combo = QComboBox(self)
        self.phase_combo.setObjectName("structure_phase_combo")
        self.phase_combo.currentIndexChanged.connect(self._on_phase_changed)
        row1.addWidget(self.phase_combo)

        self.btn_reset_view = QPushButton("Reset View", self)
        self.btn_reset_view.setObjectName("btn_reset_3d_view")
        row1.addWidget(self.btn_reset_view)

        self.info_label = QLabel("Empty structure (reference axes)", self)
        self.info_label.setObjectName("structure_info_label")
        row1.addWidget(self.info_label, 1)
        root.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.chk_cell = QCheckBox("Show Unit Cell", self)
        self.chk_cell.setObjectName("chk_show_cell")
        self.chk_cell.setChecked(True)

        self.chk_atoms = QCheckBox("Show Atoms", self)
        self.chk_atoms.setObjectName("chk_show_atoms")
        self.chk_atoms.setChecked(True)

        self.chk_bonds = QCheckBox("Show Bonds", self)
        self.chk_bonds.setObjectName("chk_show_bonds")
        self.chk_bonds.setChecked(True)

        self.chk_labels = QCheckBox("Show Labels", self)
        self.chk_labels.setObjectName("chk_show_labels")
        self.chk_labels.setChecked(True)

        self.chk_polyhedra = QCheckBox("Show Polyhedra", self)
        self.chk_polyhedra.setObjectName("chk_show_polyhedra")
        self.chk_polyhedra.setChecked(True)

        self.chk_magnetic = QCheckBox("Show Magnetic", self)
        self.chk_magnetic.setObjectName("chk_show_magnetic")
        self.chk_magnetic.setChecked(True)

        self.chk_cloud = QCheckBox("Show Cloud", self)
        self.chk_cloud.setObjectName("chk_show_cloud")
        self.chk_cloud.setChecked(True)

        for chk in (
            self.chk_cell,
            self.chk_atoms,
            self.chk_bonds,
            self.chk_labels,
            self.chk_polyhedra,
            self.chk_magnetic,
            self.chk_cloud,
        ):
            row2.addWidget(chk)
        row2.addStretch(1)
        root.addLayout(row2)

        self.gl_widget = StructureGLWidget(self)
        root.addWidget(self.gl_widget, 1)

        self.btn_reset_view.clicked.connect(self.gl_widget.reset_camera)
        self.chk_cell.toggled.connect(self.gl_widget.set_show_cell)
        self.chk_atoms.toggled.connect(self.gl_widget.set_show_atoms)
        self.chk_bonds.toggled.connect(self.gl_widget.set_show_bonds)
        self.chk_labels.toggled.connect(self.gl_widget.set_show_labels)
        self.chk_polyhedra.toggled.connect(self.gl_widget.set_show_polyhedra)
        self.chk_magnetic.toggled.connect(self.gl_widget.set_show_magnetic)
        self.chk_cloud.toggled.connect(self.gl_widget.set_show_cloud)

    def _ensure_crystal(self, idx: int) -> CrystalVisualData | None:
        if not (0 <= idx < len(self._crystals)):
            return None
        cr = self._crystals[idx]
        if cr is None and (self._lazy_doc is not None or self._lazy_result is not None):
            extracted = extract_crystals_from_state(
                self._lazy_doc,
                self._lazy_result,
                selected_indices={idx},
            )
            if extracted:
                cr = extracted[0]
                self._crystals[idx] = cr
        return cr

    def _on_phase_changed(self, idx: int) -> None:
        cr = self._ensure_crystal(idx)
        if cr is not None:
            self.gl_widget.set_crystal(cr)
            cell_txt = (
                f"a={cr.cell.a:.4f} b={cr.cell.b:.4f} c={cr.cell.c:.4f}"
                if cr.cell is not None
                else "no cell"
            )
            self.info_label.setText(
                f"{cr.phase_name} ({cr.space_group}) | {cell_txt} | "
                f"{len(cr.atoms)} atoms, {len(cr.bonds)} bonds"
            )
        else:
            self.gl_widget.set_crystal(None)
            self.info_label.setText("Empty structure (reference axes)")

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if self._pending_show_sync:
            self._pending_show_sync = False
            idx = self.phase_combo.currentIndex()
            if idx >= 0:
                self._on_phase_changed(idx)

    def update_from_state(
        self,
        doc: InpDocument | None,
        result: RefinementResult | None = None,
    ) -> None:
        self._lazy_doc = doc
        self._lazy_result = result
        self._pending_show_sync = False
        labels: list[str] | None = None
        hidden = not self.isVisible()
        if result is not None and result.structures:
            cands = [
                st
                for st in result.structures
                if not st.is_dummy and not (st.cell_obj is None and st.a is None)
            ]
            if hidden or len(cands) > 16:
                labels = [
                    f"{st.phase_idx}: {st.phase_name or f'Phase {st.phase_idx}'}"
                    for st in cands
                ]
        elif doc is not None:
            str_nodes = [
                n for n in doc.root.iter_subtree() if isinstance(n, StrNode) and not n.is_dummy
            ]
            if hidden or len(str_nodes) > 16:
                labels = [
                    f"{idx}: {sn.phase_name or f'Phase {idx}'}"
                    for idx, sn in enumerate(str_nodes)
                ]

        self.phase_combo.blockSignals(True)
        self.phase_combo.clear()
        if labels is not None:
            self._crystals = [None] * len(labels)
            self.phase_combo.addItems(labels)
            self.phase_combo.blockSignals(False)
            if labels:
                self.phase_combo.setCurrentIndex(0)
                if not hidden:
                    self._on_phase_changed(0)
                else:
                    self._pending_show_sync = True
            else:
                self._on_phase_changed(-1)
            return

        crystals = extract_crystals_from_state(doc, result)
        self._crystals = list(crystals)
        for cr in crystals:
            self.phase_combo.addItem(f"{cr.phase_idx}: {cr.phase_name}")
        self.phase_combo.blockSignals(False)
        if self._crystals:
            self.phase_combo.setCurrentIndex(0)
            self._on_phase_changed(0)
        else:
            self._on_phase_changed(-1)


__all__ = [
    "AtomSiteVisual",
    "BondVisual",
    "CrystalVisualData",
    "PolyhedronVisual",
    "Structure3DPanel",
    "StructureGLWidget",
    "extract_crystals_from_state",
]
