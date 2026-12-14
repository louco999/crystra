"""PyOpenGL 3D Reciprocal Bragg Normals / Pole-Surface & 3D Multi-Scan / Electron-Cloud Viewers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np

from crystra.gui._gl_compat import bind_pyopengl_if_software

bind_pyopengl_if_software()

from OpenGL import GL as gl
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QMatrix4x4, QMouseEvent, QVector3D, QWheelEvent
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from crystra.crystal.hkl import HklTable, UnitCell, generate_hkls
from crystra.crystal.symmetry import SpaceGroup
from crystra.gui.models import LoadedScan
from crystra.inp.ast_nodes import (
    DIsNode,
    HklIsNode,
    InpDocument,
    ParamDef,
    StrNode,
    XoIsNode,
)
from crystra.physics.texture import (
    SphericalHarmonicsSpec,
    extract_spherical_harmonics_from_ast,
    spherical_harmonics_factor,
)
from crystra.solver.runner import RefinementResult


# ---------------------------------------------------------------------------
# Color Ramp Helpers
# ---------------------------------------------------------------------------


def _heat_color(t: float) -> tuple[float, float, float]:
    """Map `t in [0, 1]` to a clean blue -> cyan -> yellow -> red colormap."""
    v = max(0.0, min(1.0, float(t)))
    if v < 0.25:
        u = v / 0.25
        return (0.15, 0.30 + 0.55 * u, 0.90)
    if v < 0.50:
        u = (v - 0.25) / 0.25
        return (0.15 + 0.70 * u, 0.85, 0.90 - 0.65 * u)
    if v < 0.75:
        u = (v - 0.50) / 0.25
        return (0.85 + 0.15 * u, 0.85 - 0.35 * u, 0.25 - 0.15 * u)
    u = (v - 0.75) / 0.25
    return (1.0, 0.50 - 0.35 * u, 0.10)


def _eval_ast_float(doc: InpDocument, node: Any, key: str, default: float) -> float:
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


# ---------------------------------------------------------------------------
# Normals / Spherical Harmonics Data & Widget
# ---------------------------------------------------------------------------


@dataclass
class NormalsVisualData:
    phase_idx: int
    phase_name: str
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    sh_tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3), dtype=np.float32))
    sh_norms: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3), dtype=np.float32))
    sh_cols: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3), dtype=np.float32))
    has_sh: bool = False
    n_hkls: int = 0


def _build_sh_pole_surface(
    cell: UnitCell,
    sg: SpaceGroup,
    sh_spec: SphericalHarmonicsSpec | None,
    *,
    n_theta: int = 18,
    n_phi: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Build a 3D spherical-harmonics pole surface mesh in Cartesian space."""
    if sh_spec is None:
        return (
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0, 3, 3), dtype=np.float32),
            False,
        )

    L = cell.orthogonalization_matrix
    thetas = np.linspace(0.0, math.pi, n_theta + 1)
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi + 1)

    grid_dirs = np.zeros((n_theta + 1, n_phi + 1, 3), dtype=np.float64)
    for i, th in enumerate(thetas):
        st, ct = math.sin(th), math.cos(th)
        for j, ph in enumerate(phis):
            grid_dirs[i, j] = [st * math.cos(ph), st * math.sin(ph), ct]

    # Map Cartesian directions u -> pseudo-HKL vectors via L^T @ u (since g = L^{-T} h)
    flat_dirs = grid_dirs.reshape(-1, 3)
    pseudo_hkl = flat_dirs @ L
    try:
        sh_vals = np.asarray(
            spherical_harmonics_factor(
                pseudo_hkl,
                cell,
                sg,
                sh_spec.order,
                sh_spec.coeffs,
                sh_alpha=sh_spec.sh_alpha,
                unique_axis=sh_spec.unique_axis,
                clamp_non_negative=True,
            ),
            dtype=np.float64,
        )
    except Exception:
        sh_vals = np.ones(flat_dirs.shape[0], dtype=np.float64)

    sh_vals = np.where(np.isfinite(sh_vals), sh_vals, 1.0)
    vmin, vmax = float(np.min(sh_vals)), float(np.max(sh_vals))
    span = max(vmax - vmin, 1e-6)
    radii = 0.85 + 0.55 * np.clip(sh_vals / max(vmax, 1.0), 0.1, 2.0)
    pts_grid = (flat_dirs * radii[:, None]).reshape(n_theta + 1, n_phi + 1, 3)
    norm_vals = ((sh_vals - vmin) / span).reshape(n_theta + 1, n_phi + 1)

    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    norms: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    cols: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []

    for i in range(n_theta):
        for j in range(n_phi):
            p00, p10 = pts_grid[i, j], pts_grid[i + 1, j]
            p11, p01 = pts_grid[i + 1, j + 1], pts_grid[i, j + 1]
            n00, n10 = grid_dirs[i, j], grid_dirs[i + 1, j]
            n11, n01 = grid_dirs[i + 1, j + 1], grid_dirs[i, j + 1]
            c00 = _heat_color(float(norm_vals[i, j]))
            c10 = _heat_color(float(norm_vals[i + 1, j]))
            c11 = _heat_color(float(norm_vals[i + 1, j + 1]))
            c01 = _heat_color(float(norm_vals[i, j + 1]))

            tris.append((p00, p10, p11))
            norms.append((n00, n10, n11))
            cols.append((c00, c10, c11))

            tris.append((p00, p11, p01))
            norms.append((n00, n11, n01))
            cols.append((c00, c11, c01))

    return (
        np.asarray(tris, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(cols, dtype=np.float32),
        True,
    )


def _normals_from_hkls(
    cell: UnitCell,
    hkls: HklTable,
    intensities: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if len(hkls) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float32)

    hkl_mat = np.column_stack([hkls.h, hkls.k, hkls.l]).astype(np.float64)
    B = np.linalg.inv(cell.orthogonalization_matrix).T
    g_vecs = hkl_mat @ B.T
    g_norms = np.linalg.norm(g_vecs, axis=1, keepdims=True)
    valid = g_norms[:, 0] > 1e-8
    g_vecs = g_vecs[valid]
    g_norms = g_norms[valid]
    unit_dirs = g_vecs / g_norms

    if intensities is not None and intensities.shape[0] == len(hkls):
        w = np.asarray(intensities, dtype=np.float64)[valid]
        w = np.where(np.isfinite(w) & (w >= 0.0), w, 0.0)
        w_max = float(np.max(w)) if w.size > 0 else 1.0
        w_norm = w / max(w_max, 1e-9)
    else:
        d_sp = np.asarray(hkls.d_spacing, dtype=np.float64)[valid]
        d_max = float(np.max(d_sp)) if d_sp.size > 0 else 1.0
        w_norm = np.clip(d_sp / max(d_max, 1e-9), 0.1, 1.0)

    # Cap displayed normals at 400 strongest/lowest-index reflections for crisp rendering
    if unit_dirs.shape[0] > 400:
        order = np.argsort(-w_norm)[:400]
        unit_dirs = unit_dirs[order]
        w_norm = w_norm[order]

    lengths = 0.95 + 0.55 * w_norm
    vecs = unit_dirs * lengths[:, None]
    cols = np.asarray([_heat_color(float(v)) for v in w_norm], dtype=np.float32)
    return vecs, cols


def _match_phase_node(
    st: Any,
    non_dummy_str_idx: int,
    str_nodes: list[StrNode],
    all_phase_nodes: list[Any],
) -> Any | None:
    if 0 <= st.phase_idx < len(all_phase_nodes):
        cand = all_phase_nodes[st.phase_idx]
        if (
            not getattr(cand, "is_dummy", False)
            and (st.phase_type != "str" or isinstance(cand, StrNode))
            and (
                not st.phase_name
                or not getattr(cand, "phase_name", "")
                or cand.phase_name == st.phase_name
            )
        ):
            return cand
    if st.phase_name:
        for cand in str_nodes:
            if getattr(cand, "phase_name", "") == st.phase_name:
                return cand
        for cand in all_phase_nodes:
            if (
                not getattr(cand, "is_dummy", False)
                and getattr(cand, "phase_name", "") == st.phase_name
                and (st.phase_type != "str" or isinstance(cand, StrNode))
            ):
                return cand
    if st.phase_type == "str" and 0 <= non_dummy_str_idx < len(str_nodes):
        return str_nodes[non_dummy_str_idx]
    return None


def extract_normals_from_state(
    doc: InpDocument | None,
    result: RefinementResult | None = None,
    *,
    selected_indices: set[int] | None = None,
) -> list[NormalsVisualData]:
    """Extract reciprocal plane normals and optional spherical-harmonics surface."""
    out: list[NormalsVisualData] = []
    str_nodes = (
        [n for n in doc.root.iter_subtree() if isinstance(n, StrNode) and not n.is_dummy]
        if doc is not None
        else []
    )
    all_phase_nodes = (
        [
            n
            for n in doc.root.iter_subtree()
            if isinstance(n, (StrNode, HklIsNode, DIsNode, XoIsNode))
        ]
        if doc is not None
        else []
    )

    if result is not None and result.structures:
        non_dummy_str_idx = 0
        cand_idx = 0
        for st in result.structures:
            cur_str_idx = non_dummy_str_idx
            if not st.is_dummy and st.phase_type == "str":
                non_dummy_str_idx += 1
            if st.is_dummy or st.cell_obj is None:
                continue
            if selected_indices is not None and cand_idx not in selected_indices:
                cand_idx += 1
                continue
            cand_idx += 1
            cell = st.cell_obj
            sg = st.sg_obj or SpaceGroup.from_symbol(st.sp_grp_char or "P 1")
            hkls = st.hkl_table
            if hkls is None or len(hkls) == 0:
                try:
                    hkls = generate_hkls(sg, cell, d_min=max(0.8, min(cell.a, cell.b, cell.c) / 8.0))
                except Exception:
                    hkls = None
            intens: np.ndarray | None = None
            if st.reflections and hkls is not None and len(st.reflections) == len(hkls):
                intens = np.array(
                    [float(r.get("I_after_scale_pks", r.get("Fcalc", 1.0) ** 2)) for r in st.reflections],
                    dtype=np.float64,
                )
            vecs, cols = _normals_from_hkls(cell, hkls, intens) if hkls is not None else (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float32),
            )

            matched_node = (
                _match_phase_node(st, cur_str_idx, str_nodes, all_phase_nodes)
                if doc is not None
                else None
            )
            sh_spec = None
            if doc is not None and matched_node is not None:
                try:
                    sh_spec = extract_spherical_harmonics_from_ast(
                        doc, phase_node=matched_node, cell=cell, sg=sg
                    )
                except Exception:
                    sh_spec = None
            sh_t, sh_n, sh_c, has_sh = _build_sh_pole_surface(cell, sg, sh_spec)
            out.append(
                NormalsVisualData(
                    phase_idx=st.phase_idx,
                    phase_name=st.phase_name or f"Phase {st.phase_idx}",
                    vectors=vecs,
                    colors=cols,
                    sh_tris=sh_t,
                    sh_norms=sh_n,
                    sh_cols=sh_c,
                    has_sh=has_sh,
                    n_hkls=int(vecs.shape[0]),
                )
            )
        if out or (selected_indices is not None and cand_idx > 0):
            return out

    for p_idx, snode in enumerate(str_nodes):
        if selected_indices is not None and p_idx not in selected_indices:
            continue
        try:
            a = _eval_ast_float(doc, snode, "a", 5.0)
            b = _eval_ast_float(doc, snode, "b", a)
            c = _eval_ast_float(doc, snode, "c", a)
            al = _eval_ast_float(doc, snode, "al", 90.0)
            be = _eval_ast_float(doc, snode, "be", 90.0)
            ga = _eval_ast_float(doc, snode, "ga", 90.0)
            cell = UnitCell(a=a, b=b, c=c, al=al, be=be, ga=ga)
            sg = SpaceGroup.from_symbol(snode.space_group or "P 1")
            hkls = generate_hkls(sg, cell, d_min=max(0.8, min(a, b, c) / 7.0))
        except Exception:
            continue

        vecs, cols = _normals_from_hkls(cell, hkls, None)
        try:
            sh_spec = extract_spherical_harmonics_from_ast(
                doc, phase_node=snode, cell=cell, sg=sg
            )
        except Exception:
            sh_spec = None
        sh_t, sh_n, sh_c, has_sh = _build_sh_pole_surface(cell, sg, sh_spec)
        out.append(
            NormalsVisualData(
                phase_idx=p_idx,
                phase_name=snode.phase_name or f"Phase {p_idx}",
                vectors=vecs,
                colors=cols,
                sh_tris=sh_t,
                sh_norms=sh_n,
                sh_cols=sh_c,
                has_sh=has_sh,
                n_hkls=int(vecs.shape[0]),
            )
        )
    return out


class NormalsGLWidget(QOpenGLWidget):
    """3D reciprocal Bragg plane normals and spherical harmonics pole-figure viewer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("normals_gl_widget")
        self.setMinimumSize(320, 240)

        self._data: NormalsVisualData | None = None
        self._show_sphere: bool = True
        self._show_normals: bool = True
        self._show_axes: bool = True

        self._yaw: float = 40.0
        self._pitch: float = 25.0
        self._distance: float = 4.2
        self._pan: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_pos: QPoint | None = None
        self._drag_mode: str | None = None

    def set_data(self, data: NormalsVisualData | None) -> None:
        self._data = data
        self.update()

    def set_show_sphere(self, visible: bool) -> None:
        self._show_sphere = bool(visible)
        self.update()

    def set_show_normals(self, visible: bool) -> None:
        self._show_normals = bool(visible)
        self.update()

    def set_show_axes(self, visible: bool) -> None:
        self._show_axes = bool(visible)
        self.update()

    def reset_camera(self) -> None:
        self._yaw = 40.0
        self._pitch = 25.0
        self._distance = 4.2
        self._pan = np.zeros(3, dtype=np.float64)
        self.update()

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
            scale = max(0.002, self._distance * 0.002)
            yaw_r = math.radians(self._yaw)
            right = np.array([-math.sin(yaw_r), math.cos(yaw_r), 0.0], dtype=np.float64)
            self._pan = self._pan - right * (dx * scale) + np.array([0.0, 0.0, dy * scale])
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_mode = None
        self._last_pos = None
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self._distance = max(1.5, min(25.0, self._distance * (0.9 if delta > 0 else 1.11)))
            self.update()
        super().wheelEvent(event)

    def initializeGL(self) -> None:
        try:
            gl.glClearColor(0.10, 0.12, 0.16, 1.0)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glEnable(gl.GL_NORMALIZE)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glEnable(gl.GL_LIGHT0)
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_AMBIENT, [0.40, 0.40, 0.44, 1.0])
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, [0.85, 0.85, 0.85, 1.0])
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, [5.0, 7.0, 10.0, 0.0])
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
    def _draw_wire_sphere(radius: float = 1.0) -> None:
        gl.glDisable(gl.GL_LIGHTING)
        gl.glLineWidth(1.0)
        gl.glColor4f(0.45, 0.55, 0.68, 0.45)
        n_seg = 28
        for lat_deg in (-60, -30, 0, 30, 60):
            lat = math.radians(lat_deg)
            r = radius * math.cos(lat)
            z = radius * math.sin(lat)
            gl.glBegin(gl.GL_LINE_LOOP)
            for k in range(n_seg):
                ph = 2.0 * math.pi * k / n_seg
                gl.glVertex3f(r * math.cos(ph), r * math.sin(ph), z)
            gl.glEnd()
        for lon_idx in range(6):
            ph = math.pi * lon_idx / 6.0
            cp, sp = math.cos(ph), math.sin(ph)
            gl.glBegin(gl.GL_LINE_LOOP)
            for k in range(n_seg):
                th = 2.0 * math.pi * k / n_seg
                gl.glVertex3f(radius * math.cos(th) * cp, radius * math.cos(th) * sp, radius * math.sin(th))
            gl.glEnd()

    def paintGL(self) -> None:
        if self.width() <= 0 or self.height() <= 0:
            return
        try:
            gl.glClearColor(0.10, 0.12, 0.16, 1.0)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

            w, h = max(1, self.width()), max(1, self.height())
            proj = QMatrix4x4()
            proj.perspective(38.0, float(w) / float(h), 0.1, 100.0)

            yaw_r = math.radians(self._yaw)
            pitch_r = math.radians(self._pitch)
            eye = self._pan + self._distance * np.array(
                [
                    math.cos(pitch_r) * math.cos(yaw_r),
                    math.cos(pitch_r) * math.sin(yaw_r),
                    math.sin(pitch_r),
                ],
                dtype=np.float64,
            )
            mv = QMatrix4x4()
            mv.lookAt(
                QVector3D(float(eye[0]), float(eye[1]), float(eye[2])),
                QVector3D(float(self._pan[0]), float(self._pan[1]), float(self._pan[2])),
                QVector3D(0.0, 0.0, 1.0),
            )
            gl.glMatrixMode(gl.GL_PROJECTION)
            gl.glLoadMatrixf(np.asarray(proj.data(), dtype=np.float32))
            gl.glMatrixMode(gl.GL_MODELVIEW)
            gl.glLoadMatrixf(np.asarray(mv.data(), dtype=np.float32))

            # Reference axes (always keep subtle origin axes if both sphere & normals hidden)
            if self._show_axes or (not self._show_sphere and not self._show_normals):
                gl.glDisable(gl.GL_LIGHTING)
                gl.glLineWidth(2.2)
                gl.glBegin(gl.GL_LINES)
                gl.glColor3f(0.95, 0.28, 0.28)
                gl.glVertex3f(0.0, 0.0, 0.0)
                gl.glVertex3f(1.4, 0.0, 0.0)
                gl.glColor3f(0.28, 0.92, 0.36)
                gl.glVertex3f(0.0, 0.0, 0.0)
                gl.glVertex3f(0.0, 1.4, 0.0)
                gl.glColor3f(0.32, 0.58, 0.98)
                gl.glVertex3f(0.0, 0.0, 0.0)
                gl.glVertex3f(0.0, 0.0, 1.4)
                gl.glEnd()
                gl.glLineWidth(1.0)

            data = self._data
            if self._show_sphere:
                if data is not None and data.has_sh and data.sh_tris.shape[0] > 0:
                    gl.glEnable(gl.GL_LIGHTING)
                    gl.glBegin(gl.GL_TRIANGLES)
                    for ti in range(data.sh_tris.shape[0]):
                        for vi in range(3):
                            c = data.sh_cols[ti, vi]
                            n = data.sh_norms[ti, vi]
                            p = data.sh_tris[ti, vi]
                            gl.glColor4f(float(c[0]), float(c[1]), float(c[2]), 0.72)
                            gl.glNormal3f(float(n[0]), float(n[1]), float(n[2]))
                            gl.glVertex3f(float(p[0]), float(p[1]), float(p[2]))
                    gl.glEnd()
                else:
                    self._draw_wire_sphere(1.0)

            if self._show_normals and data is not None and data.vectors.shape[0] > 0:
                gl.glDisable(gl.GL_LIGHTING)
                gl.glLineWidth(1.5)
                gl.glBegin(gl.GL_LINES)
                for i in range(data.vectors.shape[0]):
                    c = data.colors[i]
                    v = data.vectors[i]
                    gl.glColor3f(float(c[0]), float(c[1]), float(c[2]))
                    gl.glVertex3f(0.0, 0.0, 0.0)
                    gl.glVertex3f(float(v[0]), float(v[1]), float(v[2]))
                gl.glEnd()

                gl.glPointSize(5.5)
                gl.glBegin(gl.GL_POINTS)
                for i in range(data.vectors.shape[0]):
                    c = data.colors[i]
                    v = data.vectors[i]
                    gl.glColor3f(float(c[0]), float(c[1]), float(c[2]))
                    gl.glVertex3f(float(v[0]), float(v[1]), float(v[2]))
                gl.glEnd()
                gl.glPointSize(1.0)
                gl.glLineWidth(1.0)
        except Exception:
            pass


class NormalsPanel(QWidget):
    """Panel hosting the 3D Normals / Pole-Surface OpenGL widget."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("normals_3d_widget")
        self.setWindowTitle("Normals Plot")
        self._items: list[NormalsVisualData | None] = []
        self._lazy_doc: InpDocument | None = None
        self._lazy_result: RefinementResult | None = None
        self._pending_show_sync: bool = False
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)
        ctrl.addWidget(QLabel("Phase:", self))
        self.phase_combo = QComboBox(self)
        self.phase_combo.setObjectName("normals_phase_combo")
        self.phase_combo.currentIndexChanged.connect(self._on_phase_changed)
        ctrl.addWidget(self.phase_combo)

        self.chk_sphere = QCheckBox("Show Sphere / SH", self)
        self.chk_sphere.setObjectName("chk_normals_sphere")
        self.chk_sphere.setChecked(True)

        self.chk_normals = QCheckBox("Show Normals", self)
        self.chk_normals.setObjectName("chk_normals_vectors")
        self.chk_normals.setChecked(True)

        self.chk_axes = QCheckBox("Show Axes", self)
        self.chk_axes.setObjectName("chk_normals_axes")
        self.chk_axes.setChecked(True)

        self.btn_reset = QPushButton("Reset View", self)
        self.btn_reset.setObjectName("btn_reset_normals_view")

        for w in (self.chk_sphere, self.chk_normals, self.chk_axes, self.btn_reset):
            ctrl.addWidget(w)

        self.info_label = QLabel("Empty normals (reference sphere)", self)
        self.info_label.setObjectName("normals_info_label")
        ctrl.addWidget(self.info_label, 1)
        root.addLayout(ctrl)

        self.gl_widget = NormalsGLWidget(self)
        root.addWidget(self.gl_widget, 1)

        self.chk_sphere.toggled.connect(self.gl_widget.set_show_sphere)
        self.chk_normals.toggled.connect(self.gl_widget.set_show_normals)
        self.chk_axes.toggled.connect(self.gl_widget.set_show_axes)
        self.btn_reset.clicked.connect(self.gl_widget.reset_camera)

    def _ensure_item(self, idx: int) -> NormalsVisualData | None:
        if not (0 <= idx < len(self._items)):
            return None
        item = self._items[idx]
        if item is None and (self._lazy_doc is not None or self._lazy_result is not None):
            extracted = extract_normals_from_state(
                self._lazy_doc,
                self._lazy_result,
                selected_indices={idx},
            )
            if extracted:
                item = extracted[0]
                self._items[idx] = item
        return item

    def _on_phase_changed(self, idx: int) -> None:
        item = self._ensure_item(idx)
        if item is not None:
            self.gl_widget.set_data(item)
            sh_tag = " + SH pole surface" if item.has_sh else ""
            self.info_label.setText(f"{item.phase_name}: {item.n_hkls} normals{sh_tag}")
        else:
            self.gl_widget.set_data(None)
            self.info_label.setText("Empty normals (reference sphere)")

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
                st for st in result.structures if (not st.is_dummy) and (st.cell_obj is not None)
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
            self._items = [None] * len(labels)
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

        items = extract_normals_from_state(doc, result)
        self._items = list(items)
        for item in items:
            self.phase_combo.addItem(f"{item.phase_idx}: {item.phase_name}")
        self.phase_combo.blockSignals(False)
        if self._items:
            self.phase_combo.setCurrentIndex(0)
            self._on_phase_changed(0)
        else:
            self._on_phase_changed(-1)


# ---------------------------------------------------------------------------
# 3D Multi-Scan Surface / Electron-Cloud Viewer
# ---------------------------------------------------------------------------


class Surface3DGLWidget(QOpenGLWidget):
    """3D surface mesh & electron-cloud OpenGL renderer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("surface_gl_widget")
        self.setMinimumSize(320, 240)

        self._tris: np.ndarray = np.zeros((0, 3, 3), dtype=np.float32)
        self._norms: np.ndarray = np.zeros((0, 3, 3), dtype=np.float32)
        self._cols: np.ndarray = np.zeros((0, 3, 3), dtype=np.float32)
        self._cloud_pts: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self._cloud_cols: np.ndarray = np.zeros((0, 4), dtype=np.float32)
        self._show_wireframe: bool = True

        self._yaw: float = 42.0
        self._pitch: float = 28.0
        self._distance: float = 9.5
        self._pan: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_pos: QPoint | None = None
        self._drag_mode: str | None = None

    def set_surface_data(
        self,
        tris: np.ndarray | None = None,
        norms: np.ndarray | None = None,
        cols: np.ndarray | None = None,
        cloud_pts: np.ndarray | None = None,
        cloud_cols: np.ndarray | None = None,
    ) -> None:
        self._tris = (
            np.asarray(tris, dtype=np.float32)
            if tris is not None
            else np.zeros((0, 3, 3), dtype=np.float32)
        )
        self._norms = (
            np.asarray(norms, dtype=np.float32)
            if norms is not None
            else np.zeros((0, 3, 3), dtype=np.float32)
        )
        self._cols = (
            np.asarray(cols, dtype=np.float32)
            if cols is not None
            else np.zeros((0, 3, 3), dtype=np.float32)
        )
        self._cloud_pts = (
            np.asarray(cloud_pts, dtype=np.float32)
            if cloud_pts is not None
            else np.zeros((0, 3), dtype=np.float32)
        )
        self._cloud_cols = (
            np.asarray(cloud_cols, dtype=np.float32)
            if cloud_cols is not None
            else np.zeros((0, 4), dtype=np.float32)
        )
        self.update()

    def set_show_wireframe(self, visible: bool) -> None:
        self._show_wireframe = bool(visible)
        self.update()

    def reset_camera(self) -> None:
        self._yaw = 42.0
        self._pitch = 28.0
        self._distance = 9.5
        self._pan = np.zeros(3, dtype=np.float64)
        self.update()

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
            scale = max(0.004, self._distance * 0.002)
            yaw_r = math.radians(self._yaw)
            right = np.array([-math.sin(yaw_r), math.cos(yaw_r), 0.0], dtype=np.float64)
            self._pan = self._pan - right * (dx * scale) + np.array([0.0, 0.0, dy * scale])
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_mode = None
        self._last_pos = None
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self._distance = max(2.0, min(50.0, self._distance * (0.9 if delta > 0 else 1.11)))
            self.update()
        super().wheelEvent(event)

    def initializeGL(self) -> None:
        try:
            gl.glClearColor(0.10, 0.12, 0.16, 1.0)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glEnable(gl.GL_NORMALIZE)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glEnable(gl.GL_LIGHT0)
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_AMBIENT, [0.42, 0.42, 0.46, 1.0])
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, [0.85, 0.85, 0.85, 1.0])
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, [8.0, 10.0, 14.0, 0.0])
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

    def paintGL(self) -> None:
        if self.width() <= 0 or self.height() <= 0:
            return
        try:
            gl.glClearColor(0.10, 0.12, 0.16, 1.0)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

            w, h = max(1, self.width()), max(1, self.height())
            proj = QMatrix4x4()
            proj.perspective(38.0, float(w) / float(h), 0.1, 200.0)

            yaw_r = math.radians(self._yaw)
            pitch_r = math.radians(self._pitch)
            eye = self._pan + self._distance * np.array(
                [
                    math.cos(pitch_r) * math.cos(yaw_r),
                    math.cos(pitch_r) * math.sin(yaw_r),
                    math.sin(pitch_r),
                ],
                dtype=np.float64,
            )
            mv = QMatrix4x4()
            mv.lookAt(
                QVector3D(float(eye[0]), float(eye[1]), float(eye[2])),
                QVector3D(float(self._pan[0]), float(self._pan[1]), float(self._pan[2])),
                QVector3D(0.0, 0.0, 1.0),
            )
            gl.glMatrixMode(gl.GL_PROJECTION)
            gl.glLoadMatrixf(np.asarray(proj.data(), dtype=np.float32))
            gl.glMatrixMode(gl.GL_MODELVIEW)
            gl.glLoadMatrixf(np.asarray(mv.data(), dtype=np.float32))

            # Reference grid & RGB axes (ensures empty-data safety)
            gl.glDisable(gl.GL_LIGHTING)
            gl.glLineWidth(1.0)
            gl.glColor4f(0.28, 0.33, 0.40, 0.5)
            gl.glBegin(gl.GL_LINES)
            for k in range(-3, 4):
                kf = float(k)
                gl.glVertex3f(kf, -3.0, 0.0)
                gl.glVertex3f(kf, 3.0, 0.0)
                gl.glVertex3f(-3.0, kf, 0.0)
                gl.glVertex3f(3.0, kf, 0.0)
            gl.glEnd()

            gl.glLineWidth(2.2)
            gl.glBegin(gl.GL_LINES)
            gl.glColor3f(0.95, 0.25, 0.25)
            gl.glVertex3f(-3.0, -3.0, 0.0)
            gl.glVertex3f(-1.4, -3.0, 0.0)
            gl.glColor3f(0.25, 0.90, 0.35)
            gl.glVertex3f(-3.0, -3.0, 0.0)
            gl.glVertex3f(-3.0, -1.4, 0.0)
            gl.glColor3f(0.30, 0.55, 0.98)
            gl.glVertex3f(-3.0, -3.0, 0.0)
            gl.glVertex3f(-3.0, -3.0, 1.6)
            gl.glEnd()
            gl.glLineWidth(1.0)

            if self._tris.shape[0] > 0:
                gl.glEnable(gl.GL_LIGHTING)
                gl.glBegin(gl.GL_TRIANGLES)
                for ti in range(self._tris.shape[0]):
                    for vi in range(3):
                        c = self._cols[ti, vi]
                        n = self._norms[ti, vi]
                        p = self._tris[ti, vi]
                        gl.glColor4f(float(c[0]), float(c[1]), float(c[2]), 0.90)
                        gl.glNormal3f(float(n[0]), float(n[1]), float(n[2]))
                        gl.glVertex3f(float(p[0]), float(p[1]), float(p[2]))
                gl.glEnd()

                if self._show_wireframe:
                    gl.glDisable(gl.GL_LIGHTING)
                    gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_LINE)
                    gl.glColor4f(0.15, 0.18, 0.24, 0.35)
                    gl.glBegin(gl.GL_TRIANGLES)
                    for ti in range(self._tris.shape[0]):
                        for vi in range(3):
                            p = self._tris[ti, vi]
                            gl.glVertex3f(float(p[0]), float(p[1]), float(p[2]))
                    gl.glEnd()
                    gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)

            if self._cloud_pts.shape[0] > 0:
                gl.glDisable(gl.GL_LIGHTING)
                gl.glPointSize(4.5)
                gl.glBegin(gl.GL_POINTS)
                for i in range(self._cloud_pts.shape[0]):
                    c = self._cloud_cols[i]
                    p = self._cloud_pts[i]
                    gl.glColor4f(float(c[0]), float(c[1]), float(c[2]), float(c[3]))
                    gl.glVertex3f(float(p[0]), float(p[1]), float(p[2]))
                gl.glEnd()
                gl.glPointSize(1.0)
        except Exception:
            pass


def _heightfield_to_triangles(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    z_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `(M,)` x `(N,)` grid `z_grid[M, N]` to triangle/normal/color arrays."""
    ny, nx = z_grid.shape
    if ny < 2 or nx < 2:
        return (
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0, 3, 3), dtype=np.float32),
        )
    zmin, zmax = float(np.min(z_grid)), float(np.max(z_grid))
    zspan = max(zmax - zmin, 1e-9)
    z_norm = (z_grid - zmin) / zspan
    z_scaled = 2.2 * z_norm

    x2d, y2d = np.broadcast_arrays(x_coords[None, :], y_coords[:, None])
    pts = np.stack((x2d, y2d, z_scaled), axis=-1).astype(np.float64)

    # Vectorized heat colors matching _heat_color(t): t in [0, 1]
    t = np.clip(z_norm, 0.0, 1.0)
    cols_grid = np.empty((ny, nx, 3), dtype=np.float32)
    m0 = t < 0.33
    m1 = (~m0) & (t < 0.67)
    u0 = t / 0.33
    u1 = (t - 0.33) / 0.34
    u2 = (t - 0.67) / 0.33
    cols_grid[..., 0] = np.where(m0, 0.1 + 0.1 * u0, np.where(m1, 0.2 + 0.75 * u1, 0.95))
    cols_grid[..., 1] = np.where(m0, 0.2 + 0.65 * u0, np.where(m1, 0.85, 0.85 - 0.65 * u2))
    cols_grid[..., 2] = np.where(m0, 0.85 - 0.15 * u0, np.where(m1, 0.7 - 0.55 * u1, 0.15))

    p00 = pts[:-1, :-1]
    p10 = pts[:-1, 1:]
    p11 = pts[1:, 1:]
    p01 = pts[1:, :-1]

    c00 = cols_grid[:-1, :-1]
    c10 = cols_grid[:-1, 1:]
    c11 = cols_grid[1:, 1:]
    c01 = cols_grid[1:, :-1]

    n1 = np.cross(p10 - p00, p11 - p00)
    l1 = np.maximum(np.linalg.norm(n1, axis=-1, keepdims=True), 1e-8)
    n1 = n1 / l1

    n2 = np.cross(p11 - p00, p01 - p00)
    l2 = np.maximum(np.linalg.norm(n2, axis=-1, keepdims=True), 1e-8)
    n2 = n2 / l2

    t1 = np.stack((p00, p10, p11), axis=-2).reshape(-1, 3, 3)
    t2 = np.stack((p00, p11, p01), axis=-2).reshape(-1, 3, 3)
    nm1 = np.repeat(n1.reshape(-1, 1, 3), 3, axis=1)
    nm2 = np.repeat(n2.reshape(-1, 1, 3), 3, axis=1)
    cl1 = np.stack((c00, c10, c11), axis=-2).reshape(-1, 3, 3)
    cl2 = np.stack((c00, c11, c01), axis=-2).reshape(-1, 3, 3)

    tris = np.concatenate((t1, t2), axis=0).astype(np.float32)
    norms = np.concatenate((nm1, nm2), axis=0).astype(np.float32)
    cols = np.concatenate((cl1, cl2), axis=0).astype(np.float32)
    return tris, norms, cols


class Surface3DPanel(QWidget):
    """3D Surface / Electron-Cloud panel supporting multi-scan surfaces and Fourier/CF grids."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("surface_3d_widget")
        self.setWindowTitle("3D Surface")

        self._scans: list[LoadedScan] = []
        self._result: RefinementResult | None = None
        self._density_grid: np.ndarray | None = None
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)
        ctrl.addWidget(QLabel("Mode:", self))
        self.mode_combo = QComboBox(self)
        self.mode_combo.setObjectName("surface_mode_combo")
        self.mode_combo.addItems(["Auto", "Multi-Scan Surface", "Electron Cloud"])
        self.mode_combo.currentTextChanged.connect(lambda _t: self._rebuild_geometry())
        ctrl.addWidget(self.mode_combo)

        ctrl.addWidget(QLabel("Z Slice:", self))
        self.slice_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slice_slider.setObjectName("surface_slice_slider")
        self.slice_slider.setRange(0, 0)
        self.slice_slider.setEnabled(False)
        self.slice_slider.valueChanged.connect(lambda _v: self._rebuild_geometry())
        ctrl.addWidget(self.slice_slider)

        self.chk_wireframe = QCheckBox("Wireframe", self)
        self.chk_wireframe.setObjectName("chk_surface_wireframe")
        self.chk_wireframe.setChecked(True)

        self.btn_reset = QPushButton("Reset View", self)
        self.btn_reset.setObjectName("btn_reset_surface_view")

        ctrl.addWidget(self.chk_wireframe)
        ctrl.addWidget(self.btn_reset)

        self.info_label = QLabel("Empty 3D surface (reference grid)", self)
        self.info_label.setObjectName("surface_info_label")
        ctrl.addWidget(self.info_label, 1)
        root.addLayout(ctrl)

        self.gl_widget = Surface3DGLWidget(self)
        root.addWidget(self.gl_widget, 1)

        self.chk_wireframe.toggled.connect(self.gl_widget.set_show_wireframe)
        self.btn_reset.clicked.connect(self.gl_widget.reset_camera)

    def _find_density_grid(self, result: RefinementResult | None) -> np.ndarray | None:
        if result is None:
            return None
        for fm in result.fourier_maps or ():
            dg = getattr(fm, "density_grid", None)
            if dg is not None:
                arr = np.asarray(dg, dtype=np.float64)
                if arr.ndim == 3 and arr.size > 0:
                    return arr
        for st in result.structures or ():
            for fm in getattr(st, "fourier_maps", ()) or ():
                dg = getattr(fm, "density_grid", None)
                if dg is not None:
                    arr = np.asarray(dg, dtype=np.float64)
                    if arr.ndim == 3 and arr.size > 0:
                        return arr
        if result.cf_result is not None:
            dg = getattr(result.cf_result, "density_grid", None)
            if dg is not None:
                arr = np.asarray(dg, dtype=np.float64)
                if arr.ndim == 3 and arr.size > 0:
                    return arr
        return None

    def _rebuild_geometry(self) -> None:
        mode = self.mode_combo.currentText()
        has_grid = self._density_grid is not None
        use_cloud = (mode == "Electron Cloud") or (mode == "Auto" and has_grid)

        if use_cloud and self._density_grid is not None:
            grid = self._density_grid
            nx, ny, nz = grid.shape
            k_idx = max(0, min(nz - 1, self.slice_slider.value()))
            slice_2d = grid[:, :, k_idx]
            # Downsample slice if very large
            sx = max(1, nx // 40)
            sy = max(1, ny // 40)
            sub_slice = slice_2d[::sx, ::sy]
            xs = np.linspace(-3.0, 3.0, sub_slice.shape[1])
            ys = np.linspace(-3.0, 3.0, sub_slice.shape[0])
            tris, norms, cols = _heightfield_to_triangles(xs, ys, sub_slice)

            # Also build 3D electron cloud points above threshold
            rho_mean = float(np.mean(grid))
            rho_std = float(np.std(grid))
            rho_max = float(np.max(grid))
            thr = max(rho_mean + 1.5 * rho_std, 0.35 * rho_max)
            idx3 = np.argwhere(grid >= thr)
            if idx3.shape[0] > 4000:
                idx3 = idx3[:: max(1, idx3.shape[0] // 4000)]
            if idx3.shape[0] > 0:
                c_pts = np.column_stack(
                    [
                        (idx3[:, 0] / max(1.0, nx - 1.0)) * 6.0 - 3.0,
                        (idx3[:, 1] / max(1.0, ny - 1.0)) * 6.0 - 3.0,
                        (idx3[:, 2] / max(1.0, nz - 1.0)) * 2.4 + 0.2,
                    ]
                ).astype(np.float32)
                vals = grid[idx3[:, 0], idx3[:, 1], idx3[:, 2]]
                denom = max(rho_max - thr, 1e-9)
                t = np.clip((vals - thr) / denom, 0.0, 1.0)
                c_cols = np.column_stack(
                    [np.ones_like(t), 0.85 - 0.55 * t, 0.15 * (1.0 - t), 0.45 + 0.45 * t]
                ).astype(np.float32)
            else:
                c_pts = np.zeros((0, 3), dtype=np.float32)
                c_cols = np.zeros((0, 4), dtype=np.float32)

            self.gl_widget.set_surface_data(tris, norms, cols, c_pts, c_cols)
            self.info_label.setText(
                f"Electron density grid {nx}x{ny}x{nz} (slice z={k_idx}, {c_pts.shape[0]} cloud pts)"
            )
            return

        # Multi-scan 3D surface mode
        curves: list[tuple[np.ndarray, np.ndarray]] = []
        if self._result is not None and self._result.patterns:
            for pat in self._result.patterns:
                if pat.x.size >= 2 and pat.y_obs.size == pat.x.size:
                    curves.append((pat.x, pat.y_obs))
        if not curves:
            for sc in self._scans:
                if sc.pattern is not None and sc.x.size >= 2:
                    curves.append((sc.x, sc.y))

        if not curves:
            self.gl_widget.set_surface_data()
            self.info_label.setText("Empty 3D surface (reference grid)")
            return

        x_lo = max(float(np.min(x)) for x, _ in curves)
        x_hi = min(float(np.max(x)) for x, _ in curves)
        if x_hi <= x_lo:
            x_lo = min(float(np.min(x)) for x, _ in curves)
            x_hi = max(float(np.max(x)) for x, _ in curves)
        n_grid_x = 96
        x_common = np.linspace(x_lo, x_hi, n_grid_x)
        stride_y = max(1, len(curves) // 48) if len(curves) > 48 else 1
        sampled_curves = curves[::stride_y]
        rows = [np.interp(x_common, x, y) for x, y in sampled_curves]
        if len(rows) == 1:
            rows = [rows[0], rows[0]]
        z_mat = np.vstack(rows)
        xs = np.linspace(-3.0, 3.0, n_grid_x)
        ys = np.linspace(-2.5, 2.5, z_mat.shape[0])
        tris, norms, cols = _heightfield_to_triangles(xs, ys, z_mat)
        self.gl_widget.set_surface_data(tris, norms, cols)
        self.info_label.setText(f"3D Multi-Scan Surface ({len(curves)} scan(s), {n_grid_x} pts)")

    def update_from_state(
        self,
        scans: Sequence[LoadedScan],
        result: RefinementResult | None = None,
    ) -> None:
        self._scans = list(scans)
        self._result = result
        self._density_grid = self._find_density_grid(result)
        self.slice_slider.blockSignals(True)
        if self._density_grid is not None:
            nz = self._density_grid.shape[2]
            self.slice_slider.setRange(0, max(0, nz - 1))
            self.slice_slider.setValue(nz // 2)
            self.slice_slider.setEnabled(nz > 1)
        else:
            self.slice_slider.setRange(0, 0)
            self.slice_slider.setEnabled(False)
        self.slice_slider.blockSignals(False)
        self._rebuild_geometry()


__all__ = [
    "NormalsGLWidget",
    "NormalsPanel",
    "NormalsVisualData",
    "Surface3DGLWidget",
    "Surface3DPanel",
    "extract_normals_from_state",
]
