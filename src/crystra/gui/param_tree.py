"""Hierarchical Parameter Tree model and panel built from `InpDocument`."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import os.path
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QAbstractItemModel, QModelIndex, QSortFilterProxyModel, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QTreeView, QVBoxLayout, QWidget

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
    ParamDef,
    PeakTypeNode,
    RestraintNode,
    RigidNode,
    SiteNode,
    StrNode,
    TopNode,
    XddNode,
    XddScrNode,
    XoIsNode,
)

_PHASE_COLORS: tuple[str, ...] = (
    "#1F77B4",
    "#D62728",
    "#2CA02C",
    "#FF7F0E",
    "#9467BD",
    "#17BECF",
    "#8C564B",
    "#E377C2",
)
_PHASE_QCOLORS: tuple[QColor, ...] = ()


def _get_phase_qcolor(idx: int) -> QColor:
    global _PHASE_QCOLORS
    if not _PHASE_QCOLORS:
        _PHASE_QCOLORS = tuple(QColor(c) for c in _PHASE_COLORS)
    return _PHASE_QCOLORS[idx % len(_PHASE_QCOLORS)]


def _color_icon(color: QColor) -> QIcon:
    pix = QPixmap(12, 12)
    pix.fill(color)
    return QIcon(pix)


class _DocGuiHelper:
    """Precomputed $O(1)$/$O(\\log L)$ lookups and shared eval cache for a document."""

    __slots__ = ("doc", "_nl_offsets", "_macro_by_key", "_macro_by_line", "eval_cache", "ctx_cache")

    def __init__(self, doc: InpDocument) -> None:
        self.doc = doc
        self._nl_offsets: list[int] | None = None
        self._macro_by_key: dict[tuple[str | None, int], bool] | None = None
        self._macro_by_line: dict[int, bool] | None = None
        self.eval_cache: dict[int, float] = {}
        self.ctx_cache: dict[int, Any] = {}

    @property
    def nl_offsets(self) -> list[int]:
        if self._nl_offsets is None:
            nl_offsets: list[int] = []
            src = self.doc.source_text
            idx = src.find("\n")
            while idx != -1:
                nl_offsets.append(idx)
                idx = src.find("\n", idx + 1)
            self._nl_offsets = nl_offsets
        return self._nl_offsets

    def _ensure_macro_maps(self) -> None:
        if self._macro_by_key is not None:
            return
        macro_by_key: dict[tuple[str | None, int], bool] = {}
        macro_by_line: dict[int, bool] = {}
        for lm in self.doc.line_map:
            has_trace = bool(lm.macro_trace)
            key = (lm.source_file, lm.source_line)
            prev_k = macro_by_key.get(key)
            macro_by_key[key] = has_trace if prev_k is None else (prev_k and has_trace)
            prev_l = macro_by_line.get(lm.source_line)
            macro_by_line[lm.source_line] = has_trace if prev_l is None else (prev_l and has_trace)
        self._macro_by_key = macro_by_key
        self._macro_by_line = macro_by_line

    @property
    def macro_by_key(self) -> dict[tuple[str | None, int], bool]:
        self._ensure_macro_maps()
        assert self._macro_by_key is not None
        return self._macro_by_key

    @property
    def macro_by_line(self) -> dict[int, bool]:
        self._ensure_macro_maps()
        assert self._macro_by_line is not None
        return self._macro_by_line

    def get_eval_context(self, pdef: ParamDef) -> Any:
        scope = pdef.owner_node or pdef.scope_node
        sid = id(scope) if scope is not None else 0
        ctx = self.ctx_cache.get(sid)
        if ctx is None:
            ctx = self.doc.make_eval_context(
                scope_node=scope,
                eval_cache=self.eval_cache,
                shared_eval_cache=True,
            )
            self.ctx_cache[sid] = ctx
        return ctx

    def is_macro_expanded(self, pdef: ParamDef) -> bool:
        if not self.doc.line_map:
            return False
        if pdef.value_span is not None:
            exp_line = bisect_left(self.nl_offsets, pdef.value_span[0]) + 1
            if 1 <= exp_line <= len(self.doc.line_map):
                return bool(self.doc.line_map[exp_line - 1].macro_trace)
        if pdef.source_line is not None:
            if pdef.source_file is not None:
                return self.macro_by_key.get((pdef.source_file, pdef.source_line), False)
            return self.macro_by_line.get(pdef.source_line, False)
        return False


def get_doc_gui_helper(doc: InpDocument) -> _DocGuiHelper:
    helper = getattr(doc, "_gui_helper", None)
    if not isinstance(helper, _DocGuiHelper) or helper.doc is not doc:
        helper = _DocGuiHelper(doc)
        setattr(doc, "_gui_helper", helper)
    return helper


def _is_macro_expanded_param(
    doc: InpDocument,
    pdef: ParamDef,
    helper: _DocGuiHelper | None = None,
) -> bool:
    if helper is not None:
        return helper.is_macro_expanded(pdef)
    if not doc.line_map:
        return False
    if pdef.value_span is not None:
        exp_line = doc.source_text[: pdef.value_span[0]].count("\n") + 1
        if 1 <= exp_line <= len(doc.line_map):
            return bool(doc.line_map[exp_line - 1].macro_trace)
    if pdef.source_line is not None:
        matched = [
            lm
            for lm in doc.line_map
            if lm.source_line == pdef.source_line
            and (pdef.source_file is None or lm.source_file == pdef.source_file)
        ]
        if matched and all(bool(lm.macro_trace) for lm in matched):
            return True
    return False


def _format_pdef_value(
    doc: InpDocument,
    pdef: ParamDef,
    helper: _DocGuiHelper | None = None,
) -> str:
    if pdef.is_equation and pdef.expr is not None:
        try:
            ctx = (
                helper.get_eval_context(pdef)
                if helper is not None
                else doc.make_eval_context(scope_node=pdef.owner_node or pdef.scope_node)
            )
            val = float(pdef.expr.eval_float(ctx))
            return f"{val:g}"
        except Exception:
            if pdef.eq_span is not None:
                s, e = pdef.eq_span
                return doc.source_text[s:e].strip()
            return f"{pdef.initial_value:g}"
    if pdef.value_span is not None:
        s, e = pdef.value_span
        tok = doc.source_text[s:e].strip()
        if tok:
            try:
                if abs(float(tok) - float(pdef.initial_value)) <= 1e-12:
                    return tok
            except ValueError:
                pass
    return f"{float(pdef.initial_value)}"


def _refine_tag(pdef: ParamDef) -> str:
    if pdef.is_auto:
        return "@"
    if pdef.is_bang_fixed:
        return "!"
    if pdef.is_refined:
        return "refined"
    if pdef.is_equation:
        return "eq"
    return "fixed"


_EMPTY_CHILDREN: Any = ()


@dataclass(eq=False, slots=True)
class _TreeItem:
    col0: str
    col1: str | None = ""
    col2: str = ""
    parent: _TreeItem | None = field(default=None, repr=False)
    children: list[_TreeItem] = field(default_factory=list)
    check_key: str | None = None
    checked: bool = True
    badge_color: QColor | None = None
    ast_node: AstNode | None = field(default=None, repr=False)
    param_def: ParamDef | None = field(default=None, repr=False)
    row_index: int = 0
    _lazy_node: AstNode | None = field(default=None, repr=False)
    _lazy_fetched: bool = True

    def row(self) -> int:
        if self.parent is None:
            return 0
        ch = self.parent.children
        idx = self.row_index
        if 0 <= idx < len(ch) and ch[idx] is self:
            return idx
        return next((i for i, item in enumerate(ch) if item is self), 0)


class ParameterTreeModel(QAbstractItemModel):
    """Qt tree model exposing `InpDocument` AST hierarchy and parameter values."""

    COLUMNS: tuple[str, str, str] = ("Node / Keyword", "Details / Value", "Refine")
    visibility_changed = pyqtSignal(str, bool)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._root = _TreeItem("root")
        self._visibility_states: dict[str, bool] = {}
        self._doc: InpDocument | None = None
        self._helper: _DocGuiHelper | None = None
        self._params_by_owner: dict[int, list[ParamDef]] = {}
        self._lazy_items: list[_TreeItem] = []
        self.item_count: int = 0

    def set_document(self, doc: InpDocument | None) -> None:
        self.beginResetModel()
        self._root = _TreeItem("root")
        self._doc = doc
        self._helper = get_doc_gui_helper(doc) if doc is not None else None
        self._params_by_owner = {}
        self._lazy_items = []
        self._describe_node_fn = None
        self.item_count = 0
        if doc is not None:
            self._build_from_doc(doc)
        self.endResetModel()

    def _build_from_doc(self, doc: InpDocument) -> None:
        helper = self._helper or get_doc_gui_helper(doc)
        params_by_owner: dict[int, list[ParamDef]] = {}
        root_oid = id(doc.root)
        for pdef in doc.params.all_params:
            if pdef.keyword == "local" and helper.is_macro_expanded(pdef):
                continue
            oid = id(pdef.owner_node) if pdef.owner_node is not None else root_oid
            lst = params_by_owner.get(oid)
            if lst is None:
                params_by_owner[oid] = [pdef]
            else:
                lst.append(pdef)
        self._params_by_owner = params_by_owner
        lazy_mode = len(doc.params.all_params) > 2000

        xdd_counter = 0
        phase_counter = 0

        def _describe_node(node: AstNode) -> tuple[str, str, str, str | None, QColor | None]:
            nonlocal xdd_counter, phase_counter
            if isinstance(node, TopNode):
                lbl = os.path.basename(doc.source_name) if doc.source_name not in ("<inline>", "") else "top"
                return ("top", lbl, "", None, None)
            if isinstance(node, (XddNode, XddScrNode)):
                key = f"xdd:{xdd_counter}"
                color = _get_phase_qcolor(xdd_counter)
                xdd_counter += 1
                detail = os.path.basename(node.file_path) if node.file_path else "<inline>"
                return (node.node_type, detail, "", key, color)
            if isinstance(node, (IndexingNode, ChargeFlippingNode)):
                return (node.node_type, "", "", None, None)
            if isinstance(node, StrNode):
                key = f"phase:{phase_counter}"
                color = _get_phase_qcolor(phase_counter)
                phase_counter += 1
                parts = [p for p in (node.phase_name, node.space_group) if p]
                detail = " | ".join(parts)
                return ("str", detail, "", key, color)
            if isinstance(node, HklIsNode):
                key = f"phase:{phase_counter}"
                color = _get_phase_qcolor(phase_counter)
                phase_counter += 1
                parts = [p for p in (node.phase_name, node.space_group) if p]
                return ("hkl_Is", " | ".join(parts), "", key, color)
            if isinstance(node, (DIsNode, XoIsNode)):
                key = f"phase:{phase_counter}"
                color = _get_phase_qcolor(phase_counter)
                phase_counter += 1
                return (node.node_type, node.phase_name or "", "", key, color)
            if isinstance(node, FitObjNode):
                key = f"phase:{phase_counter}"
                color = _get_phase_qcolor(phase_counter)
                phase_counter += 1
                return ("fit_obj", node.fit_obj_name or "", "", key, color)
            if isinstance(node, SiteNode):
                c0 = f"site {node.site_name}" if node.site_name else "site"
                c1 = ", ".join(sp for sp, _ in node.occupancies)
                return (c0, c1, "", None, None)
            if isinstance(node, LamNode):
                return ("lam", f"{len(node.lines)} lines" if node.lines else "", "", None, None)
            if isinstance(node, PeakTypeNode):
                return ("peak_type", node.kind, "", None, None)
            if isinstance(node, ConvNode):
                return ("conv", node.conv_kind, "", None, None)
            if isinstance(node, BkgNode):
                return ("bkg", f"{len(node.coeffs)} coeffs", "", None, None)
            if isinstance(node, RigidNode):
                n_pts = len(node.points) + len(node.z_matrix)
                return ("rigid", f"{n_pts} points", "", None, None)
            if isinstance(node, OutNode):
                return (node.out_kind, node.file_path, "", None, None)
            if isinstance(node, RestraintNode):
                return (node.kind or "restraint", "", "", None, None)
            if isinstance(node, DirectiveNode):
                return (node.keyword or "directive", "", "", None, None)
            return (node.node_type, node.name or "", "", None, None)

        self._describe_node_fn = _describe_node
        item_count = 0

        _EAGER_TYPES = (TopNode, XddNode, XddScrNode, StrNode, HklIsNode, DIsNode, XoIsNode, FitObjNode)

        def _count_deferred(sub_n: AstNode) -> int:
            cnt = 1 + len(params_by_owner.get(id(sub_n), ()))
            for c in sub_n.children:
                cnt += _count_deferred(c)
            return cnt

        def _add_subtree(node: AstNode, parent_item: _TreeItem, eager_only: bool = False) -> None:
            nonlocal item_count
            c0, c1, c2, ckey, bcolor = _describe_node(node)
            checked = self._visibility_states.get(ckey, True) if ckey is not None else True
            if ckey is not None:
                self._visibility_states.setdefault(ckey, checked)
            item_children: list[_TreeItem] = []
            defer_here = bool(
                lazy_mode
                and not eager_only
                and isinstance(node, (XddNode, XddScrNode, StrNode, HklIsNode, DIsNode, XoIsNode, FitObjNode))
            )
            item = _TreeItem(
                c0,
                c1,
                c2,
                parent_item,
                item_children,
                ckey,
                checked,
                bcolor,
                node,
                None,
                len(parent_item.children),
                node if defer_here else None,
                not defer_here,
            )
            parent_item.children.append(item)
            item_count += 1

            owner_pdefs = params_by_owner.get(id(node))
            if defer_here:
                if owner_pdefs:
                    item_count += len(owner_pdefs)
                has_deferred_children = bool(owner_pdefs)
                for ch in node.children:
                    if isinstance(ch, _EAGER_TYPES):
                        _add_subtree(ch, item, eager_only=False)
                    else:
                        item_count += _count_deferred(ch)
                        has_deferred_children = True
                if not has_deferred_children:
                    item._lazy_fetched = True
                    item._lazy_node = None
                else:
                    self._lazy_items.append(item)
                return

            if owner_pdefs:
                for pdef in owner_pdefs:
                    kw = pdef.keyword
                    p_label = f"{kw} {pdef.name}" if kw in ("prm", "local", "prm_with_error") else kw
                    p_item = _TreeItem(
                        p_label,
                        None,
                        _refine_tag(pdef),
                        item,
                        _EMPTY_CHILDREN,
                        None,
                        True,
                        None,
                        None,
                        pdef,
                        len(item_children),
                    )
                    item_children.append(p_item)
                item_count += len(owner_pdefs)

            for ch in node.children:
                _add_subtree(ch, item, eager_only=eager_only)

        _add_subtree(doc.root, self._root)
        self.item_count = item_count

    def _materialize_lazy_item(self, item: _TreeItem, parent_index: QModelIndex | None = None) -> None:
        if item._lazy_fetched or item._lazy_node is None or self._doc is None:
            return
        node = item._lazy_node
        item._lazy_fetched = True
        item._lazy_node = None
        new_items: list[_TreeItem] = []
        owner_pdefs = self._params_by_owner.get(id(node))
        start_row = len(item.children)
        if owner_pdefs:
            for pdef in owner_pdefs:
                kw = pdef.keyword
                p_label = f"{kw} {pdef.name}" if kw in ("prm", "local", "prm_with_error") else kw
                new_items.append(
                    _TreeItem(
                        p_label,
                        None,
                        _refine_tag(pdef),
                        item,
                        _EMPTY_CHILDREN,
                        None,
                        True,
                        None,
                        None,
                        pdef,
                        start_row + len(new_items),
                    )
                )

        _EAGER_TYPES = (TopNode, XddNode, XddScrNode, StrNode, HklIsNode, DIsNode, XoIsNode, FitObjNode)

        def _append_eager_subtree(ast_n: AstNode, p_item: _TreeItem, out_list: list[_TreeItem]) -> None:
            c0, c1, c2, ckey, bcolor = self._describe_node_fn(ast_n)
            checked = self._visibility_states.get(ckey, True) if ckey is not None else True
            ch_list: list[_TreeItem] = []
            it = _TreeItem(
                c0, c1, c2, p_item, ch_list, ckey, checked, bcolor, ast_n, None, len(out_list)
            )
            out_list.append(it)
            opdefs = self._params_by_owner.get(id(ast_n))
            if opdefs:
                for pdef in opdefs:
                    kw = pdef.keyword
                    p_label = f"{kw} {pdef.name}" if kw in ("prm", "local", "prm_with_error") else kw
                    ch_list.append(
                        _TreeItem(
                            p_label,
                            None,
                            _refine_tag(pdef),
                            it,
                            _EMPTY_CHILDREN,
                            None,
                            True,
                            None,
                            None,
                            pdef,
                            len(ch_list),
                        )
                    )
            for sub_c in ast_n.children:
                _append_eager_subtree(sub_c, it, ch_list)

        for ch in node.children:
            if not isinstance(ch, _EAGER_TYPES):
                _append_eager_subtree(ch, item, new_items)

        if not new_items:
            return
        idx_parent = (
            parent_index
            if parent_index is not None
            else (QModelIndex() if item is self._root else self.createIndex(item.row(), 0, item))
        )
        self.beginInsertRows(idx_parent, start_row, start_row + len(new_items) - 1)
        for offset_i, ni in enumerate(new_items):
            ni.row_index = start_row + offset_i
            item.children.append(ni)
        self.endInsertRows()

    def ensure_all_fetched(self) -> None:
        if not self._lazy_items:
            return
        pending = list(self._lazy_items)
        self._lazy_items.clear()
        for it in pending:
            if not it._lazy_fetched:
                self._materialize_lazy_item(it)

    def hasChildren(self, parent: QModelIndex = QModelIndex()) -> bool:
        if parent.column() > 0:
            return False
        it = self._item_from_index(parent)
        return bool(it.children) or (not it._lazy_fetched)

    def canFetchMore(self, parent: QModelIndex) -> bool:
        if not parent.isValid() or parent.column() > 0:
            return False
        it = self._item_from_index(parent)
        return not it._lazy_fetched

    def fetchMore(self, parent: QModelIndex) -> None:
        if not parent.isValid() or parent.column() > 0:
            return
        it = self._item_from_index(parent)
        self._materialize_lazy_item(it, parent_index=parent)

    def _item_from_index(self, index: QModelIndex) -> _TreeItem:
        if index.isValid():
            ptr = index.internalPointer()
            if isinstance(ptr, _TreeItem):
                return ptr
        return self._root

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.column() > 0:
            return 0
        return len(self._item_from_index(parent).children)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        _ = parent
        return len(self.COLUMNS)

    def index(
        self,
        row: int,
        column: int,
        parent: QModelIndex = QModelIndex(),
    ) -> QModelIndex:
        if not self.hasIndex(row, column, parent):
            return QModelIndex()
        p_item = self._item_from_index(parent)
        if 0 <= row < len(p_item.children):
            return self.createIndex(row, column, p_item.children[row])
        return QModelIndex()

    def parent(self, child: QModelIndex = QModelIndex()) -> QModelIndex:  # type: ignore[override]
        if not child.isValid():
            return QModelIndex()
        c_item = self._item_from_index(child)
        p_item = c_item.parent
        if p_item is None or p_item is self._root:
            return QModelIndex()
        return self.createIndex(p_item.row(), 0, p_item)

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if (
            orientation == Qt.Orientation.Horizontal
            and role == Qt.ItemDataRole.DisplayRole
            and 0 <= section < len(self.COLUMNS)
        ):
            return self.COLUMNS[section]
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        base = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        item = self._item_from_index(index)
        if index.column() == 0 and item.check_key is not None:
            base |= Qt.ItemFlag.ItemIsUserCheckable
        return base

    def data(
        self,
        index: QModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if not index.isValid():
            return None
        item = self._item_from_index(index)
        col = index.column()
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            if col == 0:
                return item.col0
            if col == 1:
                if item.col1 is None:
                    if self._doc is not None and item.param_def is not None:
                        item.col1 = _format_pdef_value(self._doc, item.param_def, self._helper)
                    else:
                        item.col1 = ""
                return item.col1
            if col == 2:
                return item.col2
        elif role == Qt.ItemDataRole.CheckStateRole and col == 0 and item.check_key is not None:
            return Qt.CheckState.Checked if item.checked else Qt.CheckState.Unchecked
        elif role == Qt.ItemDataRole.DecorationRole and col == 0 and item.badge_color is not None:
            return _color_icon(item.badge_color)
        return None

    def setData(
        self,
        index: QModelIndex,
        value: Any,
        role: int = Qt.ItemDataRole.EditRole,
    ) -> bool:
        if not index.isValid():
            return False
        item = self._item_from_index(index)
        if role == Qt.ItemDataRole.CheckStateRole and index.column() == 0 and item.check_key is not None:
            checked = Qt.CheckState(value) == Qt.CheckState.Checked
            if item.checked != checked:
                item.checked = checked
                self._visibility_states[item.check_key] = checked
                self.dataChanged.emit(index, index, [Qt.ItemDataRole.CheckStateRole])
                self.visibility_changed.emit(item.check_key, checked)
            return True
        return False


class ParameterTreePanel(QWidget):
    """Filterable `QTreeView` panel wrapping `ParameterTreeModel`."""

    visibility_changed = pyqtSignal(str, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("param_tree_panel")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter:", self))
        self.filter_edit = QLineEdit(self)
        self.filter_edit.setObjectName("param_tree_filter")
        self.filter_edit.setPlaceholderText("Search nodes, phases, sites, values...")
        filter_row.addWidget(self.filter_edit)
        layout.addLayout(filter_row)

        self.source_model = ParameterTreeModel(self)
        self.proxy_model = QSortFilterProxyModel(self)
        self.proxy_model.setSourceModel(self.source_model)
        self.proxy_model.setRecursiveFilteringEnabled(True)
        self.proxy_model.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.proxy_model.setFilterKeyColumn(-1)

        self.tree_view = QTreeView(self)
        self.tree_view.setObjectName("param_tree_view")
        self.tree_view.setModel(self.proxy_model)
        self.tree_view.setAlternatingRowColors(True)
        self.tree_view.setUniformRowHeights(True)
        layout.addWidget(self.tree_view)

        self.filter_edit.textChanged.connect(self._on_filter_changed)
        self.source_model.visibility_changed.connect(self.visibility_changed)

    def _on_filter_changed(self, text: str) -> None:
        stripped = text.strip()
        if stripped:
            self.source_model.ensure_all_fetched()
        self.proxy_model.setFilterFixedString(stripped)
        if self.source_model.item_count <= 1500:
            self.tree_view.expandAll()
        elif stripped:
            self.tree_view.expandToDepth(1)
        else:
            self.tree_view.expandToDepth(0)

    def set_document(self, doc: InpDocument | None) -> None:
        self.source_model.set_document(doc)
        if self.source_model.item_count <= 1500:
            self.tree_view.expandAll()
            for col in range(len(ParameterTreeModel.COLUMNS)):
                self.tree_view.resizeColumnToContents(col)
        else:
            self.tree_view.expandToDepth(0)
            self.tree_view.setColumnWidth(0, 220)
            self.tree_view.setColumnWidth(1, 180)
            self.tree_view.setColumnWidth(2, 70)


__all__ = ["ParameterTreeModel", "ParameterTreePanel"]
