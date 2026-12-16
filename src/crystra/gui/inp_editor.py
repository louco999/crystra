"""Syntax-highlighted `.inp` / `.out` editors with line-number gutter and brace matching."""

from __future__ import annotations

import difflib
import re
from pathlib import Path

from PyQt6.QtCore import QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QKeyEvent,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QShortcut,
    QSyntaxHighlighter,
    QTextBlock,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

TOPAS_KEYWORDS: frozenset[str] = frozenset(
    {
        "xdd",
        "xdd_scr",
        "str",
        "hkl_Is",
        "d_Is",
        "xo_Is",
        "fit_obj",
        "site",
        "rigid",
        "bkg",
        "lam",
        "peak_type",
        "space_group",
        "mag_space_group",
        "phase_name",
        "a",
        "b",
        "c",
        "al",
        "be",
        "ga",
        "x",
        "y",
        "z",
        "occ",
        "beq",
        "u11",
        "u22",
        "u33",
        "u12",
        "u13",
        "u23",
        "scale",
        "iters",
        "do_errors",
        "r_wp",
        "r_p",
        "r_exp",
        "gof",
        "MVW",
        "indexing",
        "charge_flipping",
        "pdf_data",
        "pdf_generate",
        "generate_stack_sequences",
        "view_structure",
        "ymin_on_ymax",
        "la",
        "lo",
        "lh",
        "lg",
        "lo_ref",
        "prm",
        "local",
        "min",
        "max",
        "del",
        "update",
        "stop_when",
        "val_on_continue",
        "point_for_site",
        "z_matrix",
        "rotate",
        "translate",
        "operate_on_points",
        "start_values_from_site",
        "out",
        "xdd_out",
        "phase_out",
        "atom_out",
        "load",
        "out_record",
        "out_fmt",
        "out_eqn",
        "for",
        "xdds",
        "strs",
        "if",
        "else",
        "continue_after_convergence",
        "chi2_convergence_criteria",
        "marquardt_constant",
        "bootstrap_errors",
        "C_matrix_normalized",
        "approximate_A",
        "temperature",
        "Auto_T",
        "penalty",
        "restraint",
        "fourier_map",
        "occ_merge",
        "dummy_str",
        "lp_search",
        "try_space_groups",
        "layer",
        "stack",
        "SF_smooth",
        "mlx",
        "mly",
        "mlz",
        "mg",
        "mag_only",
        "grs_interaction",
        "molecular_dynamics",
        "TCHZ_Peak_Type",
        "Simple_Axial_Model",
        "Zero_Error",
        "Specimen_Displacement",
        "LP_Factor",
        "CS_L",
        "CS_G",
        "Strain_L",
        "Strain_G",
        "One_on_X",
        "user_y",
        "neutron_data",
        "ux",
        "uy",
        "uz",
        "ua",
        "ub",
        "uc",
        "qx",
        "qy",
        "qz",
        "qa",
        "qb",
        "qc",
        "tx",
        "ty",
        "tz",
        "ta",
        "tb",
        "tc",
        "angle",
        "start_X",
        "finish_X",
        "min_X",
        "max_X",
        "exclude",
        "fn",
        "def",
        "noinline",
        "Get",
        "Prm_There",
        "Obj_There",
        "Error",
        "Sum",
        "For",
    }
)

PREPROCESSOR_DIRECTIVES: frozenset[str] = frozenset(
    {
        "#include",
        "#define",
        "#undef",
        "#ifdef",
        "#ifndef",
        "#if",
        "#elseif",
        "#else",
        "#endif",
        "#prm",
        "#out",
        "#list",
        "#seed",
        "#end",
        "#delete_macros",
        "#m_if",
        "#m_ifarg",
        "#m_argu",
        "#m_unique",
        "#m_prm",
        "#m_out",
        "macro",
    }
)


def _make_format(
    color: str,
    *,
    bold: bool = False,
    italic: bool = False,
) -> QTextCharFormat:
    fmt = QTextCharFormat()
    fmt.setForeground(QColor(color))
    if bold:
        fmt.setFontWeight(QFont.Weight.Bold)
    if italic:
        fmt.setFontItalic(True)
    return fmt


_HL_BLK_RE = re.compile(r"/\*|\*/")
_HL_SCAN_RE = re.compile(r"/\*|'|\"|[#@!]|(?:[^\W0-9_]|_)[\w$]*|[0-9+\-.]")


class InpSyntaxHighlighter(QSyntaxHighlighter):
    """Syntax highlighter for TOPAS `.inp` and `.out` scripts."""

    def __init__(self, document: QTextDocument | None = None) -> None:
        super().__init__(document)
        self._fmt_keyword = _make_format("#0055AA", bold=True)
        self._fmt_preproc = _make_format("#7B2CBF", bold=True)
        self._fmt_comment = _make_format("#4F772D", italic=True)
        self._fmt_string = _make_format("#A31515")
        self._fmt_refine = _make_format("#D9480F", bold=True)
        self._fmt_number = _make_format("#098658")
        self._deferred_cutoff_block: int = -1
        self._chunk_next_block: int = 0
        self._chunk_generation: int = 0
        self.is_rehighlighting: bool = False
        self._chunk_timer = QTimer(self)
        self._chunk_timer.setSingleShot(True)
        self._chunk_timer.timeout.connect(self._highlight_next_chunk)

    def start_deferred_highlighting(self, sync_blocks: int = 160) -> None:
        self._chunk_generation += 1
        self._chunk_timer.stop()
        doc = self.document()
        if doc is None or doc.blockCount() <= 2000:
            self._deferred_cutoff_block = -1
            return
        self._deferred_cutoff_block = max(1, int(sync_blocks))
        self._chunk_next_block = self._deferred_cutoff_block + 1
        self._chunk_timer.start(25)

    def reset_sync_highlighting(self) -> None:
        self._chunk_generation += 1
        self._chunk_timer.stop()
        self._deferred_cutoff_block = -1

    def ensure_highlighted_up_to(self, block_num: int) -> None:
        if self._deferred_cutoff_block < 0 or block_num <= self._deferred_cutoff_block:
            return
        doc = self.document()
        if doc is None:
            return
        old_cut = self._deferred_cutoff_block
        new_cut = min(doc.blockCount() - 1, max(block_num + 60, old_cut))
        self._deferred_cutoff_block = new_cut
        blk = doc.findBlockByNumber(old_cut + 1)
        prev_hl = self.is_rehighlighting
        self.is_rehighlighting = True
        try:
            while blk.isValid() and blk.blockNumber() <= new_cut:
                self.rehighlightBlock(blk)
                blk = blk.next()
        finally:
            self.is_rehighlighting = prev_hl

    def _highlight_next_chunk(self) -> None:
        doc = self.document()
        if doc is None or self._deferred_cutoff_block < 0:
            self._deferred_cutoff_block = -1
            return
        total = doc.blockCount()
        start_b = max(self._deferred_cutoff_block + 1, self._chunk_next_block)
        if start_b >= total:
            self._deferred_cutoff_block = -1
            return
        end_b = min(total - 1, start_b + 399)
        self._deferred_cutoff_block = end_b
        blk = doc.findBlockByNumber(start_b)
        prev_hl = self.is_rehighlighting
        self.is_rehighlighting = True
        try:
            while blk.isValid() and blk.blockNumber() <= end_b:
                self.rehighlightBlock(blk)
                blk = blk.next()
        finally:
            self.is_rehighlighting = prev_hl
        self._chunk_next_block = end_b + 1
        if self._chunk_next_block < total:
            self._chunk_timer.start(25)
        else:
            self._deferred_cutoff_block = -1

    @staticmethod
    def _is_ident_start(ch: str) -> bool:
        return ch.isalpha() or ch == "_"

    @staticmethod
    def _is_ident_char(ch: str) -> bool:
        return ch.isalnum() or ch in ("_", "$")

    @staticmethod
    def _try_scan_number(text: str, pos: int) -> int | None:
        n = len(text)
        if pos >= n:
            return None
        i = pos
        if text[i] in "+-":
            if i + 1 >= n or not (text[i + 1].isdigit() or text[i + 1] == "."):
                return None
            i += 1
        has_digits = False
        while i < n and text[i].isdigit():
            has_digits = True
            i += 1
        if i < n and text[i] == ".":
            i += 1
            while i < n and text[i].isdigit():
                has_digits = True
                i += 1
        if not has_digits:
            return None
        if i < n and text[i] in "eE":
            j = i + 1
            if j < n and text[j] in "+-":
                j += 1
            if j < n and text[j].isdigit():
                i = j
                while i < n and text[i].isdigit():
                    i += 1
        if i < n and (text[i].isalpha() or text[i] in ("_", "$")):
            return None
        return i

    def highlightBlock(self, text: str | None) -> None:
        if text is None:
            self.setCurrentBlockState(0)
            return
        if self._deferred_cutoff_block >= 0 and self.currentBlock().blockNumber() > self._deferred_cutoff_block:
            self.setCurrentBlockState(0)
            return

        n = len(text)
        block_depth = max(0, self.previousBlockState())
        i = 0

        if block_depth > 0:
            start = 0
            while i < n and block_depth > 0:
                mb = _HL_BLK_RE.search(text, i)
                if mb is None:
                    i = n
                    break
                block_depth += 1 if mb.group(0) == "/*" else -1
                i = mb.end()
            self.setFormat(start, i - start, self._fmt_comment)
            if i >= n:
                self.setCurrentBlockState(block_depth)
                return

        while i < n:
            m = _HL_SCAN_RE.search(text, i)
            if m is None:
                break
            pos = m.start()
            tok = m.group(0)

            if tok == "/*":
                start = pos
                block_depth = 1
                i = pos + 2
                while i < n and block_depth > 0:
                    mb = _HL_BLK_RE.search(text, i)
                    if mb is None:
                        i = n
                        break
                    block_depth += 1 if mb.group(0) == "/*" else -1
                    i = mb.end()
                self.setFormat(start, i - start, self._fmt_comment)
                continue

            if tok == "'":
                self.setFormat(pos, n - pos, self._fmt_comment)
                break

            if tok == '"':
                qend = text.find('"', pos + 1)
                i = (qend + 1) if qend != -1 else n
                self.setFormat(pos, i - pos, self._fmt_string)
                continue

            ch = tok[0]
            if ch in ("@", "!"):
                self.setFormat(pos, 1, self._fmt_refine)
                i = pos + 1
                continue

            if ch == "#":
                start = pos
                i = pos + 1
                while i < n and self._is_ident_char(text[i]):
                    i += 1
                word = text[start:i]
                if word in PREPROCESSOR_DIRECTIVES:
                    self.setFormat(start, i - start, self._fmt_preproc)
                continue

            if self._is_ident_start(ch):
                i = m.end()
                if tok in PREPROCESSOR_DIRECTIVES:
                    self.setFormat(pos, i - pos, self._fmt_preproc)
                elif tok in TOPAS_KEYWORDS:
                    self.setFormat(pos, i - pos, self._fmt_keyword)
                continue

            prev_ok = pos == 0 or not self._is_ident_char(text[pos - 1])
            if prev_ok:
                end_num = self._try_scan_number(text, pos)
                if end_num is not None:
                    self.setFormat(pos, end_num - pos, self._fmt_number)
                    i = end_num
                    continue

            i = pos + 1

        self.setCurrentBlockState(block_depth)


class _LineNumberArea(QWidget):
    """Gutter widget painting 1-based line numbers for `QPlainTextEdit` editors."""

    def __init__(self, editor: _GutterCodeEdit) -> None:
        super().__init__(editor)
        self._editor = editor

    def sizeHint(self) -> QSize:
        return QSize(self._editor.line_number_area_width(), 0)

    def paintEvent(self, event: QPaintEvent | None) -> None:
        if event is not None:
            self._editor.line_number_area_paint_event(event)


class _GutterCodeEdit(QPlainTextEdit):
    """Base monospace `QPlainTextEdit` with line-number gutter, brace highlight, and error line."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setPointSize(10)
        self.setFont(font)
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * 3)

        self._error_line: int | None = None
        self._line_number_area = _LineNumberArea(self)

        self.blockCountChanged.connect(self._update_line_number_area_width)
        self.updateRequest.connect(self._update_line_number_area)
        self.cursorPositionChanged.connect(self._refresh_extra_selections)

        self.highlighter = InpSyntaxHighlighter(self.document())
        self._update_line_number_area_width(0)
        self._refresh_extra_selections()

    def setPlainText(self, text: str) -> None:  # type: ignore[override]
        n_lines = text.count("\n") + 1
        if n_lines > 2000:
            self.highlighter.reset_sync_highlighting()
            self.highlighter._deferred_cutoff_block = 160
            super().setPlainText(text)
            self.highlighter.start_deferred_highlighting(sync_blocks=160)
        else:
            self.highlighter.reset_sync_highlighting()
            super().setPlainText(text)

    def line_number_area_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 10 + self.fontMetrics().horizontalAdvance("9") * digits

    def _update_line_number_area_width(self, _new_block_count: int) -> None:
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)

    def _update_line_number_area(self, rect: QRect, dy: int) -> None:
        if dy:
            self._line_number_area.scroll(0, dy)
        else:
            self._line_number_area.update(
                0, rect.y(), self._line_number_area.width(), rect.height()
            )
        if rect.contains(self.viewport().rect()):
            self._update_line_number_area_width(0)

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        super().resizeEvent(event)
        cr = self.contentsRect()
        self._line_number_area.setGeometry(
            QRect(cr.left(), cr.top(), self.line_number_area_width(), cr.height())
        )

    def line_number_area_paint_event(self, event: QPaintEvent) -> None:
        painter = QPainter(self._line_number_area)
        painter.fillRect(event.rect(), QColor("#F3F4F6"))

        block: QTextBlock = self.firstVisibleBlock()
        block_number = block.blockNumber()
        top = round(
            self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
        )
        bottom = top + round(self.blockBoundingRect(block).height())

        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                number = str(block_number + 1)
                if self._error_line == block_number + 1:
                    painter.setPen(QColor("#C92A2A"))
                else:
                    painter.setPen(QColor("#6B7280"))
                painter.drawText(
                    0,
                    top,
                    self._line_number_area.width() - 4,
                    self.fontMetrics().height(),
                    Qt.AlignmentFlag.AlignRight,
                    number,
                )
            block = block.next()
            top = bottom
            bottom = top + round(self.blockBoundingRect(block).height())
            block_number += 1

    def set_error_line(self, line_no: int | None) -> None:
        """Highlight 1-based `line_no` with an error tint, or clear when `None`."""
        self._error_line = line_no if (line_no is not None and line_no >= 1) else None
        self._refresh_extra_selections()
        self._line_number_area.update()

    def _find_matching_brace(self, pos: int) -> int | None:
        doc = self.document()
        n = doc.characterCount()
        if pos < 0 or pos >= n:
            return None
        ch = doc.characterAt(pos)
        if ch == "{":
            depth = 0
            for idx in range(pos, n):
                c = doc.characterAt(idx)
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        return idx
        elif ch == "}":
            depth = 0
            for idx in range(pos, -1, -1):
                c = doc.characterAt(idx)
                if c == "}":
                    depth += 1
                elif c == "{":
                    depth -= 1
                    if depth == 0:
                        return idx
        return None

    def _refresh_extra_selections(self) -> None:
        selections: list[QTextEdit.ExtraSelection] = []

        # Current line highlight
        if not self.isReadOnly():
            cur_sel = QTextEdit.ExtraSelection()
            cur_sel.format.setBackground(QColor("#F8FAFC"))
            cur_sel.format.setProperty(QTextCharFormat.Property.FullWidthSelection, True)
            cur_sel.cursor = self.textCursor()
            cur_sel.cursor.clearSelection()
            selections.append(cur_sel)

        # Error line highlight
        if self._error_line is not None:
            blk = self.document().findBlockByNumber(self._error_line - 1)
            if blk.isValid():
                err_sel = QTextEdit.ExtraSelection()
                err_sel.format.setBackground(QColor("#FFE3E3"))
                err_sel.format.setProperty(
                    QTextCharFormat.Property.FullWidthSelection, True
                )
                c = QTextCursor(blk)
                c.clearSelection()
                err_sel.cursor = c
                selections.append(err_sel)

        # Matching brace highlight `{ }`
        cursor = self.textCursor()
        pos = cursor.position()
        doc = self.document()
        match_pair: tuple[int, int] | None = None
        for probe in (pos, pos - 1):
            if 0 <= probe < doc.characterCount() and doc.characterAt(probe) in ("{", "}"):
                mate = self._find_matching_brace(probe)
                if mate is not None:
                    match_pair = (probe, mate)
                    break
        if match_pair is not None:
            for bpos in match_pair:
                bsel = QTextEdit.ExtraSelection()
                bsel.format.setBackground(QColor("#DBEAFE"))
                bsel.format.setForeground(QColor("#1D4ED8"))
                c = self.textCursor()
                c.setPosition(bpos)
                c.movePosition(QTextCursor.MoveOperation.Right, QTextCursor.MoveMode.KeepAnchor)
                bsel.cursor = c
                selections.append(bsel)

        self.setExtraSelections(selections)


class InpCodeEditor(_GutterCodeEdit):
    """Editable `.inp` script editor with syntax highlighting and line numbers."""

    send_run_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("inp_editor")
        self.setReadOnly(False)
        self.setPlaceholderText("Open or type a Crystra .inp refinement script...")

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if (
            event is not None
            and (event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            self.send_run_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def apply_text_preserving_view(
        self,
        new_text: str,
        *,
        added_top_lines: int = 0,
    ) -> bool:
        """Replace text as a single undoable edit block while preserving cursor and scrollbars."""
        old_text = self.toPlainText()
        if old_text == new_text:
            return False

        vscroll = self.verticalScrollBar()
        hscroll = self.horizontalScrollBar()
        saved_v = vscroll.value() if vscroll is not None else 0
        saved_h = hscroll.value() if hscroll is not None else 0

        old_cur = self.textCursor()
        saved_block = old_cur.blockNumber()
        saved_col = old_cur.positionInBlock()

        doc = self.document()
        cur = QTextCursor(doc)
        cur.beginEditBlock()
        try:
            old_lines = old_text.split("\n")
            new_lines = new_text.split("\n")
            if not old_text or max(len(old_lines), len(new_lines)) > 2000:
                cur.select(QTextCursor.SelectionType.Document)
                cur.insertText(new_text)
            else:
                sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
                opcodes = sm.get_opcodes()
                if (
                    len(opcodes) == 1
                    and opcodes[0][0] == "replace"
                    and opcodes[0][1] == 0
                    and opcodes[0][2] == len(old_lines)
                ):
                    cur.select(QTextCursor.SelectionType.Document)
                    cur.insertText(new_text)
                else:
                    for tag, i1, i2, j1, j2 in reversed(opcodes):
                        if tag == "equal":
                            continue
                        if tag == "replace":
                            b_start = doc.findBlockByNumber(i1)
                            b_end = doc.findBlockByNumber(i2 - 1)
                            start_pos = b_start.position()
                            end_pos = b_end.position() + len(b_end.text())
                            cur.setPosition(start_pos)
                            cur.setPosition(end_pos, QTextCursor.MoveMode.KeepAnchor)
                            cur.insertText("\n".join(new_lines[j1:j2]))
                        elif tag == "insert":
                            ins_text = "\n".join(new_lines[j1:j2])
                            if i1 < len(old_lines):
                                b = doc.findBlockByNumber(i1)
                                cur.setPosition(b.position())
                                cur.insertText(ins_text + "\n")
                            else:
                                b = doc.findBlockByNumber(max(0, len(old_lines) - 1))
                                cur.setPosition(b.position() + len(b.text()))
                                cur.insertText("\n" + ins_text)
                        elif tag == "delete":
                            if i1 == 0 and i2 == len(old_lines):
                                cur.select(QTextCursor.SelectionType.Document)
                                cur.removeSelectedText()
                            elif i2 < len(old_lines):
                                start_pos = doc.findBlockByNumber(i1).position()
                                end_pos = doc.findBlockByNumber(i2).position()
                                cur.setPosition(start_pos)
                                cur.setPosition(end_pos, QTextCursor.MoveMode.KeepAnchor)
                                cur.removeSelectedText()
                            else:
                                b_prev = doc.findBlockByNumber(i1 - 1)
                                b_last = doc.findBlockByNumber(i2 - 1)
                                start_pos = b_prev.position() + len(b_prev.text())
                                end_pos = b_last.position() + len(b_last.text())
                                cur.setPosition(start_pos)
                                cur.setPosition(end_pos, QTextCursor.MoveMode.KeepAnchor)
                                cur.removeSelectedText()
        finally:
            cur.endEditBlock()

        max_block = max(0, doc.blockCount() - 1)
        target_block = max(0, min(max_block, saved_block + int(added_top_lines)))
        blk = doc.findBlockByNumber(target_block)
        if blk.isValid():
            restored_cur = self.textCursor()
            restored_cur.setPosition(blk.position() + min(saved_col, len(blk.text())))
            self.setTextCursor(restored_cur)

        if vscroll is not None:
            vscroll.setValue(min(saved_v, vscroll.maximum()))
        if hscroll is not None:
            hscroll.setValue(min(saved_h, hscroll.maximum()))
        return True


class InpEditorPanel(QWidget):
    """Wrapper widget for `INP Editor` dock with compact top Send & Run toolbar."""

    send_run_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("inp_editor_panel")

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        toolbar = QWidget(self)
        toolbar.setObjectName("inp_editor_toolbar")
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(4, 3, 4, 3)
        tb_layout.setSpacing(6)

        self.btn_send_and_run = QPushButton("发送并精修 / Send && Run", toolbar)
        self.btn_send_and_run.setObjectName("btn_send_and_run")
        self.btn_send_and_run.setToolTip(
            "Save linked .inp (if any), parse parameters, and run refinement (Ctrl+Enter)"
        )
        self.btn_send_and_run.setStyleSheet(
            "QPushButton {"
            "  background-color: #1D4ED8;"
            "  color: #FFFFFF;"
            "  font-weight: 600;"
            "  padding: 4px 10px;"
            "  border-radius: 3px;"
            "  border: 1px solid #1E40AF;"
            "}"
            "QPushButton:hover {"
            "  background-color: #2563EB;"
            "}"
            "QPushButton:pressed {"
            "  background-color: #1E40AF;"
            "}"
            "QPushButton:disabled {"
            "  background-color: #CBD5E1;"
            "  color: #64748B;"
            "  border: 1px solid #94A3B8;"
            "}"
        )
        self.btn_send_and_run.clicked.connect(self._emit_send_run)
        tb_layout.addWidget(self.btn_send_and_run)

        self.file_label = QLabel("Untitled", toolbar)
        self.file_label.setObjectName("inp_file_label")
        self.file_label.setStyleSheet("color: #475569; font-size: 11px;")
        tb_layout.addWidget(self.file_label, 1)

        self._layout.addWidget(toolbar)

        self.editor: QPlainTextEdit = InpCodeEditor(self)
        self.editor.send_run_requested.connect(self._emit_send_run)
        self._layout.addWidget(self.editor, 1)

        self._shortcut_return = QShortcut(QKeySequence("Ctrl+Return"), self)
        self._shortcut_return.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_return.activated.connect(self._emit_send_run)

        self._shortcut_enter = QShortcut(QKeySequence("Ctrl+Enter"), self)
        self._shortcut_enter.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_enter.activated.connect(self._emit_send_run)

    def _emit_send_run(self) -> None:
        if self.btn_send_and_run.isEnabled():
            self.send_run_requested.emit()

    def set_file_path(self, path: Path | str | None) -> None:
        if path is None:
            self.file_label.setText("Untitled")
            self.file_label.setToolTip("")
        else:
            p = Path(path)
            self.file_label.setText(p.name)
            self.file_label.setToolTip(str(p))

    def replace_editor(self, editor: QPlainTextEdit) -> None:
        old = self.editor
        if old is editor:
            return
        if hasattr(old, "send_run_requested"):
            try:
                old.send_run_requested.disconnect(self._emit_send_run)
            except (TypeError, RuntimeError):
                pass
        self._layout.removeWidget(old)
        old.setParent(None)
        editor.setParent(self)
        self._layout.insertWidget(1, editor, 1)
        self.editor = editor
        if hasattr(editor, "send_run_requested"):
            try:
                editor.send_run_requested.connect(self._emit_send_run)
            except (TypeError, RuntimeError):
                pass


class OutCodeViewer(_GutterCodeEdit):
    """Read-only `.out` script viewer with syntax highlighting and line numbers."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("out_viewer")
        self.setReadOnly(True)


__all__ = [
    "InpCodeEditor",
    "InpEditorPanel",
    "InpSyntaxHighlighter",
    "OutCodeViewer",
    "PREPROCESSOR_DIRECTIVES",
    "TOPAS_KEYWORDS",
]
