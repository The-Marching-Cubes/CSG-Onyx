import sys
from pathlib import Path
import re
import traceback

from PySide6.QtCore import (
   Qt,
   QSize,
   QTimer,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QSyntaxHighlighter,
    QTextCharFormat,
    QKeySequence,
    QPainter, 
    QTextFormat,
)
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QTextEdit,
    QPlainTextEdit,
    QLabel,
    QPushButton,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QSplitter,
    QMessageBox,
)

# Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scriptlang"))

from scriptlang.translator import translate, BUILTINS, TranslateError, ParseError, LexerError
from viewport import ViewportWidget

EXAMPLE_SCRIPT = """# Example: rounded cube with three holes through it
> set unit length mm;

body = intersect(cube(10), sphere(13.5));
hole = cylinder(5.5, 20);
hole_x = apply(rotate({0, pi() / 2, 0}), hole);
hole_y = apply(rotate({pi() / 2, 0, 0}), hole);

subtract(body, hole, hole_x, hole_y);
"""


class LineNumberArea(QWidget):
    """Widget that displays line numbers beside the editor."""

    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor

    def sizeHint(self):
        return QSize(self.editor.line_number_area_width(), 0)

    def paintEvent(self, event):
        self.editor.line_number_area_paint_event(event)


class CodeEditor(QPlainTextEdit):
    """Code editor with line numbers, highlighting and indentation."""

    def __init__(self):
        super().__init__()

        self.line_number_area = LineNumberArea(self)

        self.blockCountChanged.connect(
            self.update_line_number_area_width
        )

        self.updateRequest.connect(
            self.update_line_number_area
        )

        self.cursorPositionChanged.connect(
            self.highlight_current_line
        )

        self.update_line_number_area_width(0)
        self.highlight_current_line()

    def line_number_area_width(self):
        digits = len(str(max(1, self.blockCount())))

        return 15 + self.fontMetrics().horizontalAdvance("9") * digits

    def update_line_number_area_width(self, _):
        self.setViewportMargins(
            self.line_number_area_width(), 0, 0, 0
        )

    def update_line_number_area(self, rect, dy):
        if dy:
            self.line_number_area.scroll(0, dy)
        else:
            self.line_number_area.update(
                0, rect.y(),
                self.line_number_area.width(),
                rect.height()
            )

        if rect.contains(self.viewport().rect()):
            self.update_line_number_area_width(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)

        rect = self.contentsRect()

        self.line_number_area.setGeometry(
            rect.left(),
            rect.top(),
            self.line_number_area_width(),
            rect.height()
        )

    def line_number_area_paint_event(self, event):
        painter = QPainter(self.line_number_area)

        painter.fillRect(event.rect(), QColor("#21252B"))

        block = self.firstVisibleBlock()
        block_number = block.blockNumber()

        top = int(
            self.blockBoundingGeometry(block)
            .translated(self.contentOffset()).top()
        )

        bottom = top + int(self.blockBoundingRect(block).height())

        while block.isValid() and top <= event.rect().bottom():

            if block.isVisible() and bottom >= event.rect().top():
                number = str(block_number + 1)

                painter.setPen(QColor("#7F848E"))

                painter.drawText(
                    0,
                    top,
                    self.line_number_area.width() - 6,
                    self.fontMetrics().height(),
                    Qt.AlignmentFlag.AlignRight,
                    number
                )

            block = block.next()
            top = bottom
            bottom = top + int(self.blockBoundingRect(block).height())

            block_number += 1

    def highlight_current_line(self):
        selections = []

        if not self.isReadOnly():
            selection = QTextEdit.ExtraSelection()

            selection.format.setBackground(
                QColor("#2C323C")
            )

            selection.format.setProperty(
                QTextFormat.Property.FullWidthSelection,
                True
            )

            selection.cursor = self.textCursor()
            selection.cursor.clearSelection()

            selections.append(selection)

        self.setExtraSelections(selections)

    def keyPressEvent(self, event):
        # Automatically preserve indentation when pressing Enter
        if event.key() in (
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter
        ):
            current_line = self.textCursor().block().text()

            indentation = re.match(
                r"[ \t]*", current_line
            ).group()

            super().keyPressEvent(event)

            self.textCursor().insertText(indentation)
            return

        super().keyPressEvent(event)

import scriptlang.tokenizer as tokenizer

def make_format(color, italic=False, bold=False):
    format = QTextCharFormat()
    format.setForeground(QColor(color))
    format.setFontItalic(italic)
    if bold:
        format.setFontWeight(QFont.Weight.Bold)
    return format

class ScriptHighlighter(QSyntaxHighlighter):
    """Basic syntax highlighting for CSG:Onyx scripts."""

    IN_BLOCK_COMMENT = 1
    BLOCK_COMMENT = "_block comment"

    def __init__(self, document):
        super().__init__(document)

        tokens = tokenizer.tokens
        self.names = [name for name, _ in tokens]
        self.master = re.compile("|".join(
            f"(?P<t{i}>{pattern})" for i, (_, pattern) in enumerate(tokens)
        ))


        # every function the translator knows about
        self.commands = set(BUILTINS) | {"show", "hide"}

        # Formats
        f_command =     make_format("#4FC1FF",bold=True)
        f_comment =     make_format("#7F848E",italic=True)
        f_operator =    make_format("#CCCCCC")
        f_parenth =     make_format("#FFD700")
        f_bracket =     make_format("#36BD9B")
        f_id =          make_format("#9CDCFE")
        f_number =      make_format("#B5CEA8")
        f_error =       make_format("#FF5555",bold=True)

        self.formats = {
            "_block comment":   f_comment,
            "_line comment":    f_comment,
            "number":           f_number,
            "id":               f_id,
            **{op:f_operator for op in ["+","-","*","/","^","%","=",";",","]},
            **{p :f_parenth for p in ["(",")"]},
            **{b :f_bracket for b in ["{","}"]},
        }
        self.command_format = f_command
        self.error_format = f_error

    def _format_for(self, name, lexeme):
        if name == "id" and lexeme in self.commands:
            return self.command_format
        return self.formats.get(name)

    
    def highlightBlock(self, text):
        self.setCurrentBlockState(0)
        pos = 0

        # Continue a block comment from the previous line
        if self.previousBlockState() == self.IN_BLOCK_COMMENT:
            comment_fmt = self.formats[self.BLOCK_COMMENT]
            end = text.find("<#")
            if end == -1:
                self.setFormat(0, len(text), comment_fmt)
                self.setCurrentBlockState(self.IN_BLOCK_COMMENT)
                return
            pos = end + 2
            self.setFormat(0, pos, comment_fmt)

        while pos < len(text):
            m = self.master.match(text, pos)

            if m is None or m.end() == pos:
                # Character no token matches
                self.setFormat(pos, 1, self.error_format)
                pos += 1
                continue

            name = self.names[int(m.lastgroup[1:])]
            lexeme = m.group()

            fmt = self._format_for(name, lexeme)
            if fmt is not None:
                self.setFormat(pos, len(lexeme), fmt)

            if name == self.BLOCK_COMMENT and not lexeme.endswith("<#"):
                self.setCurrentBlockState(self.IN_BLOCK_COMMENT)

            pos = m.end()

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.current_file = None

        self.setWindowTitle("CSG:Onyx")
        self.resize(1200, 750)

        self.create_editor()
        self.create_viewport()
        self.create_output()
        self.create_layout()
        self.create_menus()
        self.apply_theme()

        # re-run the script a moment after typing stops
        self.auto_run = True
        self.run_timer = QTimer(self)
        self.run_timer.setSingleShot(True)
        self.run_timer.setInterval(400)
        self.run_timer.timeout.connect(self.run_script)
        self.editor.textChanged.connect(self.schedule_run)

        self.framed_bounds = None
        self.run_script()

    def create_editor(self):
        self.editor = CodeEditor()
        self.editor.setPlaceholderText(
            "Write your CSG:Onyx script here..."
        )

        font = QFont("Consolas", 12)
        self.editor.setFont(font)

        self.highlighter = ScriptHighlighter(
            self.editor.document()
        )

        self.editor.setPlainText(EXAMPLE_SCRIPT)

    def create_viewport(self):
        # WebGPU raymarched view of the model's SDF.
        # Left drag: orbit, right/middle drag: pan, wheel: zoom, Home: reset.
        self.viewport = ViewportWidget()
        self.viewport.setMinimumSize(200, 200)

    def create_output(self):
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText(
            "Script output and errors will appear here..."
        )

        self.output.setMaximumBlockCount(1000)

    def create_layout(self):
        run_button = QPushButton("Run")
        run_button.setToolTip("Run script (F5)")
        run_button.clicked.connect(self.run_script)

        save_button = QPushButton("Save")
        save_button.clicked.connect(self.save_script)

        reset_view_button = QPushButton("Reset View")
        reset_view_button.clicked.connect(self.viewport.reset_view)

        toolbar = QHBoxLayout()
        toolbar.addWidget(run_button)
        toolbar.addWidget(save_button)
        toolbar.addStretch()
        toolbar.addWidget(reset_view_button)

        top_splitter = QSplitter(
            Qt.Orientation.Horizontal
        )
        top_splitter.addWidget(self.editor)
        top_splitter.addWidget(self.viewport)
        top_splitter.setSizes([500, 700])

        self.main_splitter = QSplitter(
            Qt.Orientation.Vertical
        )
        self.main_splitter.addWidget(top_splitter)
        self.main_splitter.addWidget(self.output)
        self.main_splitter.setSizes([550, 180])

        layout = QVBoxLayout()
        layout.addLayout(toolbar)
        layout.addWidget(self.main_splitter)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def create_menus(self):
        # File menu
        file_menu = self.menuBar().addMenu("File")

        new_action = QAction("New", self)
        new_action.setShortcut(QKeySequence.StandardKey.New)
        new_action.triggered.connect(self.new_script)

        open_action = QAction("Open", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.open_script)

        save_action = QAction("Save", self)
        save_action.setShortcut(QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self.save_script)

        save_as_action = QAction("Save As", self)
        save_as_action.triggered.connect(self.save_script_as)

        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)

        file_menu.addAction(new_action)
        file_menu.addAction(open_action)
        file_menu.addAction(save_action)
        file_menu.addAction(save_as_action)
        file_menu.addSeparator()
        file_menu.addAction(exit_action)

        # Edit menu
        edit_menu = self.menuBar().addMenu("Edit")

        undo_action = QAction("Undo", self)
        undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        undo_action.triggered.connect(self.editor.undo)

        redo_action = QAction("Redo", self)
        redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        redo_action.triggered.connect(self.editor.redo)

        run_action = QAction("Run", self)
        run_action.setShortcuts([QKeySequence("F5"), QKeySequence("Ctrl+Return")])
        run_action.triggered.connect(self.run_script)

        edit_menu.addAction(undo_action)
        edit_menu.addAction(redo_action)
        edit_menu.addSeparator()
        edit_menu.addAction(run_action)

        # View menu
        view_menu = self.menuBar().addMenu("View")

        output_action = QAction("Toggle Output Panel", self)
        output_action.setCheckable(True)
        output_action.setChecked(True)
        output_action.triggered.connect(
            lambda checked: self.output.setVisible(checked)
        )

        view_menu.addAction(output_action)
        view_menu.addSeparator()

        reset_view_action = QAction("Reset View", self)
        reset_view_action.triggered.connect(self.viewport.reset_view)

        grid_action = QAction("Show Grid and Axes", self)
        grid_action.setCheckable(True)
        grid_action.setChecked(True)
        grid_action.triggered.connect(self.viewport.set_grid_visible)

        auto_run_action = QAction("Auto Run While Typing", self)
        auto_run_action.setCheckable(True)
        auto_run_action.setChecked(True)
        auto_run_action.triggered.connect(self.set_auto_run)

        view_menu.addAction(reset_view_action)
        view_menu.addAction(grid_action)
        view_menu.addAction(auto_run_action)

    def new_script(self):
        self.framed_bounds = None
        self.editor.clear()
        self.current_file = None
        self.statusBar().showMessage("New script")

    def open_script(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open CSG Script",
            "",
            "CSG Scripts (*.csg);;All Files (*)"
        )

        if filename:
            try:
                with open(filename, "r", encoding="utf-8") as file:
                    text = file.read()
                self.framed_bounds = None
                self.editor.setPlainText(text)

                self.current_file = filename
                self.statusBar().showMessage(
                    f"Opened {filename}"
                )

            except OSError as error:
                QMessageBox.critical(
                    self, "Open Error", str(error)
                )

    def save_script(self):
        if self.current_file:
            self.write_file(self.current_file)
        else:
            self.save_script_as()

    def save_script_as(self):
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save CSG Script",
            "",
            "CSG Scripts (*.csg);;All Files (*)"
        )

        if filename:
            self.current_file = filename
            self.write_file(filename)

    def write_file(self, filename):
        try:
            with open(filename, "w", encoding="utf-8") as file:
                file.write(self.editor.toPlainText())

            self.statusBar().showMessage(
                f"Saved {filename}"
            )

        except OSError as error:
            QMessageBox.critical(
                self, "Save Error", str(error)
            )

    def schedule_run(self):
        if self.auto_run:
            self.run_timer.start()

    def set_auto_run(self, enabled):
        self.auto_run = enabled
        if not enabled:
            self.run_timer.stop()

    def run_script(self):
        self.run_timer.stop()
        source_code = self.editor.toPlainText()

        try:
            result = translate(source_code)
        except (ParseError, LexerError, TranslateError) as error:
            self.output.setPlainText(f"Error: {error}")
            self.statusBar().showMessage("Script has errors, viewport shows the last good run")
            return
        except Exception:
            # a bug in the translator, show it instead of crashing the app
            self.output.setPlainText(
                "Internal error in the translator:\n\n" + traceback.format_exc()
            )
            self.statusBar().showMessage("Internal error")
            return

        shader_error = self.viewport.set_sdf(result.wgsl)
        if shader_error:
            self.output.setPlainText(
                "Internal error, the generated WGSL didn't compile:\n\n"
                + shader_error + "\n\n" + result.wgsl
            )
            self.statusBar().showMessage("Internal error")
            return

        self.update_framing(result.bounds)

        plural = "" if result.shown == 1 else "s"
        self.output.setPlainText(
            f"OK, showing {result.shown} solid{plural}.\n\n"
            "Generated WGSL:\n" + result.wgsl
        )
        self.statusBar().showMessage(f"Showing {result.shown} solid{plural}")

    def update_framing(self, bounds):
        """Zoom to fit the model on the first run, or when its size/place changes a lot."""
        if bounds is None:
            return
        center, radius = bounds
        old = self.framed_bounds
        if old is not None:
            old_center, old_radius = old
            moved = sum((a - b) ** 2 for a, b in zip(center, old_center)) ** 0.5
            if 0.5 < radius / old_radius < 2 and moved < old_radius:
                # small edit, leave the camera where the user put it
                self.viewport.set_home(center, radius)
                return
        self.framed_bounds = bounds
        self.viewport.frame(center, radius)

    def apply_theme(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #282C34;
            }

            QMenuBar {
                background-color: #21252B;
                color: #ABB2BF;
                padding: 4px;
            }

            QMenuBar::item:selected {
                background-color: #3E4451;
            }

            QMenu {
                background-color: #21252B;
                color: #ABB2BF;
            }

            QMenu::item:selected {
                background-color: #3E4451;
            }

            QPlainTextEdit {
                background-color: #1E2227;
                color: #ABB2BF;
                border: 1px solid #3E4451;
                padding: 8px;
                selection-background-color: #3E4451;
            }

            QLabel {
                background-color: #21252B;
                color: #7F848E;
                border: 1px solid #3E4451;
                font-size: 16px;
            }

            QPushButton {
                background-color: #3E4451;
                color: #FFFFFF;
                border: none;
                padding: 8px 18px;
                border-radius: 3px;
            }

            QPushButton:hover {
                background-color: #528BFF;
            }

            QStatusBar {
                background-color: #21252B;
                color: #ABB2BF;
            }

            QSplitter::handle {
                background-color: #3E4451;
            }
        """)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
