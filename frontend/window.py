"""The main window: editor, viewport, output panel, menus."""

import traceback

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QFont, QKeySequence
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QMainWindow, QMessageBox,
                               QPlainTextEdit, QPushButton, QSplitter, QVBoxLayout, QWidget)

from scriptlang import ScriptError, translate
from viewport import ViewportWidget

from .editor import CodeEditor
from .export_dialog import ExportController
from .highlighter import ScriptHighlighter
from .theme import STYLESHEET

EXAMPLE_SCRIPT = """# Example: rounded cube with three holes through it
> set unit length mm;

body = intersect(cube(10), sphere(13.5));
hole = cylinder(5.5, 20);
hole_x = apply(rotate({0, pi() / 2, 0}), hole);
hole_y = apply(rotate({pi() / 2, 0, 0}), hole);

subtract(body, hole, hole_x, hole_y);
"""

SCRIPT_FILTER = "CSG Scripts (*.csg);;All Files (*)"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.current_file = None
        self.framed_bounds = None
        self.last_result = None          # last script that translated and compiled

        self.setWindowTitle("CSG:Onyx")
        self.resize(1200, 750)

        self.create_editor()
        self.create_viewport()
        self.create_output()
        self.create_layout()
        self.create_menus()
        self.setStyleSheet(STYLESHEET)
        self.exporter = ExportController(self)

        # re-run the script a moment after typing stops
        self.auto_run = True
        self.run_timer = QTimer(self)
        self.run_timer.setSingleShot(True)
        self.run_timer.setInterval(400)
        self.run_timer.timeout.connect(self.run_script)
        self.editor.textChanged.connect(self.schedule_run)

        self.run_script()

    # ---- widgets -------------------------------------------------------------

    def create_editor(self):
        self.editor = CodeEditor()
        self.editor.setPlaceholderText("Write your CSG:Onyx script here...")
        self.editor.setFont(QFont("Consolas", 12))
        self.highlighter = ScriptHighlighter(self.editor.document())
        self.editor.setPlainText(EXAMPLE_SCRIPT)

    def create_viewport(self):
        # WebGPU raymarched view of the model's SDF.
        # Left drag: orbit, right/middle drag: pan, wheel: zoom, Home: reset.
        self.viewport = ViewportWidget()
        self.viewport.setMinimumSize(200, 200)

    def create_output(self):
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("Script output and errors will appear here...")
        self.output.setMaximumBlockCount(1000)

    def create_layout(self):
        run_button = QPushButton("Run")
        run_button.setToolTip("Run script (F5)")
        run_button.clicked.connect(self.run_script)

        save_button = QPushButton("Save")
        save_button.clicked.connect(self.save_script)

        export_button = QPushButton("Export Mesh")
        export_button.setToolTip("Export the shown solids as an OBJ or STL mesh (Ctrl+E)")
        export_button.clicked.connect(self.export_mesh)

        reset_view_button = QPushButton("Reset View")
        reset_view_button.clicked.connect(self.viewport.reset_view)

        toolbar = QHBoxLayout()
        toolbar.addWidget(run_button)
        toolbar.addWidget(save_button)
        toolbar.addWidget(export_button)
        toolbar.addStretch()
        toolbar.addWidget(reset_view_button)

        top_splitter = QSplitter(Qt.Orientation.Horizontal)
        top_splitter.addWidget(self.editor)
        top_splitter.addWidget(self.viewport)
        top_splitter.setSizes([500, 700])

        self.main_splitter = QSplitter(Qt.Orientation.Vertical)
        self.main_splitter.addWidget(top_splitter)
        self.main_splitter.addWidget(self.output)
        self.main_splitter.setSizes([550, 180])

        layout = QVBoxLayout()
        layout.addLayout(toolbar)
        layout.addWidget(self.main_splitter)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def _action(self, menu, text, slot, shortcut=None, checkable=False, checked=False):
        action = QAction(text, self)
        if isinstance(shortcut, list):
            action.setShortcuts(shortcut)
        elif shortcut is not None:
            action.setShortcut(shortcut)
        if checkable:
            action.setCheckable(True)
            action.setChecked(checked)
        # Always call through a lambda: PySide6 can pick the no-argument overload
        # of a signal for built-in slots (QWidget.setVisible got nothing), and an
        # optional parameter must not receive triggered()'s "checked" by accident.
        if checkable:
            action.toggled.connect(lambda on: slot(on))
        else:
            action.triggered.connect(lambda _checked=False: slot())
        menu.addAction(action)
        return action

    def create_menus(self):
        SK = QKeySequence.StandardKey
        file_menu = self.menuBar().addMenu("File")
        self._action(file_menu, "New", self.new_script, SK.New)
        self._action(file_menu, "Open", self.open_script, SK.Open)
        self._action(file_menu, "Save", self.save_script, SK.Save)
        self._action(file_menu, "Save As", self.save_script_as, SK.SaveAs)
        file_menu.addSeparator()
        self._action(file_menu, "Export Mesh...", self.export_mesh, QKeySequence("Ctrl+E"))
        file_menu.addSeparator()
        self._action(file_menu, "Exit", self.close)

        edit_menu = self.menuBar().addMenu("Edit")
        self._action(edit_menu, "Undo", self.editor.undo, SK.Undo)
        self._action(edit_menu, "Redo", self.editor.redo, SK.Redo)
        edit_menu.addSeparator()
        self._action(edit_menu, "Run", self.run_script,
                     [QKeySequence("F5"), QKeySequence("Ctrl+Return")])

        view_menu = self.menuBar().addMenu("View")
        self._action(view_menu, "Toggle Output Panel", self.output.setVisible,
                     checkable=True, checked=True)
        view_menu.addSeparator()
        self._action(view_menu, "Reset View", self.viewport.reset_view)
        self._action(view_menu, "Show Grid and Axes", self.viewport.set_grid_visible,
                     checkable=True, checked=True)
        self._action(view_menu, "Auto Run While Typing", self.set_auto_run,
                     checkable=True, checked=True)

    # ---- files -----------------------------------------------------------------

    def new_script(self):
        self.framed_bounds = None
        self.editor.clear()
        self.current_file = None
        self.statusBar().showMessage("New script")

    def open_script(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open CSG Script", "", SCRIPT_FILTER)
        if not filename:
            return
        try:
            with open(filename, "r", encoding="utf-8") as file:
                text = file.read()
        except OSError as error:
            QMessageBox.critical(self, "Open Error", str(error))
            return
        self.framed_bounds = None
        self.editor.setPlainText(text)
        self.current_file = filename
        self.statusBar().showMessage(f"Opened {filename}")

    def save_script(self):
        if self.current_file:
            self.write_file(self.current_file)
        else:
            self.save_script_as()

    def save_script_as(self):
        filename, _ = QFileDialog.getSaveFileName(self, "Save CSG Script", "", SCRIPT_FILTER)
        if filename:
            self.current_file = filename
            self.write_file(filename)

    def write_file(self, filename):
        try:
            with open(filename, "w", encoding="utf-8") as file:
                file.write(self.editor.toPlainText())
            self.statusBar().showMessage(f"Saved {filename}")
        except OSError as error:
            QMessageBox.critical(self, "Save Error", str(error))

    # ---- running -----------------------------------------------------------------

    def log(self, text):
        self.output.appendPlainText(text)

    def schedule_run(self):
        if self.auto_run:
            self.run_timer.start()

    def set_auto_run(self, enabled):
        self.auto_run = enabled
        if not enabled:
            self.run_timer.stop()

    def run_script(self):
        self.run_timer.stop()
        try:
            result = translate(self.editor.toPlainText())
        except ScriptError as error:
            self.output.setPlainText(f"Error: {error}")
            self.statusBar().showMessage("Script has errors, viewport shows the last good run")
            return
        except Exception:
            # a bug in the translator, show it instead of crashing the app
            self.output.setPlainText(
                "Internal error in the translator:\n\n" + traceback.format_exc())
            self.statusBar().showMessage("Internal error")
            return

        shader_error = self.viewport.set_sdf(result.wgsl)
        if shader_error:
            self.output.setPlainText(
                "Internal error, the generated WGSL didn't compile:\n\n"
                + shader_error + "\n\n" + result.wgsl)
            self.statusBar().showMessage("Internal error")
            return

        self.last_result = result
        self.update_framing(result.bounds)
        plural = "" if result.shown == 1 else "s"
        self.output.setPlainText(
            f"OK, showing {result.shown} solid{plural}.\n\nGenerated WGSL:\n" + result.wgsl)
        self.statusBar().showMessage(f"Showing {result.shown} solid{plural}")

    def export_mesh(self):
        """Mesh what the script shows now; a script with errors can't be exported."""
        self.run_script()
        try:
            result = translate(self.editor.toPlainText())
        except ScriptError as error:
            QMessageBox.warning(self, "Export Mesh",
                                f"Fix the script before exporting:\n\n{error}")
            return
        except Exception:
            return          # run_script already showed the internal error
        self.exporter.start(result, self.current_file)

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
