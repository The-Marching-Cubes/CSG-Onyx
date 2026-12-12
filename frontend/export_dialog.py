"""File > Export Mesh: options dialog, background worker, progress."""

import traceback
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QMessageBox, QProgressDialog,
                               QRadioButton, QSpinBox, QVBoxLayout, QWidget)

from meshing import (DETAIL_PRESETS, FORMATS, LENGTH_UNITS, ExportSettings, describe,
                     make_mesh_settings, unit_scale, voxel_for_detail)

from .theme import COLORS

REGION_LABELS = {
    "1km": "1 km cube around the origin",
    "fit": "Fit to the model's bounds",
    "custom": "Custom cube",
}


def _spin(lo, hi, value, decimals=6, step=None):
    box = QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setDecimals(decimals)
    box.setValue(value)
    box.setSingleStep(step or max(value / 10, 10 ** -decimals))
    box.setKeyboardTracking(False)
    return box


class ExportDialog(QDialog):
    """Collects MeshSettings and ExportSettings for one script result."""

    def __init__(self, result, parent=None, previous=None):
        super().__init__(parent)
        self.setWindowTitle("Export Mesh")
        self.result = result
        self.bounded = result.bounds is not None
        prev = previous or {}

        unit = prev.get("unit", result.length_unit)
        self.unit = unit

        # -- file
        self.format = QComboBox()
        for ext, label in FORMATS.items():
            self.format.addItem(label, ext)
        self.format.setCurrentIndex(max(0, self.format.findData(prev.get("format", ".obj"))))

        self.units = QComboBox()
        for name in LENGTH_UNITS:
            self.units.addItem(name, name)
        self.units.setCurrentIndex(self.units.findData(unit))
        self.units.setToolTip("One unit in the file is one of these. "
                              "Sizes in this dialog use it too.")

        file_box = QGroupBox("File")
        form = QFormLayout(file_box)
        form.addRow("Format", self.format)
        form.addRow("Units", self.units)

        # -- detail
        self.use_preset = QRadioButton("Preset")
        self.use_voxel = QRadioButton("Voxel size")
        self.preset = QComboBox()
        self.preset.addItems(list(DETAIL_PRESETS))
        self.preset.setCurrentText(prev.get("preset", "Normal"))
        default_voxel = (prev.get("voxel_m") or voxel_for_detail(result.bounds, "Normal")
                         or 1e-4)                  # 0.1 mm for models without bounds
        self.voxel = _spin(1e-6, 1e9, default_voxel / unit_scale(unit))
        if self.bounded and not prev.get("voxel_chosen"):
            self.use_preset.setChecked(True)
        else:
            self.use_voxel.setChecked(True)
        self.use_preset.setEnabled(self.bounded)
        if not self.bounded:
            self.use_preset.setToolTip("Needs bounded solids: a plane, repeat or "
                                       "helix_infinite is shown.")

        detail_box = QGroupBox("Detail")
        grid = QFormLayout(detail_box)
        grid.addRow(self.use_preset, self.preset)
        grid.addRow(self.use_voxel, self.voxel)

        # -- region
        self.region = QComboBox()
        for key, label in REGION_LABELS.items():
            self.region.addItem(label, key)
        self.region.setCurrentIndex(self.region.findData(prev.get("region", "1km")))
        if not self.bounded:
            self.region.model().item(self.region.findData("fit")).setEnabled(False)
            if self.region.currentData() == "fit":
                self.region.setCurrentIndex(self.region.findData("1km"))

        s = unit_scale(unit)
        c = prev.get("center_m", (0.0, 0.0, 0.0))
        self.center = [_spin(-1e12, 1e12, x / s, step=1.0) for x in c]
        self.half = _spin(1e-6, 1e12, prev.get("half_m", 0.1) / s, step=1.0)
        self.custom = QWidget()
        cform = QFormLayout(self.custom)
        cform.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        for box in self.center:
            row.addWidget(box)
        cform.addRow("Center x, y, z", row)
        cform.addRow("Half size", self.half)

        region_box = QGroupBox("Region")
        rlay = QVBoxLayout(region_box)
        rlay.addWidget(self.region)
        rlay.addWidget(self.custom)

        # -- options
        self.normals = QCheckBox("Smooth vertex normals (OBJ)")
        self.normals.setChecked(prev.get("normals", True))
        self.y_up = QCheckBox("Y axis up (for tools that expect Y-up)")
        self.y_up.setChecked(prev.get("y_up", False))
        self.max_bricks = QSpinBox()
        self.max_bricks.setRange(1, 1_000_000)
        self.max_bricks.setSuffix(" k")
        self.max_bricks.setValue(prev.get("max_bricks_k", 2000))
        self.max_bricks.setToolTip("Stop if the surface needs more bricks (8x8x8 voxels) "
                                   "than this. Mostly matters for unbounded solids.")
        self.max_triangles = QDoubleSpinBox()
        self.max_triangles.setRange(0.01, 1000)
        self.max_triangles.setDecimals(2)
        self.max_triangles.setSuffix(" M")
        self.max_triangles.setValue(prev.get("max_triangles_m", 10.0))
        self.max_triangles.setToolTip("Stop if the mesh would have more triangles than this. "
                                      "Welding needs roughly 250 bytes of memory per triangle.")
        self.reduce = QCheckBox("Use bigger voxels if a limit is reached")
        self.reduce.setChecked(prev.get("reduce", True))
        self.reduce.setToolTip("Off: stop with an error instead.")
        opt_box = QGroupBox("Options")
        oform = QFormLayout(opt_box)
        oform.addRow(self.normals)
        oform.addRow(self.y_up)
        oform.addRow("Brick limit", self.max_bricks)
        oform.addRow("Triangle limit", self.max_triangles)
        oform.addRow(self.reduce)

        # -- summary + buttons
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet(f"color: {COLORS['warning']};")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.export_button = self.buttons.addButton(
            "Export...", QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        for w in (file_box, detail_box, region_box, opt_box, self.summary, self.warning,
                  self.buttons):
            layout.addWidget(w)

        for w in (self.format, self.preset, self.region):
            w.currentIndexChanged.connect(self.refresh)
        self.units.currentIndexChanged.connect(self.unit_changed)
        for w in (self.use_preset, self.use_voxel, self.normals):
            w.toggled.connect(self.refresh)
        for w in (self.voxel, self.half, *self.center):
            w.valueChanged.connect(self.refresh)
        self.refresh()

    # ---- state ---------------------------------------------------------------

    def unit_changed(self):
        """Keep physical sizes when the unit changes."""
        new = self.units.currentData()
        k = unit_scale(self.unit) / unit_scale(new)
        self.unit = new
        for box in (self.voxel, self.half, *self.center):
            box.blockSignals(True)
            box.setValue(box.value() * k)
            box.blockSignals(False)
        self.refresh()

    def choices(self):
        return dict(
            unit=self.units.currentData(),
            voxel=self.voxel.value() if self.use_voxel.isChecked() else None,
            detail=self.preset.currentText(),
            region=self.region.currentData(),
            center=tuple(b.value() for b in self.center),
            half_size=self.half.value(),
            normals=self.normals.isChecked() and self.extension() == ".obj",
            max_bricks=self.max_bricks.value() * 1000,
            max_triangles=int(self.max_triangles.value() * 1e6),
            strict=not self.reduce.isChecked(),
        )

    def extension(self):
        return self.format.currentData()

    def mesh_settings(self):
        """MeshSettings, or raises ValueError."""
        c = self.choices()
        unit = c.pop("unit")
        return make_mesh_settings(self.result.bounds, unit, **c)

    def export_settings(self):
        c = self.choices()
        return ExportSettings(unit=c["unit"], up_axis="Y" if self.y_up.isChecked() else "Z",
                              normals=c["normals"])

    def remembered(self):
        """What to pre-fill next time."""
        c = self.choices()
        s = unit_scale(c["unit"])
        return dict(unit=c["unit"], format=self.extension(), preset=c["detail"],
                    voxel_m=self.voxel.value() * s, voxel_chosen=c["voxel"] is not None,
                    region=c["region"], center_m=tuple(x * s for x in c["center"]),
                    half_m=c["half_size"] * s, normals=self.normals.isChecked(),
                    y_up=self.y_up.isChecked(), max_bricks_k=self.max_bricks.value(),
                    max_triangles_m=self.max_triangles.value(),
                    reduce=self.reduce.isChecked())

    def refresh(self):
        self.custom.setVisible(self.region.currentData() == "custom")
        self.preset.setEnabled(self.use_preset.isChecked())
        self.voxel.setEnabled(self.use_voxel.isChecked())
        self.normals.setEnabled(self.extension() == ".obj")
        unit = self.units.currentData()
        for box in (self.voxel, self.half, *self.center):
            box.setSuffix(f" {unit}")

        warnings = []
        try:
            settings = self.mesh_settings()
        except ValueError as error:
            self.summary.setText(f"Can't export: {error}")
            self.export_button.setEnabled(False)
        else:
            self.summary.setText(describe(settings, unit).capitalize() + ".")
            self.export_button.setEnabled(True)
            if self.use_preset.isChecked():
                self.voxel.blockSignals(True)
                self.voxel.setValue(settings.voxel_size / unit_scale(unit))
                self.voxel.blockSignals(False)
        if self.result.shown == 0:
            warnings.append("The script doesn't show any solid.")
            self.export_button.setEnabled(False)
        elif self.result.unbounded:
            warnings.append("A shown solid has no known bounds; it may be infinite, like a "
                            "plane or repeat. Infinite parts are cut open at the region's "
                            "edge, and a big region may hit the brick limit.")
        self.warning.setText(" ".join(warnings))
        self.warning.setVisible(bool(warnings))


class ExportWorker(QThread):
    """Meshes and writes the file off the UI thread."""
    progress = Signal(float, str)
    succeeded = Signal(object)          # Mesh
    failed = Signal(str)                # "" when cancelled

    def __init__(self, wgsl, path, mesh_settings, export_settings, parent=None):
        super().__init__(parent)
        self.wgsl = wgsl
        self.path = path
        self.mesh_settings = mesh_settings
        self.export_settings = export_settings
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def _progress(self, fraction, message):
        self.progress.emit(fraction, message)
        return not self.cancelled

    def run(self):
        from meshing import MeshCancelled, MeshError, export_mesh
        try:
            mesh = export_mesh(self.wgsl, self.path, self.mesh_settings,
                               self.export_settings, self._progress)
        except MeshCancelled:
            self.failed.emit("")
        except (MeshError, OSError, ValueError) as error:
            self.failed.emit(str(error))
        except Exception:
            self.failed.emit("Internal error while exporting:\n\n" + traceback.format_exc())
        else:
            self.succeeded.emit(mesh)


def ask_save_path(parent, extension, start_dir=""):
    exts = list(FORMATS)
    filters = ";;".join(FORMATS[e] for e in [extension] + [e for e in exts if e != extension])
    path, chosen = QFileDialog.getSaveFileName(parent, "Export Mesh", start_dir, filters)
    if not path:
        return None
    if Path(path).suffix.lower() not in FORMATS:
        ext = next((e for e, label in FORMATS.items() if label == chosen), extension)
        path += ext
    return path


class ExportController:
    """Runs the dialog -> file chooser -> worker -> progress flow for a window."""

    def __init__(self, window):
        self.window = window
        self.previous = {}
        self.worker = None
        self.progress = None

    def start(self, result, script_path=None):
        if self.worker is not None and self.worker.isRunning():
            return
        dialog = ExportDialog(result, self.window, self.previous)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            self.previous = dialog.remembered()
            return
        self.previous = dialog.remembered()
        start_dir = str(Path(script_path).with_suffix(dialog.extension())) if script_path else ""
        path = ask_save_path(self.window, dialog.extension(), start_dir)
        if not path:
            return
        settings, export = dialog.mesh_settings(), dialog.export_settings()

        self.progress = QProgressDialog("Starting...", "Cancel", 0, 1000, self.window)
        self.progress.setWindowTitle("Exporting Mesh")
        self.progress.setWindowModality(Qt.WindowModality.WindowModal)
        self.progress.setMinimumDuration(0)
        self.progress.setAutoClose(False)
        self.progress.setAutoReset(False)

        self.worker = ExportWorker(result.wgsl, path, settings, export, self.window)
        self.worker.progress.connect(self._on_progress)
        self.worker.succeeded.connect(lambda mesh: self._on_done(path, export, mesh))
        self.worker.failed.connect(self._on_failed)
        self.progress.canceled.connect(self.worker.cancel)
        self.worker.start()

    def _on_progress(self, fraction, message):
        if self.progress is not None:
            self.progress.setValue(int(fraction * 1000))
            self.progress.setLabelText(message)

    def _close_progress(self):
        if self.progress is not None:
            self.progress.close()
            self.progress = None

    def _on_done(self, path, export, mesh):
        self._close_progress()
        info = mesh.info
        msg = (f"Exported {Path(path).name}: {len(mesh.faces):,} triangles, "
               f"voxel {info['voxel'] / unit_scale(export.unit):.4g} {export.unit}, "
               f"{info['seconds']:.1f} s")
        if info.get("limited_by"):
            msg += (f" (detail reduced by the {' and '.join(info['limited_by'])}: asked for "
                    f"{info['requested_voxel'] / unit_scale(export.unit):.4g} {export.unit})")
        self.window.statusBar().showMessage(msg)
        self.window.log(msg)
        if info.get("touches_region_boundary"):
            self.window.log("Note: the surface reaches the edge of the export region, "
                            "so the mesh is open there.")

    def _on_failed(self, message):
        self._close_progress()
        if not message:
            self.window.statusBar().showMessage("Export cancelled")
            return
        self.window.statusBar().showMessage("Export failed")
        QMessageBox.warning(self.window, "Export Failed", message)
