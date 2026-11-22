"""Qt frontend smoke tests, run offscreen. Skipped without PySide6."""
import os
import unittest

from scriptlang import translate

from . import gpu

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@gpu.needs_qt
class HighlighterTests(unittest.TestCase):
    def test_formats(self):
        app()
        from PySide6.QtGui import QTextDocument
        from frontend.highlighter import ScriptHighlighter
        doc = QTextDocument()
        h = ScriptHighlighter(doc)
        self.assertIs(h.format_for("id", "smooth_union"), h.command_format)
        self.assertIs(h.format_for("id", "show"), h.command_format)
        self.assertIsNot(h.format_for("id", "my_part"), h.command_format)
        self.assertIsNotNone(h.format_for(">", ">"))
        doc.setPlainText("a = 1; #> open\nstill comment\n<# b = @;")
        h.rehighlight()                         # no view attached, so run it by hand
        self.assertEqual(doc.findBlockByNumber(1).userState(), h.IN_BLOCK_COMMENT)
        self.assertEqual(doc.findBlockByNumber(2).userState(), 0)


@gpu.needs_qt
class ExportDialogTests(unittest.TestCase):
    def setUp(self):
        app()
        from frontend.export_dialog import ExportDialog
        self.Dialog = ExportDialog

    def test_bounded_defaults_to_preset(self):
        d = self.Dialog(translate("> set unit length mm; sphere(10);"))
        self.assertTrue(d.use_preset.isChecked())
        self.assertEqual(d.units.currentData(), "mm")
        self.assertTrue(d.export_button.isEnabled())
        self.assertAlmostEqual(d.mesh_settings().voxel_size, 0.02 / 160)

    def test_unbounded_needs_voxel_size(self):
        d = self.Dialog(translate("> set unit length mm; plane({0,0,1}, 0);"))
        self.assertTrue(d.use_voxel.isChecked())
        self.assertFalse(d.use_preset.isEnabled())
        self.assertTrue(d.warning.isVisibleTo(d))
        self.assertTrue(d.export_button.isEnabled())

    def test_nothing_shown_disables_export(self):
        d = self.Dialog(translate("x = 1;"))
        self.assertFalse(d.export_button.isEnabled())

    def test_unit_change_keeps_sizes(self):
        d = self.Dialog(translate("> set unit length mm; sphere(10);"))
        d.use_voxel.setChecked(True)
        d.voxel.setValue(0.254)
        d.units.setCurrentIndex(d.units.findData("in"))
        self.assertAlmostEqual(d.voxel.value(), 0.01)
        self.assertAlmostEqual(d.mesh_settings().voxel_size, 0.000254)
        self.assertEqual(d.export_settings().unit, "in")

    def test_custom_region_and_remembered(self):
        d = self.Dialog(translate("> set unit length mm; sphere(10);"))
        d.region.setCurrentIndex(d.region.findData("custom"))
        d.half.setValue(25)
        d.center[2].setValue(5)
        s = d.mesh_settings()
        self.assertEqual(s.root_center, (0.0, 0.0, 0.005))
        self.assertAlmostEqual(s.root_half_size, 0.025)
        again = self.Dialog(translate("> set unit length mm; sphere(10);"), None, d.remembered())
        self.assertEqual(again.region.currentData(), "custom")
        self.assertAlmostEqual(again.half.value(), 25)

    def test_stl_has_no_normals(self):
        d = self.Dialog(translate("sphere(1);"))
        d.format.setCurrentIndex(d.format.findData(".stl"))
        self.assertFalse(d.normals.isEnabled())
        self.assertFalse(d.export_settings().normals)


@gpu.needs_qt
@gpu.needs_gpu
class WorkerTests(unittest.TestCase):
    def test_worker_writes_file(self):
        import tempfile
        import time
        from pathlib import Path
        from frontend.export_dialog import ExportWorker
        from meshing import ExportSettings, MeshSettings
        a = app()
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "w.obj")
            worker = ExportWorker(translate("sphere(1);").wgsl, path,
                                  MeshSettings(voxel_size=0.05), ExportSettings(unit="m"))
            done = []
            worker.succeeded.connect(lambda m: done.append(len(m.faces)))
            worker.failed.connect(lambda e: done.append(e))
            worker.start()
            t = time.time()
            while not done and time.time() - t < 60:
                a.processEvents()
                time.sleep(0.01)
            worker.wait()
            self.assertTrue(done and isinstance(done[0], int), done)
            self.assertTrue(Path(path).read_text().startswith("# Exported by CSG:Onyx"))


if __name__ == "__main__":
    unittest.main()
