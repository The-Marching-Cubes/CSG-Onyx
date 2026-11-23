"""Mesh export: GPU Marching Cubes over an octree of the script's SDF.

    from scriptlang import translate
    from meshing import MeshSettings, ExportSettings, export_mesh

    result = translate(open("examples/screw.csg").read())
    mesh = export_mesh(result.wgsl, "screw.obj",
                       MeshSettings(voxel_size=0.05e-3),       # meters
                       ExportSettings(unit="mm"))

wgpu is imported only when meshing actually runs, so the options and writers
work without a GPU.
"""

from .mesh import Mesh
from .options import (DEFAULT_ROOT_HALF_SIZE, DETAIL_PRESETS, LENGTH_UNITS, REGIONS,
                      ExportSettings, MeshSettings, describe, make_mesh_settings,
                      root_for_bounds, unit_scale, voxel_for_detail)
from .writers import FORMATS, write_mesh, write_obj, write_stl

__all__ = ["Mesh", "MeshSettings", "ExportSettings", "MeshError", "MeshCancelled",
           "mesh_sdf", "export_mesh", "prepare_for_export", "write_mesh", "write_obj",
           "write_stl", "FORMATS", "DETAIL_PRESETS", "DEFAULT_ROOT_HALF_SIZE",
           "LENGTH_UNITS", "REGIONS", "unit_scale", "voxel_for_detail", "root_for_bounds",
           "make_mesh_settings", "describe"]


def __getattr__(name):
    if name in ("MeshError", "MeshCancelled", "GpuMesher"):
        from . import gpu
        return getattr(gpu, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def mesh_sdf(sdf_wgsl: str, settings: MeshSettings, progress=None) -> Mesh:
    """Mesh a WGSL `fn map(p: vec3f) -> f32` (meters). Returns a Mesh in meters.

    progress(fraction, message) is called now and then; return False to cancel.
    """
    from .gpu import GpuMesher
    return GpuMesher(sdf_wgsl).run(settings, progress)


def prepare_for_export(mesh: Mesh, export: ExportSettings) -> Mesh:
    """Units and axes for the file. The returned mesh shares faces with `mesh`."""
    out = mesh.scaled(unit_scale(export.unit))
    if export.up_axis.upper() == "Y":
        out = out.y_up()
    elif export.up_axis.upper() != "Z":
        raise ValueError(f"up axis has to be 'Y' or 'Z', got {export.up_axis!r}")
    return out


def export_mesh(sdf_wgsl: str, path, settings: MeshSettings,
                export: ExportSettings = ExportSettings(), progress=None) -> Mesh:
    """Mesh and write to path (.obj or .stl). Returns the mesh in meters."""
    mesh = mesh_sdf(sdf_wgsl, settings, progress)
    write_mesh(prepare_for_export(mesh, export), path, unit=export.unit, normals=export.normals)
    return mesh
