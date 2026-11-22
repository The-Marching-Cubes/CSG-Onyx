"""Mesh file writers: Wavefront OBJ (text) and binary STL."""

import struct
from pathlib import Path

import numpy as np

from .mesh import Mesh

FORMATS = {
    ".obj": "Wavefront OBJ (*.obj)",
    ".stl": "STL, binary (*.stl)",
}


def write_obj(mesh: Mesh, path, unit: str = "", normals: bool = True, name: str = "onyx"):
    path = Path(path)
    v = mesh.vertices
    f = mesh.faces + 1
    with_normals = normals and mesh.normals is not None
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        out.write("# Exported by CSG:Onyx\n")
        if unit:
            out.write(f"# units: {unit}\n")
        out.write(f"# {len(v)} vertices, {len(f)} triangles\n")
        out.write(f"o {name}\n")
        np.savetxt(out, v, fmt="v %.9g %.9g %.9g")
        if with_normals:
            np.savetxt(out, mesh.normals, fmt="vn %.6g %.6g %.6g")
            np.savetxt(out, np.repeat(f, 2, axis=1), fmt="f %d//%d %d//%d %d//%d")
        else:
            np.savetxt(out, f, fmt="f %d %d %d")
    return path


STL_DTYPE = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])


def write_stl(mesh: Mesh, path, unit: str = "", **_):
    path = Path(path)
    data = np.zeros(len(mesh.faces), dtype=STL_DTYPE)
    data["normal"] = mesh.face_normals()
    data["v"] = mesh.vertices[mesh.faces]
    header = f"CSG:Onyx binary STL, units: {unit or 'unspecified'}".encode("ascii")[:80]
    with open(path, "wb") as out:
        out.write(header.ljust(80, b" "))
        out.write(struct.pack("<I", len(data)))
        data.tofile(out)
    return path


WRITERS = {".obj": write_obj, ".stl": write_stl}


def write_mesh(mesh: Mesh, path, unit: str = "", normals: bool = True):
    """Write by file extension (.obj or .stl)."""
    ext = Path(path).suffix.lower()
    if ext not in WRITERS:
        raise ValueError(f"can't write {ext or 'files without an extension'}, use "
                         + " or ".join(WRITERS))
    return WRITERS[ext](mesh, path, unit=unit, normals=normals)
