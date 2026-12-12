"""Settings for meshing and exporting, and helpers to pick them."""

import math
from dataclasses import dataclass

from scriptlang.units import unitconversions

from .shaders import BRICK_LEVELS

MAX_DEPTH = 30                  # lattice coords must fit i32
DEFAULT_ROOT_HALF_SIZE = 500.0  # meters: a 1 km cube around the origin

LENGTH_UNITS = unitconversions["length"]

# Detail presets: voxels across the model's bounding diameter.
DETAIL_PRESETS = {
    "Draft": 64,
    "Normal": 160,
    "Fine": 320,
    "Very fine": 640,
}


@dataclass
class MeshSettings:
    """What to mesh. Everything in meters."""
    voxel_size: float                           # finest voxel edge; the limits can coarsen it
    root_center: tuple = (0.0, 0.0, 0.0)
    root_half_size: float = DEFAULT_ROOT_HALF_SIZE   # grown to a power-of-two voxel count
    margin: float = 1.1                         # widen octree culling for inexact SDFs
    # Limits. Each one coarsens the voxels (2x per level) until the mesh fits;
    # with strict=True they raise MeshError instead. mesh.info says what limited it.
    max_bricks: int = 2_000_000                 # GPU work and memory; a brick is 8^3 voxels
    max_triangles: int = 10_000_000             # CPU memory: roughly 250 bytes each while welding
    strict: bool = False
    normals: bool = True                        # smooth normals from the SDF gradient

    def depth(self) -> int:
        """Octree depth D of the voxel level."""
        if not (self.voxel_size > 0 and self.root_half_size > 0):
            raise ValueError("voxel size and region size have to be bigger than 0")
        d = math.ceil(math.log2(2 * self.root_half_size / self.voxel_size) - 1e-9)
        return max(BRICK_LEVELS, d)

    def effective_half_size(self) -> float:
        """Half size of the octree root: at least root_half_size, and exactly
        2^depth voxels across, so the voxel size is what was asked for."""
        return self.voxel_size * 2 ** (self.depth() - 1)

    def check(self):
        d = self.depth()
        if d > MAX_DEPTH:
            raise ValueError(
                f"the region is {2 ** d:,} voxels across, more than the 2^{MAX_DEPTH} "
                "the mesher supports; use a smaller region or a bigger voxel size")


@dataclass
class ExportSettings:
    """How to write the mesh."""
    unit: str = "mm"            # one OBJ/STL unit is one of these
    up_axis: str = "Z"          # "Z" keeps the model's axes, "Y" rotates Z-up to Y-up
    normals: bool = True        # write vn lines (OBJ)


def unit_scale(unit: str) -> float:
    """Meters per unit."""
    if unit not in LENGTH_UNITS:
        raise ValueError(f"unknown length unit {unit!r}, options are " + ", ".join(LENGTH_UNITS))
    return float(LENGTH_UNITS[unit])


def voxel_for_detail(bounds, preset: str) -> float | None:
    """Voxel size (m) for a preset, from the model's bounding sphere, or None."""
    if bounds is None:
        return None
    return max(2 * bounds[1] / DETAIL_PRESETS[preset], 1e-9)


def root_for_bounds(bounds, pad: float = 1.05):
    """(center, half size) of a region that just holds a bounding sphere."""
    (c, r) = bounds
    return tuple(c), max(r * pad, 1e-9)


REGIONS = ("1km", "fit", "custom")


def make_mesh_settings(bounds, unit, *, voxel=None, detail=None, region="1km",
                       center=(0.0, 0.0, 0.0), half_size=None, normals=True,
                       max_bricks=2_000_000, max_triangles=10_000_000,
                       strict=False) -> MeshSettings:
    """MeshSettings from user-facing choices. Raises ValueError with a readable message.

    bounds      the script's Result.bounds (meters) or None
    unit        length unit of voxel, center and half_size
    voxel       voxel size; or None to use the `detail` preset
    region      "1km": 1 km cube around the origin; "fit": the model's
                bounding sphere; "custom": `center` and `half_size`
    """
    scale = unit_scale(unit)
    if region == "1km":
        root_center, half = (0.0, 0.0, 0.0), DEFAULT_ROOT_HALF_SIZE
    elif region == "fit":
        if bounds is None:
            raise ValueError("the shown solids have no known bounds (a plane, repeat or "
                             "helix_infinite is shown), so the region can't be fitted")
        root_center, half = root_for_bounds(bounds)
    elif region == "custom":
        if half_size is None or half_size <= 0:
            raise ValueError("the region half size has to be bigger than 0")
        root_center, half = tuple(float(c) * scale for c in center), half_size * scale
    else:
        raise ValueError(f"region has to be one of {', '.join(REGIONS)}, got {region!r}")

    if voxel is not None:
        if voxel <= 0:
            raise ValueError("the voxel size has to be bigger than 0")
        voxel_m = voxel * scale
    else:
        voxel_m = voxel_for_detail(bounds, detail or "Normal")
        if voxel_m is None:
            raise ValueError("the shown solids have no known bounds, so a detail preset "
                             "can't pick a voxel size; give the voxel size instead")
    settings = MeshSettings(voxel_size=voxel_m, root_center=root_center, root_half_size=half,
                            normals=normals, max_bricks=int(max_bricks),
                            max_triangles=int(max_triangles), strict=bool(strict))
    settings.check()
    return settings


def describe(settings: MeshSettings, unit: str) -> str:
    """One-line summary for the UI, e.g. 'voxel 0.1 mm, octree depth 24, region ±839 m'."""
    scale = unit_scale(unit)
    half = settings.effective_half_size()
    region = f"±{half:.4g} m" if half >= 1 else f"±{half / scale:.4g} {unit}"
    return (f"voxel {settings.voxel_size / scale:.4g} {unit}, octree depth {settings.depth()}, "
            f"region {region} around ({', '.join(f'{c / scale:.4g}' for c in settings.root_center)}) {unit}")
