"""Command line mesh export.

    python -m meshing examples/screw.csg screw.obj --unit mm --voxel 0.05
    python -m meshing part.csg part.stl --detail Fine --region fit
    python -m meshing part.csg part.obj --voxel 0.1 --region 50 --center 0 0 10

--voxel, --region and --center are in --unit units. --region is "1km"
(default: a 1 km cube around the origin), "fit" (the model's bounding
sphere), or a half size (cube around --center).
"""

import argparse
import sys

from scriptlang import ScriptError, translate

from . import DETAIL_PRESETS, LENGTH_UNITS, ExportSettings, export_mesh, unit_scale
from .options import make_mesh_settings


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m meshing", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script", help="a .csg script")
    ap.add_argument("output", help="output file, .obj or .stl")
    ap.add_argument("--unit", default=None, choices=list(LENGTH_UNITS),
                    help="units of the file, --voxel, --region and --center "
                         "(default: the script's length unit)")
    detail = ap.add_mutually_exclusive_group()
    detail.add_argument("--voxel", type=float, help="voxel size")
    detail.add_argument("--detail", choices=list(DETAIL_PRESETS),
                        help="voxel size from the model's size (needs bounded solids)")
    ap.add_argument("--region", default="1km", help='"1km", "fit" or a half size')
    ap.add_argument("--center", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                    metavar=("X", "Y", "Z"), help="region center when --region is a number")
    ap.add_argument("--y-up", action="store_true", help="rotate Z-up to Y-up")
    ap.add_argument("--no-normals", action="store_true", help="skip smooth vertex normals")
    ap.add_argument("--max-bricks", type=int, default=2_000_000,
                    help="stop if the surface needs more 8x8x8-voxel bricks than this")
    ap.add_argument("--max-triangles", type=int, default=10_000_000,
                    help="stop if the mesh would have more triangles than this")
    ap.add_argument("--strict", action="store_true",
                    help="fail when a limit is hit, instead of using bigger voxels")
    ap.add_argument("--quiet", action="store_true", help="no progress output")
    args = ap.parse_args(argv)

    from .gpu import MeshError
    try:
        with open(args.script, encoding="utf-8") as f:
            result = translate(f.read())
        unit = args.unit or result.length_unit
        if args.region in ("1km", "fit"):
            region, half = args.region, None
        else:
            region, half = "custom", float(args.region)
        settings = make_mesh_settings(
            result.bounds, unit, voxel=args.voxel, detail=args.detail, region=region,
            center=args.center, half_size=half, normals=not args.no_normals,
            max_bricks=args.max_bricks, max_triangles=args.max_triangles,
            strict=args.strict)
        export = ExportSettings(unit=unit, up_axis="Y" if args.y_up else "Z",
                                normals=not args.no_normals)

        last = [None]

        def progress(fraction, message):
            if not args.quiet and message != last[0]:
                last[0] = message
                print(f"\r{fraction * 100:5.1f}%  {message:<60}", end="", file=sys.stderr)

        mesh = export_mesh(result.wgsl, args.output, settings, export, progress)
    except (OSError, ScriptError, ValueError, MeshError) as error:
        print(f"\nerror: {error}", file=sys.stderr)
        return 1
    info = mesh.info
    print(f"\nwrote {args.output}: {len(mesh.vertices):,} vertices, {len(mesh.faces):,} "
          f"triangles, voxel {info['voxel'] / unit_scale(unit):.4g} {unit}, octree depth "
          f"{info['depth']}, {info['seconds']:.2f} s", file=sys.stderr)
    if info.get("limited_by"):
        print(f"note: detail reduced by the {' and '.join(info['limited_by'])}: voxel "
              f"{info['voxel'] / unit_scale(unit):.4g} {unit} instead of "
              f"{info['requested_voxel'] / unit_scale(unit):.4g} {unit}", file=sys.stderr)
    if info.get("touches_region_boundary"):
        print("note: the surface reaches the edge of the export region, so the mesh is "
              "open there", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
