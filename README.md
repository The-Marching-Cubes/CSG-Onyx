# CSG:Onyx

CSG:Onyx, or CSG:O is an implicit SDF-based CSG CAD tool.

## Running it

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python frontend\main.py
```

The script runs automatically as you type (turn that off in View), or hit Run / F5.
Errors show up in the bottom panel with a line number.

## Script language

Quick example:

```
> set unit length mm;
body = intersect(cube(10), sphere(13.5));
hole = cylinder(5.5, 20);
subtract(body, hole);
```

More examples are in `examples\`. The full list of shapes, booleans, transforms and math
functions is in [`docs/LANGUAGE.md`](docs/LANGUAGE.md).

## Mesh export

File > Export Mesh (Ctrl+E) writes the shown solids as **OBJ** (with optional smooth
normals) or binary **STL**.

- **Units**: one unit in the file is one mm, inch, ... Defaults to the script's length unit.
- **Detail**: a voxel size, or a preset (Draft / Normal / Fine / Very fine) that picks one from
  the model's size.
- **Region**: a 1 km cube around the origin (default), the model's bounds, or a custom cube.

Meshing runs on the GPU. A compute shader walks an octree down from the region's root cube
and drops every cell the SDF proves empty, so the huge default region only costs a few extra
levels. Marching Cubes then runs on the remaining 8x8x8-voxel bricks, and shared edge
vertices are welded on the CPU into a closed, outward-wound mesh. Unbounded solids (plane,
repeat, ...) are cut open at the region's edge.

Two limits keep an export within GPU and CPU memory: bricks (default 2 million) and
triangles (default 10 million). When either is reached, the mesher uses voxels 2, 4, 8...
times bigger until the mesh fits, and says so. Turn that off (dialog checkbox or
`--strict`) to get an error instead.

From the command line:

```
.venv\Scripts\python -m meshing examples\screw.csg screw.obj --unit mm --voxel 0.05
.venv\Scripts\python -m meshing examples\ballsocket.csg part.stl --detail Fine --region fit
```

## Tests

```
.venv\Scripts\python -m unittest discover -s tests -t .
```

GPU tests (shader compilation, meshing) are skipped when no GPU adapter is found. A software
adapter such as Mesa lavapipe is enough.

## Project layout

| Folder | What's in it |
|---|---|
| `scriptlang/` | tokenizer, parser, SSA pass and translator: script text to a WGSL `map()` function |
| `scriptlang/library/` | tables of built-in numbers, solids and transforms |
| `viewport/` | WebGPU raymarching widget and orbit camera |
| `meshing/` | GPU octree + Marching Cubes mesher, OBJ/STL writers, command line tool |
| `frontend/` | Qt editor, highlighter, main window and export dialog |
| `tests/` | unit tests |
