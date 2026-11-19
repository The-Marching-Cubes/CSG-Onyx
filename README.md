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

## Tests

```
.venv\Scripts\python -m unittest discover -s tests -t .
```

## Script language

Quick example:

```
> set unit length mm;
body = intersect(cube(10), sphere(13.5));
hole = cylinder(5.5, 20);
subtract(body, hole);
```

More examples are in `examples\`

The full list of shapes, booleans, transforms and math functions is at the bottom of
`scriptlang/translator_helpers.py`.

