"""Show the project's own source code in the notebook, straight from the file."""

import ast
import base64
import io
from pathlib import Path
from types import ModuleType

import marimo as mo
import numpy as np
from PIL import Image, ImageDraw

from .config import PROJECT


def show(module: ModuleType, *names: str) -> mo.Html:
    """The source of the named functions, classes and constants, in the order given.
    Read from the file each time, so it can't differ from the code in src/."""
    path = Path(module.__file__)
    text = path.read_text(encoding="utf-8")
    lines, found = text.splitlines(), {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            found[node.name] = (first, node.end_lineno, True)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            found[node.targets[0].id] = (node.lineno, node.end_lineno, False)
    if missing := [n for n in names if n not in found]:
        raise ValueError(f"{path.name} has no top-level {', '.join(missing)}")

    code, previous = "", None
    for name in names:
        first, last, is_block = found[name]
        if previous is not None:
            code += "\n\n\n" if is_block or previous else "\n"
        code += "\n".join(lines[first - 1 : last])
        previous = is_block
    where = path.relative_to(PROJECT).as_posix()
    return mo.md(f"`{where}`, line {found[names[0]][0]}\n\n````python\n{code}\n````")


def outline_patches(tile: np.ndarray, on: np.ndarray, size: int = 240) -> str:
    """A close-up of the marked patches, each outlined, as a data URI."""
    zoom = 2
    rows, cols = np.nonzero(on)
    centre = [int(v.mean() * 16 + 8) for v in (cols, rows)]
    left, top = (min(max(c - size // 2, 0), len(tile) - size) for c in centre)
    im = Image.fromarray(tile).crop((left, top, left + size, top + size)).resize((size * zoom,) * 2)
    draw = ImageDraw.Draw(im)
    for r, c in zip(rows, cols):
        x, y = (c * 16 - left) * zoom, (r * 16 - top) * zoom
        draw.rectangle((x, y, x + 16 * zoom - 1, y + 16 * zoom - 1), outline="#ffdd00")
    out = io.BytesIO()
    im.save(out, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def source(path: Path, name: str) -> tuple[str, int]:
    """One function or class as text, and the line it starts on."""
    text = path.read_text(encoding="utf-8")
    node = next(n for n in ast.parse(text).body if getattr(n, "name", None) == name)
    first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    return "\n".join(text.splitlines()[first - 1 : node.end_lineno]), first


def code_link(module: ModuleType, *names: str) -> mo.Html:
    """A small closed link that expands to the real source of the named code."""
    path = Path(module.__file__).relative_to(PROJECT).as_posix()
    return mo.Html(
        '<details style="margin:0.25rem 0"><summary style="cursor:pointer;color:#257de0;font-size:0.85rem">'
        f"See the code: {', '.join(names)} <span style='opacity:0.65'>({path})</span></summary>"
        f"{show(module, *names).text}</details>"
    )
