"""Interactive gallery: a page of thumbnails, and a zoomable full-resolution viewer.

Later steps reuse it by passing `boxes` (detections) and `captions` (scores).
Images are sent on demand, so only the current page is ever in the browser.
"""

import base64
import io
from collections.abc import Callable
from pathlib import Path

import anywidget
import polars as pl
import traitlets
from PIL import Image

HERE = Path(__file__).parent


class Gallery(anywidget.AnyWidget):
    _esm = HERE / "gallery.js"
    _css = HERE / "gallery.css"

    page = traitlets.Int(0).tag(sync=True)
    pages = traitlets.Int(1).tag(sync=True)
    total = traitlets.Int(0).tag(sync=True)
    items = traitlets.List().tag(sync=True)  # the thumbnails on this page
    selected = traitlets.Unicode("").tag(sync=True)  # id of the open image
    full = traitlets.Dict().tag(sync=True)  # the open image at full resolution

    # Only used when an `overlay` function is given:
    has_overlay = traitlets.Bool(False).tag(sync=True)
    clickable = traitlets.Bool(False).tag(sync=True)
    point = traitlets.List().tag(sync=True)  # [x, y] last clicked in the open image
    layer = traitlets.Dict().tag(sync=True)  # picture drawn over the open image

    def __init__(
        self,
        images: pl.DataFrame,
        page_size: int = 40,
        boxes: dict[str, list[list[float]]] | None = None,
        captions: dict[str, str] | None = None,
        overlay: Callable[[str, list[float] | None], Image.Image] | None = None,
        clickable: bool = False,
    ):
        """images: rows from the index, in display order.
        boxes: id -> [[x, y, w, h], ...] in full-resolution pixels.
        overlay: called with (id, clicked point or None), returns a picture to draw on top.
        clickable: whether clicking a patch redraws the overlay."""
        self._overlay = overlay
        self._rows = images.to_dicts()
        self._by_id = {r["id"]: r for r in self._rows}
        self._page_size = page_size
        self._captions = captions or {}
        self._boxes = {r["id"]: [r["box"]] for r in self._rows if r.get("box")}
        self._boxes.update(boxes or {})
        super().__init__(
            total=len(self._rows),
            pages=max(1, -(-len(self._rows) // page_size)),
            has_overlay=overlay is not None,
            clickable=clickable,
        )
        self._load_page()
        self.observe(self._load_page, "page")
        self.observe(self._load_full, "selected")
        self.observe(self._load_layer, "point")

    def _load_page(self, _=None) -> None:
        start = self.page * self._page_size
        self.items = [
            {
                "id": r["id"],
                "caption": self._captions.get(r["id"], r["name"]),
                "src": _data_uri(r["thumb"]) if Path(r["thumb"]).exists() else "",
                "width": r["width"],
                "height": r["height"],
                "boxes": self._boxes.get(r["id"], []),
            }
            for r in self._rows[start : start + self._page_size]
        ]

    def _load_full(self, _=None) -> None:
        # Look the id up rather than trusting it as a path: it comes from the browser.
        row = self._by_id.get(self.selected)
        self.full = {"id": row["id"], "src": _data_uri(row["path"])} if row else {}
        self.point = []  # a click belongs to one photo
        self._load_layer()

    def _load_layer(self, _=None) -> None:
        if not self._overlay or self.selected not in self._by_id:
            self.layer = {}
            return
        png = io.BytesIO()
        self._overlay(self.selected, self.point or None).save(png, "PNG")
        src = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
        self.layer = {"id": self.selected, "src": src}


def crop(path: str, x: int, y: int, size: int = 240) -> str:
    """A full-resolution square centred on the 16 px patch at (x, y), as a data URI.

    Embedded rather than served as a file, so quickly changing filters can't ask for a
    picture that has already been replaced."""
    left, top = x + 8 - size // 2, y + 8 - size // 2
    out = io.BytesIO()
    with Image.open(path) as im:
        im.convert("RGB").crop((left, top, left + size, top + size)).save(out, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def _data_uri(path: str) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()
