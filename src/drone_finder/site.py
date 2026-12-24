"""Website, part 3: put the pages together and open them locally.

Run:  uv run python -m drone_finder.site            # build, then serve on this computer
      uv run python -m drone_finder.site --build    # build only

Copies site/ to data/site/web and turns README.md into its "How it works" page. The
source code the story links to is folded into the page, so it works without a repository.
"""

import argparse
import html
import re
import shutil
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import markdown
from PIL import Image

from .config import ASSETS, PROJECT, WEB
from .show import source

CODE = re.compile(r"\[`(\w+)`\]\(src/drone_finder/(\w+)\.py#L\d+\)")


def fold_code(line: str) -> str:
    """A "*Code:* ..." line becomes one closed block per function."""
    blocks = []
    for name, module in CODE.findall(line):
        path = Path(__file__).with_name(f"{module}.py")
        text, first = source(path, name)
        blocks.append(
            f"<details><summary>See the code: {name} ({module}.py, line {first})</summary>"
            f"<pre><code>{html.escape(text)}</code></pre></details>"
        )
    return "\n".join(blocks)


def story() -> str:
    text = (PROJECT / "README.md").read_text(encoding="utf-8")
    text = text.replace("The [setup guide](docs/setup.md) has the commands for every step. The [notebook](notebooks/plane_search.py) tells this same story with live controls: you can browse all the photos, move the thresholds and type your own descriptions.",
                        "The other two pages of this site let you search the ranked lists, type your own description and browse every photo.")
    text = text.replace("](docs/images/", "](images/")
    if left := re.findall(r"\]\((?!https?:|#|images/|src/)[^)]*\)", text):
        raise SystemExit(f"README.md links to files the site doesn't have: {left}")
    parts = [fold_code(l) if l.startswith("*Code:*") else l for l in text.split("\n")]
    page = markdown.markdown("\n".join(parts), extensions=["tables", "sane_lists", "toc", "md_in_html"])
    return re.sub(r'<img (.*?)src="(images/[^"]+)"', sized, page).replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")


def sized(m: re.Match) -> str:
    """With its size known, a late picture doesn't push the text around."""
    with Image.open(PROJECT / "docs" / m[2]) as im:
        return f'<img loading="lazy" width="{im.width}" height="{im.height}" {m[1]}src="{m[2]}"'


def build() -> None:
    shutil.copytree(PROJECT / "site", WEB, dirs_exist_ok=True)
    shutil.copytree(PROJECT / "docs/images", WEB / "images", dirs_exist_ok=True)
    (WEB / "story.html").write_text(story(), encoding="utf-8")
    print(f"built {WEB}")


class Handler(SimpleHTTPRequestHandler):
    """Pages from web/, and /assets/ from the assets folder next to it."""

    def translate_path(self, path: str) -> str:
        found = super().translate_path(path)
        inside = Path(found).relative_to(self.directory)
        return str(ASSETS.joinpath(*inside.parts[1:])) if inside.parts[:1] == ("assets",) else found

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *_) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="build without serving")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    build()
    if not args.build:
        Handler.extensions_map = {**Handler.extensions_map, ".js": "text/javascript", ".webp": "image/webp"}
        print(f"open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
        ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(WEB))).serve_forever()


if __name__ == "__main__":
    main()
