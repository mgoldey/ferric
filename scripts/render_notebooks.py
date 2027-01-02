#!/usr/bin/env python3
"""Write one HTML page per notebook for the documentation site.

    render_notebooks.py --out site/book/notebooks [--executed DIR]
                        [--commit SHA] [--date YYYY-MM-DD]

Every notebook in examples/notebooks/ gets <out>/<stem>.html, so a link to it
never 404s. When DIR holds an executed copy of that name (written by
test_notebooks.py in the nightly CI run), the page is that copy, converted with
nbconvert, under a header that says which commit it ran at. Otherwise, or when
the conversion fails, the page links to Colab and to the source. Only names
that exist in examples/notebooks/ are read from DIR.

The placeholder pages need only the standard library.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "mgoldey/ferric"
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/main/"
SOURCE = f"https://github.com/{REPO}/blob/main/"


def _cell_sources(path: Path) -> list[str]:
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]).rstrip() for c in cells]


def title_of(path: Path) -> str:
    for source in _cell_sources(path):
        for line in source.splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return path.stem


def header_bar(path: Path, note: str) -> str:
    rel = f"examples/notebooks/{path.name}"
    return (
        '<div style="font-family:sans-serif;font-size:14px;line-height:1.5;'
        'padding:8px 16px;border-bottom:1px solid #ccc;background:#f6f6f6;color:#222">'
        '<a href="../learn.html">All notebooks</a> · '
        f'<a href="{COLAB}{rel}">Run in Colab</a> · '
        f'<a href="{SOURCE}{rel}">Source</a>'
        f"<br>{note}</div>"
    )


def placeholder(path: Path) -> str:
    title = html.escape(title_of(path))
    note = (
        "No executed copy of this notebook has been published yet. The nightly "
        "test run produces one. Until then, run it in Colab to see its numbers "
        "and plots; the source on GitHub is stored without them."
    )
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title></head><body>{header_bar(path, note)}"
        f'<h1 style="font-family:sans-serif;padding:0 16px">{title}</h1>'
        "</body></html>\n"
    )


def executed_page(path: Path, executed: Path, commit: str, date: str) -> str:
    import nbformat
    from nbconvert import HTMLExporter

    body, _ = HTMLExporter().from_notebook_node(
        nbformat.read(executed, as_version=4),
        resources={"metadata": {"name": title_of(path)}},
    )
    note = "Outputs from the nightly test run"
    if date:
        note += f" of {html.escape(date)}"
    if commit:
        note += f", commit <code>{html.escape(commit[:9])}</code>"
    note += "."
    if _cell_sources(executed) != _cell_sources(path):
        note += " The notebook on the main branch has changed since that run."
    start = body.index("<body")
    end = body.index(">", start) + 1
    return body[:end] + header_bar(path, note) + body[end:]


def render(
    notebooks: Path, out: Path, executed: Path | None, commit: str, date: str
) -> dict[str, bool]:
    """Write the pages; returns {stem: whether the page shows outputs}."""
    out.mkdir(parents=True, exist_ok=True)
    shown = {}
    for path in sorted(notebooks.glob("*.ipynb")):
        page = None
        copy = executed / path.name if executed else None
        if copy and copy.is_file():
            # A page that cannot be converted must not stop the site deploying.
            try:
                page = executed_page(path, copy, commit, date)
            except Exception as error:  # noqa: BLE001
                print(f"::warning::{path.name}: not converted: {error!r}")
        shown[path.stem] = page is not None
        (out / f"{path.stem}.html").write_text(
            page or placeholder(path), encoding="utf-8"
        )
    return shown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--notebooks", type=Path, default=ROOT / "examples" / "notebooks")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--executed", type=Path)
    ap.add_argument("--commit", default="")
    ap.add_argument("--date", default="")
    args = ap.parse_args(argv)
    shown = render(args.notebooks, args.out, args.executed, args.commit, args.date)
    for stem, executed in shown.items():
        print(f"{stem}: {'executed' if executed else 'placeholder'}")
    if not all(shown.values()):
        print(
            f"::warning::{sum(not v for v in shown.values())} of {len(shown)} "
            "notebook pages have no outputs"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
