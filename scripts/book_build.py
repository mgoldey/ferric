#!/usr/bin/env python3
"""Preprocessor and checker for the ferric book (book/BUILD.md sections 3-5).

Standard library only, so it runs without building any Rust.

    book_build.py --check [--release] [--ceiling-base REF]
    book_build.py --write-summary
    book_build.py --write-appendices # regenerate appendices A, B and C (committed)
    book_build.py --write-plan       # sync book/PLAN.md section statuses and counts
    book_build.py --write-theory-index  # regenerate crates/*/theory.md (committed)
    book_build.py --build            # check, preprocess to book/out/src, mdbook build
    book_build.py --concat FILE.md   # one Markdown file for pandoc (PDF)

Chapters are discovered by glob (book/src/NN-slug/MM-section.md); nothing is
listed here.

Numbering. No number is written in the source; the preprocessor derives every
one from position. A heading carries a label, ``## Title {#name}``, and is
numbered by its place (chapter = position among the chapter directories, then
section, then subsection); an unlabelled heading is not numbered. An equation
carries ``\label{eq:name}`` inside ``$$...$$``, and a box that states its own
equation puts ``{#eq:name}`` in its title; both share one series per chapter in
page order. ``@sec:name`` and ``@eq:name`` (or ``{@eq:name}`` before a letter)
are references: the build writes the bare number as a link, ``--concat`` as plain
text. Equations become ``\tag{N.M}`` with an HTML anchor in front.

Checks:

  * labels are unique, references are defined and of the right kind, no source
    writes ``\tag{``, a numbered heading, a ``section:`` header field, or a
    hard-coded section/chapter/equation number (a clause naming its source, such
    as the dissertation or a paper, is exempt; book/number-allowlist.txt lists
    the rest);

  * every ``verified`` box names an existing script, a claim the script defines,
    a runner that names the script, and code references that resolve;
  * ``unverified`` boxes are counted against book/unverified-ceiling.txt (an error
    under --release, and against --ceiling-base REF the ceiling may only go down);
  * ``file.rs::item`` code references resolve to a declaration under crates/;
  * a page header lists registry ids that exist; a ``ready`` section may not
    cover a registry gap (under --release every registry id must be covered);
  * ``<!-- include: file.md#"Heading" -->`` resolves by heading text, never by
    number; a header may not carry a ``theory:`` field;
  * each ``crates/<crate>/theory.md`` is the generated index of the book pages
    that cite the crate's code, and must equal what ``--write-theory-index``
    writes;
  * ``<!-- excerpt: file.rs::item -->`` (or ``script.py::function``) fenced blocks
    occur in the item: comments are ignored on both sides, so an excerpt may
    carry its own explanatory comments, and a ``// ...`` (``# ...``) line is a
    gap; the pieces between gaps must occur in order;
  * no ``file.rs:123`` line-number pin into the repository (they rot; cite
    ``file.rs::item``);
  * a ``chapter @sec:x`` reference points at a chapter, not at a section;
  * backticked repository paths exist; no link points at the local-only
    dissertation or wiki; SUMMARY.md matches the chapter glob;
  * appendices A (verified equations), B (functions cited) and C (validation grades)
    are generated, committed, and must equal what ``--write-appendices`` writes;
  * the status of each page in book/PLAN.md section 3 (rows keyed by label)
    equals its header's status,
    and the counts in section 4 are the recount (``--write-plan`` rewrites both).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

STATUSES = {"ready", "edit", "gap", "verify"}
ROOTS = ("crates/", "scripts/", "site/", "testdata/", "examples/", "book/", ".github/")
LOCAL_ONLY = re.compile(r"(wiki/|papers/|dissertation)", re.I)
BOX_RE = re.compile(r"<!--\s*(verified|unverified):(.*?)-->", re.S)
HEADER_RE = re.compile(
    r"\A\s*(?:#[^\n]*\n\s*)?<!--\s*((?:section|status):.*?)-->", re.S
)
INCLUDE_RE = re.compile(r"<!--\s*include:\s*(.*?)\s*-->")
EXCERPT_RE = re.compile(
    r"<!--\s*excerpt:\s*([^\n]+?)\s*-->[ \t]*\n[ \t]*```[^\n]*\n(.*?)\n[ \t]*```", re.S
)
EXCERPT_MARK_RE = re.compile(r"<!--\s*excerpt:")


def code_ref_re(ext: str) -> re.Pattern:
    """``path.<ext>::item`` or ``path.<ext>::{a, b}``."""
    return re.compile(rf"([\w\-./]+\.{ext})::(\{{[^}}]*\}}|\w+(?:::\w+)*)")


CODE_REF_RE = code_ref_re("rs")
# Excerpts may also quote a proof script.
EXCERPT_REF_RE = code_ref_re("(?:rs|py)")
# A repository file cited by line ("rimp2.rs:1017", "input.md:166-170"). Local
# documents outside the repository (the dissertation text, the derivation notes)
# do not change and are cited by line on purpose; their extensions are not listed.
LINE_PIN_RE = re.compile(
    r"(?<![\w./-])((?:[\w\-]+/)*[\w\-]+\.(?:rs|py|pyi|cc|h|md|toml|json)):\d+(?:-\d+)?\b"
)
FENCE_RE = re.compile(r"^(```|~~~)")


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.notes: list[str] = []

    def err(self, where: str, msg: str) -> None:
        self.errors.append(f"{where}: {msg}")

    def warn(self, where: str, msg: str) -> None:
        self.warnings.append(f"{where}: {msg}")


# ----------------------------------------------------------------- discovery
def book_src(root: Path) -> Path:
    return root / "book" / "src"


def section_files(root: Path) -> list[Path]:
    """book/src/NN-slug/MM-name.md, in chapter then section order."""
    return sorted(book_src(root).glob("[0-9][0-9]-*/[0-9][0-9]-*.md"))


def appendix_files(root: Path) -> list[Path]:
    """book/src/appendix-X-name.md, in letter order. A, B and C are generated."""
    return sorted(book_src(root).glob("appendix-[a-z]-*.md"))


GENERATED = {
    "A": "appendix-a-equations.md",
    "B": "appendix-b-functions.md",
    "C": "appendix-c-grades.md",
}


def all_pages(root: Path) -> list[Path]:
    src = book_src(root)
    return sorted(p for p in src.rglob("*.md") if p.name != "SUMMARY.md")


def rel(root: Path, p: Path) -> str:
    return p.relative_to(root).as_posix()


# ------------------------------------------------------------------ markdown
def strip_fences(text: str) -> str:
    """Blank out fenced code blocks (keeps line numbers)."""
    out, fenced = [], False
    for line in text.split("\n"):
        if FENCE_RE.match(line.lstrip()):
            fenced = not fenced
            out.append("")
        else:
            out.append("" if fenced else line)
    return "\n".join(out)


def headings(text: str) -> list[tuple[int, str]]:
    res = []
    for line in strip_fences(text).split("\n"):
        m = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if m:
            res.append((len(m.group(1)), m.group(2).strip()))
    return res


def slug(h: str) -> str:
    s = re.sub(r"[^\w\s-]", "", h.lower())
    return re.sub(r"\s", "-", s.strip())


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def find_heading(text: str, want: str) -> bool:
    return any(norm(h) == norm(want) or slug(h) == want for _, h in headings(text))


def section_body(text: str, want: str) -> str | None:
    """Lines under heading ``want`` up to the next heading of the same or higher level."""
    lines = text.split("\n")
    fenced, start, level = False, None, 0
    for i, line in enumerate(lines):
        if FENCE_RE.match(line.lstrip()):
            fenced = not fenced
            continue
        if fenced:
            continue
        m = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if not m:
            continue
        if start is None:
            if norm(m.group(2)) == norm(want) or slug(m.group(2)) == want:
                start, level = i + 1, len(m.group(1))
        elif len(m.group(1)) <= level:
            return "\n".join(lines[start:i]).strip("\n")
    return "\n".join(lines[start:]).strip("\n") if start is not None else None


def parse_fields(body: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in body.split(";"):
        part = part.strip()
        if not part:
            continue
        for sep in ("=", ":"):
            if sep in part:
                k, v = part.split(sep, 1)
                if re.fullmatch(r"[\w-]+", k.strip()):
                    out[k.strip()] = v.strip()
                    break
    return out


# ----------------------------------------------------------------- numbering
# Numbers are never written in the source. A heading carries a label,
# `## The energy {#mp2-energy-split}`; an equation carries `\label{eq:name}` inside
# its display math, and a numbered item without display math (a verified box that
# states its own equation) carries `{#eq:name}` where its number goes. The build
# numbers them from position and resolves `@sec:name` and `@eq:name` (or the
# braced `{@eq:name}` when a letter follows) to the bare number, linked.
LABEL = r"[a-z0-9]+(?:-[a-z0-9]+)*"
HEAD_ATTR_RE = re.compile(rf"\s*\{{#({LABEL})\}}\s*$")
EQ_LABEL_RE = re.compile(rf"\\label\{{eq:({LABEL})\}}")
EQ_ITEM_RE = re.compile(rf"\{{#eq:({LABEL})\}}")
REF_RE = re.compile(rf"\{{@(eq|sec):({LABEL})\}}|(?<![\w@{{])@(eq|sec):({LABEL})")
# "chapter @sec:x": the noun must match the target, or "chapter 10.1" is printed.
CHAPTER_REF_RE = re.compile(rf"\b[Cc]hapters?[ \t]*\n?[ \t>]*@sec:({LABEL})")
DISPLAY_RE = re.compile(r"\$\$(?:(?!\n[ \t>]*\n).)+?\$\$", re.S)
# A heading that writes its own number: "## 10.1.2 Title", "# 10. Title", "## D.3 Title".
NUMBERED_HEADING_RE = re.compile(
    r"^#{1,6}[ \t]+(?:\d+(?:\.\d+)*\.?|[A-Z]\.\d+(?:\.\d+)*)[ \t]"
)
# A reference written as a number. A literature reference (the dissertation, a
# paper, a table or figure of either) is exempt when its clause,
# or its table cell and that column's header, names the source;
# book/number-allowlist.txt lists the remaining genuine non-references.
# A book equation number has two parts; a paper's "Eq. 14" has one and is not matched.
HARD_REF_RE = re.compile(
    r"(?:\b(?:[Ss]ections?|[Cc]hapters?)|§)[ \t]*\n?[ \t>]*\(?\d+(?:\.\d+)*"
    r"|\b(?:[Ee]quations?|[Ee]qs?\.|[Bb]ox(?:es)?)[ \t]*\n?[ \t>]*\(?\d+\.\d+"
    r"|\((?!0\.)\d+\.\d+(?:\.\d+)*[a-z]?\)"  # "(0.3)" is a value
    r"|\[\d+\.\d+(?:\.\d+)*[ \t][^\]\n]*\]\("
)
LITERATURE_CUE = re.compile(
    r"dissertation|thesis|et al\.|\bpapers?\b|\bpaper's\b|WSHG|Goldey|Wiley"
    r"|\b(?:Figure|Fig\.|Tables?)[ \t]+\d",
    re.I,
)
CLAUSE_END = re.compile(
    r"(?<!\bEq)(?<!\bEqs)(?<!\bFig)(?<!\bal)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)\.(?=\s)"
    r"|;|\n[ \t>]*\n"
)


def literature_context(text: str, start: int, end: int) -> str:
    """The text that decides whether text[start:end] cites the literature: its
    table cell and that column's header, or else its clause."""
    ls = text.rfind("\n", 0, start) + 1
    le = text.find("\n", end)
    le = len(text) if le < 0 else le
    line = text[ls:le]
    if re.match(r"^[ \t]*(?:>[ \t]*)*\|", line):
        seps = [m.start() for m in re.finditer(r"(?<!\\)\|", line)]
        col = sum(1 for s in seps if s < start - ls)
        bounds = seps + [len(line)]
        cell = (
            line[bounds[col - 1] + 1 : bounds[col]] if 0 < col < len(bounds) else line
        )
        # The header is the first row of this table.
        lines = text[:ls].split("\n")[:-1]
        head = line
        for prev in reversed(lines):
            if not re.match(r"^[ \t]*(?:>[ \t]*)*\|", prev):
                break
            head = prev
        hcells = re.split(r"(?<!\\)\|", head)
        return cell + " | " + (hcells[col] if col < len(hcells) else "")
    a = start
    window = text[max(0, start - 600) : start]
    ends = list(CLAUSE_END.finditer(window))
    a = max(0, start - 600) + ends[-1].end() if ends else max(0, start - 600)
    m = CLAUSE_END.search(text, end, min(len(text), end + 600))
    b = m.start() if m else min(len(text), end + 600)
    return text[a:b]


def blank_spans(text: str, comments: bool = True) -> str:
    """``text`` with fenced blocks, code spans and (optionally) HTML comments
    replaced by spaces; newlines and offsets are kept."""

    def blank(m: re.Match) -> str:
        return re.sub(r"[^\n]", " ", m.group())

    out, fenced = [], False
    for line in text.split("\n"):
        if FENCE_RE.match(line.lstrip()):
            fenced = not fenced
            out.append(" " * len(line))
        else:
            out.append(" " * len(line) if fenced else line)
    text = "\n".join(out)
    if comments:
        text = re.sub(r"<!--.*?-->", blank, text, flags=re.S)
    return re.sub(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)", blank, text)


class Target:
    """A numbered (or titled) thing a reference can point at."""

    def __init__(self, kind, label, number, page, title="", shown=True):
        self.kind, self.label, self.number = kind, label, number
        self.page, self.title, self.shown = page, title, shown

    @property
    def anchor(self) -> str:
        return f"eq:{self.label}" if self.kind == "eq" else self.label

    @property
    def text(self) -> str:
        return self.number if self.number is not None else self.title


def fmt_number(number: str, title: str) -> str:
    """'10. MP2' for a one-part number, '10.1.2 Title' otherwise."""
    return f"{number}{'' if '.' in number else '.'} {title}"


class Numbering:
    def __init__(self) -> None:
        self.targets: dict[tuple[str, str], Target] = {}
        self.page_key: dict[Path, str] = {}  # page -> its H1 label
        self.page_number: dict[Path, str | None] = {}
        self.page_shown: dict[Path, bool] = {}
        self.errors: list[tuple[Path, str]] = []

    def add(self, t: Target, where: Path) -> None:
        key = (t.kind, t.label)
        if key in self.targets:
            first = self.targets[key].page
            self.errors.append(
                (where, f"duplicate label {t.kind}:{t.label} (first in {first})")
            )
            return
        self.targets[key] = t


def book_pages(root: Path) -> list[tuple[Path, str, str | None, int | None]]:
    """(page, kind, page number, chapter index) in book order. Kinds: front,
    chapter, section, notation, root (other unnumbered top-level pages),
    appendix. Chapter and section numbers come from position."""
    src = book_src(root)
    out = []
    numbered = 0
    for chapter in chapter_dirs(root):
        if chapter.name.startswith("00-"):
            for k, s in enumerate(chapter_sections(chapter), 1):
                out.append((s, "front", f"0.{k}", 0))
            continue
        numbered += 1
        intro = chapter_intro(chapter)
        if intro is not None:
            out.append((intro, "chapter", str(numbered), numbered))
        for k, s in enumerate(chapter_sections(chapter), 1):
            out.append((s, "section", f"{numbered}.{k}", numbered))
    for p in sorted(src.glob("*.md")):
        if p.name == "00-notation.md":
            # "Chapter 0": its sections are numbered 1, 2, ... without the prefix.
            out.append((p, "notation", "0", None))
        elif p.name != "SUMMARY.md" and not p.name.startswith("appendix-"):
            out.append((p, "root", None, None))
    for p in appendix_files(root):
        out.append(
            (
                p,
                "appendix",
                re.match(r"appendix-([a-z])-", p.name).group(1).upper(),
                None,
            )
        )
    return out


def label_headings(text: str) -> list[tuple[int, int, str, str | None]]:
    """(line index, level, title, label) for each heading outside code."""
    res = []
    fenced = False
    for i, line in enumerate(text.split("\n")):
        if FENCE_RE.match(line.lstrip()):
            fenced = not fenced
            continue
        if fenced:
            continue
        m = re.match(r"^(#{1,6})\s+(.*?)\s*$", line)
        if not m:
            continue
        title, label = m.group(2), None
        a = HEAD_ATTR_RE.search(title)
        if a:
            title, label = title[: a.start()].rstrip(), a.group(1)
        res.append((i, len(m.group(1)), title, label))
    return res


def eq_defs(text: str) -> list[tuple[int, str]]:
    """(offset, label) of each equation label and numbered item, in order."""
    scrub = blank_spans(text)
    out = [(m.start(), m.group(1)) for m in EQ_LABEL_RE.finditer(scrub)]
    out += [(m.start(), m.group(1)) for m in EQ_ITEM_RE.finditer(scrub)]
    return sorted(out)


def compute_numbering(root: Path) -> Numbering:
    nb = Numbering()
    src = book_src(root)
    eq_count: dict[int, int] = {}
    for p, kind, pnum, ci in book_pages(root):
        page = p.relative_to(src)
        text = p.read_text(encoding="utf-8")
        nb.page_number[page] = pnum
        nb.page_shown[page] = kind in ("chapter", "section")
        counters = [0] * 7
        numbered = [False] * 7
        numbered[1] = True
        for _, lvl, title, label in label_headings(text):
            if lvl == 1:
                if label:
                    nb.page_key.setdefault(page, label)
                    nb.add(
                        Target("sec", label, pnum, page, title, nb.page_shown[page]),
                        page,
                    )
                continue
            for d in range(lvl + 1, 7):
                counters[d], numbered[d] = 0, False
            if label is None:
                numbered[lvl] = False
                continue
            if not all(numbered[1:lvl]):
                nb.errors.append(
                    (page, f"numbered heading {{#{label}}} under an unnumbered one")
                )
                continue
            counters[lvl] += 1
            numbered[lvl] = True
            base = [pnum] if pnum and kind != "notation" else []
            parts = base + [str(c) for c in counters[2 : lvl + 1]]
            nb.add(Target("sec", label, ".".join(parts), page, title), page)
        scrub = blank_spans(text)
        displays = [m.span() for m in DISPLAY_RE.finditer(scrub)]
        for off, label in eq_defs(text):
            if scrub.startswith("\\label", off) and not any(
                a < off < b for a, b in displays
            ):
                nb.errors.append((page, f"\\label{{eq:{label}}} outside display math"))
            if ci is None:
                nb.errors.append((page, f"equation eq:{label} outside a chapter"))
                continue
            eq_count[ci] = eq_count.get(ci, 0) + 1
            nb.add(Target("eq", label, f"{ci}.{eq_count[ci]}", page), page)
    return nb


def numbering(root: Path) -> Numbering:
    return compute_numbering(root)


def link_text_spans(text: str) -> list[tuple[int, int]]:
    return [m.span(1) for m in re.finditer(r"\[((?:[^\[\]\n]|\n(?!\s*\n))*)\]\(", text)]


def number_page(text: str, page: Path, nb: Numbering, link: bool = True) -> str:
    """Write the numbers into one page: headings, equation tags and references.
    ``page`` is relative to book/src. With ``link`` (the HTML build) each number
    gets an anchor and each reference a link; without (pandoc) plain numbers."""
    lines = text.split("\n")
    for i, lvl, title, label in label_headings(text):
        if label is None:
            continue
        t = nb.targets.get(("sec", label))
        shown = t is not None and t.number and (lvl > 1 or nb.page_shown.get(page))
        head = fmt_number(t.number, title) if shown else title
        lines[i] = f"{'#' * lvl} {head} {{#{label}}}"
    text = "\n".join(lines)

    def eqnum(label: str) -> str:
        t = nb.targets.get(("eq", label))
        return t.number if t else "??"

    def anchor(label: str) -> str:
        return f'<span id="eq:{label}"></span>' if link else ""

    # Display math: \label -> \tag, and the anchor goes in front of the $$.
    scrub = blank_spans(text)
    out, last = [], 0
    for m in DISPLAY_RE.finditer(scrub):
        body = text[m.start() : m.end()]
        labels = EQ_LABEL_RE.findall(body)
        if not labels:
            continue
        out.append(text[last : m.start()])
        out.append("".join(anchor(lb) for lb in labels))
        out.append(EQ_LABEL_RE.sub(lambda e: f"\\tag{{{eqnum(e.group(1))}}}", body))
        last = m.end()
    text = "".join(out) + text[last:]

    scrub = blank_spans(text)
    links = link_text_spans(scrub)
    edits = []
    for m in EQ_ITEM_RE.finditer(scrub):
        edits.append((m.start(), m.end(), anchor(m.group(1)) + eqnum(m.group(1))))
    for m in REF_RE.finditer(scrub):
        kind, label = (
            (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        )
        t = nb.targets.get((kind, label))
        if t is None:
            edits.append((m.start(), m.end(), f"??{kind}:{label}??"))
            continue
        inside = any(a <= m.start() < b for a, b in links)
        if not link or inside:
            edits.append((m.start(), m.end(), t.text))
            continue
        target = (
            ""
            if t.page == page
            else os.path.relpath(t.page, page.parent).replace(os.sep, "/")
        )
        edits.append((m.start(), m.end(), f"[{t.text}]({target}#{t.anchor})"))
    for a, b, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[b:]
    return text


def check_numbering(root: Path, rep: Report) -> None:
    """Labels unique, references defined, and no number written by hand."""
    nb = numbering(root)
    src = book_src(root)
    for page, msg in nb.errors:
        rep.err(rel(root, src / page), msg)
    allow = allowlist(root)
    gen = set(GENERATED.values())
    for p, kind, _, _ in book_pages(root):
        where = rel(root, p)
        text = p.read_text(encoding="utf-8")
        scrub = blank_spans(text)
        for m in REF_RE.finditer(scrub):
            k, label = (
                (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            )
            if (k, label) not in nb.targets:
                rep.err(where, f"undefined reference @{k}:{label}")
        for m in CHAPTER_REF_RE.finditer(scrub):
            t = nb.targets.get(("sec", m.group(1)))
            if t is not None and t.number and "." in t.number:
                line = scrub.count("\n", 0, m.start()) + 1
                rep.err(
                    where,
                    f"line {line}: 'chapter @sec:{m.group(1)}' points at section "
                    f"{t.number}; write 'section'",
                )
        if p.name in gen:
            continue
        for i, line in enumerate(scrub.split("\n")):
            if NUMBERED_HEADING_RE.match(line):
                rep.err(
                    where,
                    f"line {i + 1}: heading writes its own number; label it {{#name}}",
                )
        for m in re.finditer(r"\\tag\{", scrub):
            line = scrub.count("\n", 0, m.start()) + 1
            rep.err(where, f"line {line}: hard-coded \\tag; write \\label{{eq:name}}")
        if (
            kind in ("chapter", "section", "front", "notation", "appendix")
            and p.relative_to(src) not in nb.page_key
        ):
            rep.err(
                where,
                "the title has no label ({#name}); PLAN.md and the appendices key on it",
            )
        # Math is blanked too: a number inside a formula is not a reference.
        prose = DISPLAY_RE.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), scrub)
        prose = re.sub(
            r"(?<![\\$])\$(?=\S)[^\n$]+?(?<=\S)\$(?![\d$])",
            lambda m: " " * len(m.group()),
            prose,
        )
        nocomment = re.sub(
            r"<!--.*?-->", lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S
        )
        for m in HARD_REF_RE.finditer(prose):
            ln = prose.count("\n", 0, m.start())
            context = literature_context(nocomment, m.start(), m.end())
            snippet = " ".join(m.group().split())
            if LITERATURE_CUE.search(context) or (where, snippet) in allow:
                continue
            rep.err(
                where,
                f"line {ln + 1}: hard-coded reference {snippet!r}; use @sec:name or @eq:name",
            )


def allowlist(root: Path) -> set[tuple[str, str]]:
    """book/number-allowlist.txt: 'path<TAB>matched text' per line, # comments."""
    f = root / "book" / "number-allowlist.txt"
    out = set()
    if f.is_file():
        for line in f.read_text(encoding="utf-8").split("\n"):
            if line.strip() and not line.startswith("#") and "\t" in line:
                a, b = line.split("\t", 1)
                out.add((a.strip(), " ".join(b.split())))
    return out


# ------------------------------------------------------------- code resolving
_src_cache: dict[Path, str] = {}


def read(p: Path) -> str:
    if p not in _src_cache:
        _src_cache[p] = p.read_text(errors="replace")
    return _src_cache[p]


def find_rs(root: Path, path: str) -> Path | None:
    for cand in (root / path, root / "crates" / path):
        if cand.is_file():
            return cand
    return None


def decl_re(name: str, py: bool = False) -> re.Pattern:
    if py:
        return re.compile(
            rf"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+{re.escape(name)}\b",
            re.MULTILINE,
        )
    return re.compile(
        rf"\b(?:fn|struct|enum|trait|const|static|type|mod|union)\s+{re.escape(name)}\b"
    )


def resolve_item(root: Path, path: str, item: str) -> tuple[Path, int] | None:
    """File and offset of ``item`` declared in ``path`` or in its submodule directory."""
    f = find_rs(root, path)
    if f is None:
        return None
    parts = item.split("::")
    name = parts[-1]
    pat = decl_re(name, py=f.suffix == ".py")
    # `Type::method`: look inside `impl Type` / `impl Trait for Type` first, so
    # two impls with a method of the same name resolve to the right one.
    owner = (
        re.compile(rf"\bimpl\b[^{{;]*?\b{re.escape(parts[-2])}\b[^{{;]*\{{")
        if len(parts) > 1 and f.suffix != ".py"
        else None
    )
    cands = [f]
    sub = f.with_suffix("")
    if sub.is_dir():
        cands += sorted(sub.rglob("*.rs"))
    for c in cands:
        text = read(c)
        spans = (
            [
                (m.start(), m.start() + len(item_body(text, m.start())))
                for m in owner.finditer(text)
            ]
            if owner
            else []
        )
        for lo, hi in spans or [(0, len(text))]:
            m = pat.search(text, lo, hi)
            if m:
                # From the start of the line, so `pub` and `async` belong to the item.
                return c, text.rfind("\n", 0, m.start()) + 1
    return None


def py_item_body(text: str, start: int) -> str:
    """A Python ``def``/``class`` from ``start`` to the last line indented under it."""
    line_end = text.find("\n", start)
    if line_end < 0:
        return text[start:]
    indent = len(text[start:line_end]) - len(text[start:line_end].lstrip())
    end = line_end
    for m in re.finditer(r"[^\n]*(?:\n|$)", text[line_end + 1 :]):
        line = m.group().rstrip("\n")
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        end = line_end + 1 + m.end()
        if not m.group():
            break
    return text[start:end]


def item_body(text: str, start: int, py: bool = False) -> str:
    """Text from ``start`` to the end of the braced item (comments and strings skipped)."""
    if py:
        return py_item_body(text, start)
    i, n, depth, opened, nest = start, len(text), 0, False, 0
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            i = text.find("\n", i)
            if i < 0:
                break
        elif text.startswith("/*", i):
            i = text.find("*/", i)
            if i < 0:
                break
            i += 1
        elif c == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif c == "{":
            depth, opened = depth + 1, True
        elif c == "}":
            depth -= 1
            if opened and depth == 0:
                return text[start : i + 1]
        elif c in "([":
            nest += 1
        elif c in ")]":
            nest -= 1
        elif c == ";" and not opened and nest == 0:
            # A `;` inside brackets, e.g. `[[f64; 3]; 3]` in a signature, does not end the item.
            return text[start : i + 1]
        i += 1
    return text[start:]


RUST_CHAR_RE = re.compile(r"'(?:\\.|[^\\'\n])'")
PY_STRING_RE = re.compile(
    r'"""[\s\S]*?"""' r"|'''[\s\S]*?'''" r'|"(?:\\.|[^\\"\n])*"' r"|'(?:\\.|[^\\'\n])*'"
)


def strip_comments(code: str, py: bool = False) -> str:
    """``code`` with its comments removed; string and character literals are kept.

    Rust: ``//`` to the end of the line and ``/* ... */``. Python: ``#`` to the
    end of the line. A ``'`` in Rust that does not open a character literal is a
    lifetime and is kept as it is."""
    out, i, n = [], 0, len(code)
    while i < n:
        c = code[i]
        lit = None
        if py and c in "\"'":
            lit = PY_STRING_RE.match(code, i)
        elif not py and c == "'":
            lit = RUST_CHAR_RE.match(code, i)
        if lit:
            out.append(lit.group())
            i = lit.end()
        elif (py and c == "#") or (not py and code.startswith("//", i)):
            j = code.find("\n", i)
            i = n if j < 0 else j
        elif not py and code.startswith("/*", i):
            j = code.find("*/", i + 2)
            i = n if j < 0 else j + 2
            out.append(" ")
        elif not py and c == '"':
            j = i + 1
            while j < n and code[j] != '"':
                j += 2 if code[j] == "\\" else 1
            out.append(code[i : j + 1])
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def excerpt_pieces(block: str, py: bool = False) -> list[str]:
    """The code of an excerpt, split at its gap lines (``// ...`` or ``# ...``),
    with comments removed and whitespace normalized; empty pieces dropped."""
    gap = re.compile(r"^\s*#\s*\.\.\." if py else r"^\s*//\s*\.\.\.")
    pieces, cur = [], []
    for line in block.split("\n"):
        if gap.match(line):
            pieces.append("\n".join(cur))
            cur = []
        else:
            cur.append(line)
    pieces.append("\n".join(cur))
    return [x for x in (norm(strip_comments(p, py)) for p in pieces) if x]


def excerpt_occurs(block: str, body: str, py: bool = False) -> bool:
    """Every piece of the excerpt occurs in ``body``, in order, comments ignored.

    Comments are the reader's and are not compared: STYLE.md asks an excerpt to
    comment each line with the term it computes, which the source does not."""
    pieces = excerpt_pieces(block, py)
    hay = norm(strip_comments(body, py))
    pos = 0
    for piece in pieces:
        k = hay.find(piece, pos)
        if k < 0:
            return False
        pos = k + len(piece)
    return bool(pieces)


def expand_refs(spec: str, pattern: re.Pattern = CODE_REF_RE) -> list[tuple[str, str]]:
    """'a.rs::{x, y}' -> [(a.rs, x), (a.rs, y)]."""
    out = []
    for path, items in pattern.findall(spec):
        if items.startswith("{"):
            out += [(path, s.strip()) for s in items[1:-1].split(",") if s.strip()]
        else:
            out.append((path, items))
    return out


def check_code_refs(root: Path, where: str, spec: str, rep: Report) -> None:
    for path, item in expand_refs(spec):
        if find_rs(root, path) is None:
            rep.err(where, f"code reference file not found: {path}")
        elif resolve_item(root, path, item) is None:
            rep.err(where, f"code reference not declared: {path}::{item}")


# ----------------------------------------------------------------- the checks
def claim_defined(script: str, claim: str) -> bool:
    c = re.escape(claim)
    pats = [
        rf"def\s+claim_?{c}\b",
        rf"(?i)\bclaim\s+{c}\b",
        rf"\[{c}\]",
        rf"""["']{c}["']""",
    ]
    if claim.isdigit():
        pats.append(rf"(?m)^\s{{0,4}}{c}\s{{2,}}\S")
    return any(re.search(p, script) for p in pats)


def check_box(
    root: Path,
    where: str,
    kind: str,
    body: str,
    rep: Report,
    ids: set[str],
    release: bool,
    registry: dict,
) -> bool:
    f = parse_fields(body)
    bid = f.get("id", "")
    if not bid:
        rep.err(where, f"{kind} box has no id")
        return False
    if bid in ids:
        rep.err(where, f"duplicate box id {bid}")
    ids.add(bid)
    if kind == "unverified":
        if not f.get("todo"):
            rep.err(where, f"unverified box {bid} has no todo")
        return True
    for k in ("script", "claim", "runner", "code"):
        if not f.get(k):
            rep.err(where, f"box {bid}: missing field {k}")
    script = f.get("script")
    if script:
        sp = root / script
        if not sp.is_file():
            rep.err(where, f"box {bid}: script not found: {script}")
        elif f.get("claim") and not claim_defined(read(sp), f["claim"]):
            rep.err(where, f"box {bid}: script {script} defines no claim {f['claim']}")
    runner = f.get("runner")
    pending = f.get("runner_state") == "pending-merge"
    if runner:
        rp = root / runner
        if not rp.is_file():
            if not pending:
                rep.err(where, f"box {bid}: runner not found: {runner}")
            elif release:
                rep.err(
                    where, f"box {bid}: runner_state=pending-merge in a release build"
                )
        else:
            if script and Path(script).name not in read(rp):
                rep.err(
                    where,
                    f"box {bid}: runner {runner} does not name {Path(script).name}",
                )
            if pending:
                rep.warn(
                    where, f"box {bid}: runner exists, drop runner_state=pending-merge"
                )
    if f.get("code"):
        check_code_refs(root, f"{where} box {bid}", f["code"], rep)
    if f.get("rust_test"):
        check_code_refs(root, f"{where} box {bid} rust_test", f["rust_test"], rep)
    else:
        rep.notes.append(f"{where}: box {bid} is identity-only (no rust_test)")
    reg = f.get("registry")
    if reg and reg not in registry.get("methods", {}):
        rep.err(where, f"box {bid}: registry id {reg} not under methods")
    return False


def split_ids(v: str) -> list[str]:
    return [
        s.strip()
        for s in v.split(",")
        if s.strip() and s.strip().lower() not in {"-", "none"}
    ]


def check_theory(root: Path, where: str, spec: str, rep: Report) -> None:
    pat = re.compile(
        r'([\w./\-]+\.md)(?:#((?:"[^"]*"|[^\s,;"]+)(?:\s*,\s*(?:"[^"]*"|[^\s,;"]+))*))?'
    )
    for m in pat.finditer(spec):
        path, anchors = m.group(1), m.group(2)
        fp = root / path
        if not fp.is_file():
            rep.err(where, f"theory file not found: {path}")
            continue
        # The include is expanded from text read in text mode, which turns a lone
        # carriage return into a newline: only the byte check sees it.
        check_control_chars(fp, f"{where} {path}", rep)
        for a in re.findall(r'"([^"]*)"|([^\s,"]+)', anchors or ""):
            want = a[0] or a[1]
            if not find_heading(read(fp), want):
                rep.err(where, f"heading not found in {path}: {want!r}")


# Any C0 control byte but newline, and DEL. A LaTeX command written through a
# non-raw Python string loses its backslash this way: "\beta" becomes a
# backspace and "eta", "\frac" a form feed and "rac", "\rm" a carriage return.
# HTML renders the damage silently; xelatex rejects the file ("Text line
# contains an invalid character"), which first showed on the v0.1.0rc12 PDF.
# A carriage return before a newline is a CRLF line ending (a Windows checkout
# or a file written in text mode there), not damage; a lone one is.
CONTROL_RE = re.compile(rb"[\x00-\x09\x0b\x0c\x0e-\x1f\x7f]|\r(?!\n)")
CONTROL_NAMES = {7: r"\a", 8: r"\b", 9: r"\t", 11: r"\v", 12: r"\f", 13: r"\r"}


def check_control_chars(p: Path, where: str, rep: Report) -> None:
    # Read bytes: text mode turns a lone carriage return into a newline.
    data = p.read_bytes()
    for m in CONTROL_RE.finditer(data):
        line = data.count(b"\n", 0, m.start()) + 1
        byte = m.group()[0]
        hint = CONTROL_NAMES.get(byte)
        cause = f" (a lost backslash? {hint} was read as an escape)" if hint else ""
        rep.err(where, f"line {line}: control character 0x{byte:02x}{cause}")


# A code span inside math: pandoc hands the backticks and underscores to LaTeX
# ("! Double subscript" on `build_s_d_kind`), and MathJax shows the backticks.
# A formula does not span a blank line or a table cell. Put the span after it: $$ ... $$ (`name`).
# An inline formula stays on one line; it may hold a vertical bar (|a|^2).
MATH_RE = re.compile(
    r"\$\$(?P<disp>(?:(?!\n[ \t]*\n).)+?)\$\$"
    r"|(?<![\\$])\$(?=\S)(?P<inl>[^\n]+?)(?<=\S)\$(?![\d$])",
    re.S,
)
# A table row, possibly quoted. Its unescaped bars separate cells.
TABLE_ROW_RE = re.compile(r"^(?:[ \t]*>)*[ \t]*\|.*$", re.M)


def check_math_code_spans(text: str, where: str, rep: Report) -> None:
    # A dollar inside a code span (`$HOME`) is code, not math: replace it first so
    # it does not pair with one further down the page. The span itself stays, so
    # a span inside a formula is still seen. Match whole spans left to right, so
    # the closing backtick of one span never pairs with the opening backtick of
    # the next. A span opens and closes with backtick runs of the same length
    # (``a`b``), as in CommonMark.
    text = re.sub(
        r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)",
        lambda m: m.group().replace("$", "S"),
        text,
    )
    # A table cell ends a formula: turn each row's cell separators into blank lines.
    text = TABLE_ROW_RE.sub(lambda m: re.sub(r"(?<!\\)\|", "\n\n", m.group()), text)
    for m in MATH_RE.finditer(text):
        body = m.group("disp") or m.group("inl")
        if "`" in body:
            snippet = " ".join(body[body.index("`") :].split())[:40]
            rep.err(where, f"code span inside math, move it outside the $: {snippet}")


def check_page(root: Path, p: Path, rep: Report, ctx: dict, release: bool) -> None:
    where = rel(root, p)
    check_control_chars(p, where, rep)
    text = p.read_text()
    prose = strip_fences(text)
    # Included theory sections are part of the page; line numbers are of the
    # expanded text.
    check_math_code_spans(strip_fences(expand_includes(root, text)), where, rep)

    for kind, body in BOX_RE.findall(prose):
        if check_box(
            root, where, kind, body, rep, ctx["ids"], release, ctx["registry"]
        ):
            ctx["unverified"].append((where, parse_fields(body)))
        ctx["boxes"] += 1

    for spec in INCLUDE_RE.findall(prose):
        check_theory(root, f"{where} include", spec, rep)

    if len(EXCERPT_MARK_RE.findall(text)) != len(EXCERPT_RE.findall(text)):
        rep.err(where, "an excerpt marker is not directly followed by a fenced block")
    for ref, block in EXCERPT_RE.findall(text):
        # A braced list quotes several items in one block: the block is matched
        # against their bodies joined in the listed order.
        refs = expand_refs(ref, EXCERPT_REF_RE)
        hits = [resolve_item(root, path, item) for path, item in refs]
        if not refs or None in hits:
            rep.err(where, f"excerpt target not found: {ref}")
            continue
        py = hits[0][0].suffix == ".py"
        bodies = "\n".join(item_body(read(f), at, py) for f, at in hits)
        if not excerpt_occurs(block, bodies, py):
            rep.err(where, f"excerpt does not occur in {ref}")

    for i, line in enumerate(strip_fences(text).split("\n")):
        for m in LINE_PIN_RE.finditer(line):
            if (
                m.group(1).startswith(ROOTS)
                or "/" not in m.group(1)
                or "/src/" in m.group(1)
            ):
                rep.err(
                    where,
                    f"line {i + 1}: line-number pin {m.group()!r} rots with every edit; "
                    "cite file.rs::item, or quote the line in a marked excerpt",
                )

    # Code references in prose, outside boxes' own comments (those were checked above).
    for path, item in expand_refs(BOX_RE.sub("", INCLUDE_RE.sub("", prose))):
        if find_rs(root, path) is None:
            rep.err(where, f"code reference file not found: {path}")
        elif resolve_item(root, path, item) is None:
            rep.err(where, f"code reference not declared: {path}::{item}")

    # Local-only sources must not be linked; relative image targets must exist.
    for target in re.findall(r"\]\(([^)\s]+)\)", prose):
        if LOCAL_ONLY.search(target) and not target.startswith("http"):
            rep.err(where, f"link to a local-only source: {target}")
    for target in re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", prose):
        if not re.match(r"[a-z]+:", target) and not (p.parent / target).is_file():
            rep.err(where, f"image not found: {target}")

    # Backticked repository paths exist.
    scrubbed = BOX_RE.sub("", CODE_REF_RE.sub("CODEREF", prose))
    for tok in re.findall(r"`([^`\n]+)`", scrubbed):
        tok = tok.strip().split("#")[0].split(" ")[0].rstrip(".,:;")
        tok = re.sub(r":\d+(?:-\d+)?$", "", tok)  # a pin is reported above
        if not tok.startswith(ROOTS) or re.search(r"[*<>{}$]|\.\.\.|…", tok):
            continue
        if not (root / tok).exists():
            rep.err(where, f"path does not exist: {tok}")


def check_section_header(root: Path, p: Path, rep: Report, ctx: dict) -> None:
    where = rel(root, p)
    m = HEADER_RE.match(p.read_text())
    if not m:
        rep.err(
            where,
            "no section header comment (<!-- status: ...; registry: ... -->)",
        )
        return
    f = parse_fields(m.group(1))
    key = ctx["page_key"].get(p.relative_to(book_src(root)), where)
    ctx["headers"][key] = f
    if "section" in f:
        rep.err(
            where,
            "header carries a section number; numbers come from position, drop `section:`",
        )
    status = f.get("status", "")
    if status not in STATUSES:
        rep.err(where, f"status {status!r} not one of {sorted(STATUSES)}")
    ctx["status"][status] = ctx["status"].get(status, 0) + 1
    reg = ctx["registry"]
    for rid in split_ids(f.get("registry", "")):
        ctx["covered"].add(rid)
        if rid in reg.get("gaps", {}):
            if status == "ready":
                rep.err(
                    where,
                    f"ready section covers registry gap {rid} ({reg['gaps'][rid].get('reason', '')})",
                )
        elif rid not in reg.get("methods", {}) and rid not in reg.get("external", {}):
            rep.err(where, f"registry id {rid} is not in methods, external or gaps")
    if "theory" in f:
        rep.err(
            where,
            "header carries a `theory:` field; the book owns the derivations and "
            "crates/*/theory.md is generated from it, drop the field",
        )


def chapter_dirs(root: Path) -> list[Path]:
    return sorted(d for d in book_src(root).glob("[0-9][0-9]-*") if d.is_dir())


def chapter_intro(chapter: Path) -> Path | None:
    """The chapter's own page: index.md, or 00-chapter.md when it carries a header."""
    for name in ("index.md", "00-chapter.md"):
        if (chapter / name).is_file():
            return chapter / name
    return None


def chapter_sections(chapter: Path) -> list[Path]:
    return sorted(
        p for p in chapter.glob("[0-9][0-9]-*.md") if p.name != "00-chapter.md"
    )


def build_summary(root: Path) -> str:
    """Front matter and notation are unnumbered prefix chapters; every other chapter
    is a numbered part. The titles carry the numbers the build gives them
    (book.toml turns mdBook's automatic section labels off)."""
    src = book_src(root)
    nb = numbering(root)

    def h1(p: Path, default: str) -> str:
        page = p.relative_to(src)
        for _, lvl, title, label in label_headings(p.read_text(encoding="utf-8")):
            if lvl == 1:
                num = nb.page_number.get(page)
                return (
                    fmt_number(num, title) if num and nb.page_shown.get(page) else title
                )
        return default

    out = ["# Summary", ""]
    for chapter in chapter_dirs(root):
        if chapter.name.startswith("00-"):
            for s in chapter_sections(chapter):
                out.append(f"[{h1(s, s.stem)}]({chapter.name}/{s.name})")
    for p in sorted(src.glob("*.md")):
        if p.name != "SUMMARY.md" and not p.name.startswith("appendix-"):
            out.append(f"[{h1(p, p.stem)}]({p.name})")
    out.append("")
    for chapter in chapter_dirs(root):
        if chapter.name.startswith("00-"):
            continue
        secs = chapter_sections(chapter)
        intro = chapter_intro(chapter)
        if intro is None:
            # check_chapter_titles reports the missing page as an error.
            out.append(f"- [{chapter.name}]()")
        else:
            out.append(f"- [{h1(intro, chapter.name)}]({chapter.name}/{intro.name})")
        for s in secs:
            out.append(f"  - [{h1(s, s.stem)}]({chapter.name}/{s.name})")
    apps = appendix_files(root)
    if apps:
        out.append("")
        out += [f"[{h1(a, a.stem)}]({a.name})" for a in apps]
    return "\n".join(out) + "\n"


def first_h1(text: str) -> str | None:
    for _, lvl, title, _ in label_headings(text):
        if lvl == 1:
            return title
    return None


def check_chapter_titles(root: Path, rep: Report) -> None:
    """Every chapter has an intro page, and no title writes its own number: the
    build numbers chapter and section titles from position. Appendices are titled
    'Appendix X' by hand."""
    for chapter in chapter_dirs(root):
        n = int(chapter.name[:2])
        where = rel(root, chapter)
        intro = chapter_intro(chapter)
        if n > 0 and intro is None:
            rep.err(where, "chapter has no index.md (a chapter intro page is required)")
        for p in ([intro] if intro else []) + chapter_sections(chapter):
            w = rel(root, p)
            h = first_h1(p.read_text(encoding="utf-8"))
            if h is None:
                rep.err(w, "no H1 title")
            elif re.match(r"\d", h):
                rep.err(
                    w,
                    f"title must not start with a number (the build numbers it): {h!r}",
                )
    for p in appendix_files(root):
        h = first_h1(p.read_text(encoding="utf-8")) or ""
        if re.match(r"\d", h):
            rep.err(rel(root, p), f"appendix title must not start with a number: {h!r}")
    n0 = book_src(root) / "00-notation.md"
    if n0.is_file() and re.match(r"\d", first_h1(n0.read_text(encoding="utf-8")) or ""):
        rep.err(rel(root, n0), "notation title must be unnumbered")


def git_show(root: Path, ref: str, path: str) -> str | None:
    r = subprocess.run(
        ["git", "-C", str(root), "show", f"{ref}:{path}"],
        capture_output=True,
        text=True,
    )
    return r.stdout if r.returncode == 0 else None


# ------------------------------------------------------------------ appendices
GEN_NOTE = (
    "Generated by `scripts/book_build.py --write-appendices`. Do not edit by hand: "
    "the checker fails when this page differs from what the generator writes."
)


def page_label(root: Path, p: Path, nb: Numbering | None = None) -> str:
    """'10.1' for a section, 'ch. 10' for a chapter index, 'Notation', 'App. D'."""
    nb = nb or numbering(root)
    page = p.relative_to(book_src(root))
    num = nb.page_number.get(page)
    if p.name.startswith("appendix-") and num:
        return f"App. {num}"
    if p.name == "00-notation.md":
        return "Notation"
    if num and "." not in num:
        return f"ch. {num}"
    if num:
        return num
    if p.name.startswith("00-"):
        return "Notation"
    return p.stem


def label_key(lab: str) -> tuple:
    """Sort key: Notation, chapters and sections numerically, then appendices."""
    m = re.match(r"(\d+)\.(\d+)$", lab)
    if m:
        return (1, int(m.group(1)), int(m.group(2)), "")
    m = re.match(r"ch\. (\d+)$", lab)
    if m:
        return (1, int(m.group(1)), -1, "")
    if lab.startswith("App. "):
        return (2, 0, 0, lab)
    return (0, 0, 0, lab)


def cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ").strip()


def source_pages(root: Path) -> list[Path]:
    """Pages the indexes are built from: everything except the generated appendices."""
    gen = {GENERATED[k] for k in GENERATED}
    return [p for p in all_pages(root) if p.name not in gen]


def scan_boxes(root: Path) -> list[tuple[str, str, dict]]:
    """(kind, page label, fields) for every box, in book order."""
    out = []
    nb = numbering(root)
    for p in source_pages(root):
        lab = page_label(root, p, nb)
        for kind, body in BOX_RE.findall(strip_fences(p.read_text())):
            out.append((kind, lab, parse_fields(body)))
    out.sort(key=lambda b: (label_key(b[1]), b[2].get("id", "")))
    return out


def page_link(root: Path, p: Path, nb: Numbering | None = None) -> tuple[str, str]:
    """(page label, Markdown link to the page from a page at the top of book/src)."""
    lab = page_label(root, p, nb)
    return lab, f"[{lab}]({p.relative_to(book_src(root)).as_posix()})"


def links(pairs: set[tuple[str, str]]) -> str:
    """The links of (label, link) pairs, in label order."""
    return ", ".join(link for _, link in sorted(pairs, key=lambda t: label_key(t[0])))


def scan_code_refs(root: Path) -> dict[tuple[str, str], set[tuple[str, str]]]:
    """{(path under crates/, item): (page label, link)} over every ``file.rs::item`` reference."""
    refs: dict[tuple[str, str], set[tuple[str, str]]] = {}
    nb = numbering(root)
    for p in source_pages(root):
        lab = page_link(root, p, nb)
        text = re.sub(
            r"<!--\s*unverified:.*?-->", "", strip_fences(p.read_text()), flags=re.S
        )
        for path, item in expand_refs(text):
            path = path.removeprefix("crates/")
            refs.setdefault((path, item), set()).add(lab)
    return refs


TEST_ATTR_RE = re.compile(r"#\[(?:[\w:]*::)?(?:test|rstest|test_case)\b")


def item_kind(root: Path, path: str, item: str) -> str:
    """'test', 'function', 'type', 'constant' or 'module' for a cited Rust item."""
    hit = resolve_item(root, path, item)
    if hit is None:
        return "-"
    f, start = hit
    text = read(f)
    line = text[start : text.find("\n", start)]
    word = re.search(r"\b(fn|struct|enum|trait|union|type|const|static|mod)\b", line)
    kw = word.group(1) if word else ""
    if kw == "fn":
        # The attribute and doc-comment lines directly above the declaration.
        above = []
        for ln in reversed(text[:start].split("\n")[:-1]):
            if not ln.strip().startswith(("#[", "//")):
                break
            above.append(ln)
        in_tests = "/tests/" in f.as_posix() or "/benches/" in f.as_posix()
        is_test = any(TEST_ATTR_RE.search(ln) for ln in above)
        return "test" if is_test or in_tests else "function"
    return {
        "struct": "type",
        "enum": "type",
        "trait": "type",
        "union": "type",
        "type": "type",
        "const": "constant",
        "static": "constant",
        "mod": "module",
    }.get(kw, "-")


BARE_NAME_RE = re.compile(r"`([a-z][a-z0-9]*_[a-z0-9_]*)(?:\(\))?`")


def bare_names(root: Path) -> set[str]:
    """Backticked snake_case names in running text that are not a checked reference."""
    out: set[str] = set()
    for p in source_pages(root):
        text = re.sub(r"<!--.*?-->", "", strip_fences(p.read_text()), flags=re.DOTALL)
        out.update(BARE_NAME_RE.findall(text))
    return out


def load_registry(root: Path) -> dict:
    rp = root / "testdata/derivations/registry.json"
    return json.loads(rp.read_text()) if rp.is_file() else {}


def appendix_a(root: Path) -> str:
    boxes = scan_boxes(root)
    verified = [b for b in boxes if b[0] == "verified"]
    unverified = [b for b in boxes if b[0] == "unverified"]
    reg = load_registry(root)
    out = [
        "# Appendix A: Verified equations and proof scripts {#appendix-a}",
        "",
        "<!-- status: ready; registry: none -->",
        "",
        GEN_NOTE,
        "",
        f"{len(verified)} verified equations and {len(unverified)} unverified equations. "
        "A verified equation names a proof script, the claim in it, the test runner "
        "that runs the script, and the code it describes; the checker resolves every "
        "one of them.",
        "",
        "## Verified equations {#appendix-a-verified}",
        "",
        (
            "The Claim column is the one claim of the script that the box binds and "
            "the checker resolves. A box's Proof row may name further checks of the "
            "same script; the runner runs them, but the build does not bind them to "
            "the box."
        ),
        "",
        "| Box | Section | Proof script | Claim | Registry |",
        "|---|---|---|---|---|",
    ]
    for _, lab, f in verified:
        out.append(
            f"| `{cell(f.get('id', ''))}` | {lab} | `{cell(f.get('script', ''))}` | "
            f"{cell(f.get('claim', ''))} | {cell(f.get('registry', '')) or '-'} |"
        )
    by_script: dict[str, list[tuple[str, str]]] = {}
    for _, lab, f in verified:
        by_script.setdefault(f.get("script", ""), []).append((lab, f.get("id", "")))
    out += [
        "",
        "## Proof scripts {#appendix-a-scripts}",
        "",
        "| Script | Boxes | Sections |",
        "|---|---|---|",
    ]
    for script in sorted(by_script):
        labs = sorted({lab for lab, _ in by_script[script]}, key=label_key)
        out.append(
            f"| `{cell(script)}` | {len(by_script[script])} | {', '.join(labs)} |"
        )
    covered: dict[str, set[str]] = {}
    nb = numbering(root)
    for p in section_files(root):
        m = HEADER_RE.match(p.read_text())
        if m:
            fields = parse_fields(m.group(1))
            if fields.get("status", "") == "gap":
                continue  # a stub holds no derivation to send the reader to
            for rid in split_ids(fields.get("registry", "")):
                covered.setdefault(rid, set()).add(page_label(root, p, nb))
    out += [
        "",
        "## Registry methods {#appendix-a-registry}",
        "",
        "`testdata/derivations/registry.json` is the coverage ledger: every method "
        "with a derivation and a proof, every method of an external program, and "
        "every recorded gap.",
        "",
        "| Method | Sections | Registry scripts |",
        "|---|---|---|",
    ]
    for mid in sorted(reg.get("methods", {})):
        scripts = reg["methods"][mid].get("scripts", [])
        labs = sorted(covered.get(mid, set()), key=label_key)
        out.append(
            f"| {mid} | {', '.join(labs) or '-'} | "
            f"{', '.join(f'`{cell(s)}`' for s in scripts) or '-'} |"
        )
    external = reg.get("external", {})
    if external:
        out += [
            "",
            "Methods whose equations live in another program, which ferric calls:",
            "",
            "| Method | Program | Papers |",
            "|---|---|---|",
        ]
        for mid in sorted(external):
            papers = "; ".join(
                f"{p['method']}: {p['citation']}, doi:{p['doi']}"
                for p in external[mid].get("papers", [])
            )
            program = cell(external[mid].get("program", ""))
            out.append(f"| {mid} | {program} | {cell(papers)} |")
    out += ["", "Recorded gaps (no proof yet):", "", "| Gap | Reason |", "|---|---|"]
    for gid in sorted(reg.get("gaps", {})):
        out.append(f"| {gid} | {cell(reg['gaps'][gid].get('reason', ''))} |")
    out += [
        "",
        "## Unverified equations {#appendix-a-unverified}",
        "",
        (
            "Equations stated with no machine check yet. What each still needs is "
            "recorded in the box's `todo` field on its page."
        ),
        "",
        "| Box | Section |",
        "|---|---|",
    ]
    for _, lab, f in unverified:
        out.append(f"| `{cell(f.get('id', ''))}` | {lab} |")
    return "\n".join(out) + "\n"


def appendix_b(root: Path) -> str:
    refs = scan_code_refs(root)
    crates: dict[str, list[tuple[str, str]]] = {}
    for path, item in refs:
        crates.setdefault(path.split("/")[0], []).append((path, item))
    bare = bare_names(root)
    out = [
        "# Appendix B: Functions cited {#appendix-b}",
        "",
        "<!-- status: ready; registry: none -->",
        "",
        GEN_NOTE,
        "",
        f"{len(refs)} items in {len(crates)} crates are named in the book as "
        "a Rust file path and an item name joined by two colons, in the text, in a verified equation's `code` or "
        "`rust_test` field, or in an excerpt header. The checker resolves each to "
        "a declaration. Each row gives the kind of the declaration (function, "
        "test, type, constant or module) and links the sections that name the item.",
        "",
        (
            f"The text also has {len(bare)} distinct backticked snake_case names that are "
            "not in this checked form: functions named without their file, and "
            "configuration keys and variables. The checker does not resolve those."
        ),
    ]
    for crate in sorted(crates):
        out += [
            "",
            f"## {crate} {{#appendix-b-{re.sub(r'[^a-z0-9]+', '-', crate.lower()).strip('-')}}}",
            "",
            "| Item | Kind | Sections |",
            "|---|---|---|",
        ]
        for path, item in sorted(crates[crate]):
            out.append(
                f"| `{path}::{item}` | {item_kind(root, path, item)} | "
                f"{links(refs[(path, item)])} |"
            )
    return "\n".join(out) + "\n"


def md_table(text: str, header_first: str) -> list[list[str]]:
    """Rows (cells) of the first Markdown table whose header starts with ``header_first``."""
    rows: list[list[str]] = []
    inside = False
    for line in text.split("\n"):
        if not inside:
            if line.startswith("|") and line.strip("| ").startswith(header_first):
                inside = True
                rows.append(split_row(line))
            continue
        if not line.startswith("|"):
            break
        if re.fullmatch(r"\|[\s:|-]+\|?", line):
            continue
        rows.append(split_row(line))
    return rows


def split_row(line: str) -> list[str]:
    cells = re.split(r"(?<!\\)\|", line.strip())[1:-1]
    return [c.strip() for c in cells]


def plain(s: str) -> str:
    """Markdown link text only; markup that renders badly in a table cell dropped."""
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    return s.replace("**", "")


GRADE_ORDER = ["Smoke", "Proven (narrow)", "Proven"]
GRADE_VARIANT = {
    "Smoke": "Smoke",
    "ProvenNarrow": "Proven (narrow)",
    "Proven": "Proven",
}


def rust_const_block(text: str, name: str) -> str:
    """The body of ``pub const NAME: ... = &[ ... ];`` in a Rust source, or ''."""
    m = re.search(rf"pub const {name}\b[^=]*=\s*&\[(.*?)\n\];", text, re.DOTALL)
    return m.group(1) if m else ""


def task_grades(root: Path) -> dict[tuple[str, str], str | None]:
    """{(task, kind): cap or None} for every graded task row of the certificate."""
    cp = root / "crates/ferric-core/src/certificate.rs"
    text = cp.read_text() if cp.is_file() else ""
    rows = re.findall(
        r'\("(\w+)",\s*"([^"]+)"\)', rust_const_block(text, "TASK_KIND_ROWS")
    )
    caps = {
        (t, k): GRADE_VARIANT.get(g)
        for t, k, g in re.findall(
            r'\("(\w+)",\s*"([^"]+)",\s*Grade::(\w+)\)',
            rust_const_block(text, "TASK_KIND_GRADE_CAPS"),
        )
    }
    return {(t, k): caps.get((t, k)) for t, k in rows}


def task_grade(kind_grade: str, cap: str | None) -> str:
    """The lower of a kind's grade and a task ceiling."""
    if cap is None or kind_grade not in GRADE_ORDER or cap not in GRADE_ORDER:
        return kind_grade
    return min(kind_grade, cap, key=GRADE_ORDER.index)


def kind_chapters(root: Path, reg: dict) -> dict[str, str]:
    """{kind: links to the chapters} from the registry's ``cli:<kind>`` routes."""
    nb = numbering(root)
    src = book_src(root)
    out: dict[str, str] = {}
    for route, mids in reg.get("routes", {}).items():
        if not route.startswith("cli:"):
            continue
        chapters: set[tuple[str, str]] = set()
        for mid in mids:
            for ref in reg.get("methods", {}).get(mid, {}).get("book", []):
                page = Path(ref.split("#")[0]).relative_to("book/src")
                num = nb.page_number.get(page)
                if not num:
                    continue
                ch = num.split(".")[0]
                index = page.parent / "index.md"
                if (src / index).is_file():
                    chapters.add((f"ch. {ch}", f"[{ch}]({index.as_posix()})"))
        out[route[4:]] = links(chapters)
    return out


def appendix_c(root: Path) -> str:
    vp = root / "site/src/reference/validation.md"
    text = vp.read_text() if vp.is_file() else ""
    grades = md_table(text, "Grade")
    matrix = md_table(text, "`method.kind`")
    out = [
        "# Appendix C: Validation grades {#appendix-c}",
        "",
        "<!-- status: ready; registry: none -->",
        "",
        GEN_NOTE,
        "",
        "The grades are those of `site/src/reference/validation.md`, which is the "
        "authority. The certificate block a graded run prints carries the same word; "
        "the JSON certificate spells it `proven`, `proven_narrow` or `smoke` (and "
        "`ungraded` for a run with no grade). "
        "A grade is for the exact method named; the Caveat column of the source "
        "page says what each grade does and does not cover, and the Anchors table "
        "there holds the numbers.",
        "",
        "## The grades {#appendix-c-grades}",
        "",
        "| Grade | Meaning |",
        "|---|---|",
    ]
    for r in grades[1:]:
        if len(r) >= 2:
            out.append(f"| {cell(plain(r[0]))} | {cell(plain(r[1]))} |")
    out += [
        "",
        "## Grade of each CLI method kind {#appendix-c-kinds}",
        "",
        (
            'The Energy column is the kind\'s grade. `task = "optimize"` and '
            '`task = "frequencies"` are graded separately by the certificate '
            "(`TASK_KIND_ROWS` and `TASK_KIND_GRADE_CAPS` in the `ferric-core` "
            "certificate module): a task row takes the lower of "
            "the kind's grade and its ceiling, and a task with no row is not graded. "
            '`task = "md"` is not graded. The Chapters column comes from the '
            "registry's routes for the kind; a kind with no route shows its family name."
        ),
        "",
    ]
    tasks = task_grades(root)
    chapters = kind_chapters(root, load_registry(root))
    if matrix:
        head = matrix[0]
        want = {
            "kind": "`method.kind`",
            "family": "Family",
            "py": "Python",
            "grade": "Grade",
        }
        ix = {k: head.index(v) for k, v in want.items() if v in head}
        tally: dict[str, int] = {}
        rows = []
        for r in matrix[1:]:
            if len(r) != len(head) or len(ix) != len(want):
                continue
            g = cell(plain(r[ix["grade"]]))
            tally[g] = tally.get(g, 0) + 1
            kind = plain(r[ix["kind"]]).strip("`")
            per_task = [
                task_grade(g, tasks[(t, kind)]) if (t, kind) in tasks else "not graded"
                for t in ("optimize", "frequencies")
            ]
            rows.append(
                f"| {cell(r[ix['kind']])} | {chapters.get(kind) or cell(plain(r[ix['family']]))} | "
                f"{cell(r[ix['py']])} | {g} | {per_task[0]} | {per_task[1]} |"
            )
        out.append(
            f"{len(rows)} kinds: "
            + ", ".join(f"{n} {g}" for g, n in sorted(tally.items()))
            + "."
        )
        out += [
            "",
            "| `method.kind` | Chapters | Python | Energy | `optimize` | `frequencies` |",
            "|---|---|---|---|---|---|",
        ]
        out += rows
    else:
        out.append("The validation page has no method matrix.")
    return "\n".join(out) + "\n"


APPENDIX_BUILDERS = {"A": appendix_a, "B": appendix_b, "C": appendix_c}


def write_appendices(root: Path) -> list[str]:
    """Write appendices A-C; returns the files written."""
    written = []
    for letter, name in GENERATED.items():
        dest = book_src(root) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(APPENDIX_BUILDERS[letter](root))
        written.append(rel(root, dest))
    return written


def check_appendices(root: Path, rep: Report) -> None:
    for letter, name in GENERATED.items():
        dest = book_src(root) / name
        where = rel(root, dest)
        if not dest.is_file():
            rep.err(where, "missing; run scripts/book_build.py --write-appendices")
        elif dest.read_text() != APPENDIX_BUILDERS[letter](root):
            rep.err(where, "stale; run scripts/book_build.py --write-appendices")


# --------------------------------------------------------- links into the book
# Code comments, proof scripts, the user guide and the registry point into the
# book as ``book/src/<page>.md#<label>``. Each must name a page that exists and
# a heading label on that page.
BOOK_LINK_RE = re.compile(r"book/src/((?:[\w.-]+/)*[\w.-]+\.md)#([a-z0-9][\w:-]*)")
BOOK_LINK_GLOBS = (
    "crates/*/src/**/*.rs",
    "crates/*/tests/**/*.rs",
    "crates/*/benches/**/*.rs",
    "crates/*/shim/*.cc",
    "crates/*/shim/*.h",
    "crates/*/*.md",
    "crates/*/python/*/*.pyi",
    "scripts/**/*.py",
    "site/src/**/*.md",
    "testdata/derivations/*.json",
    "testdata/reference/validation/**/*.json",
    "CONTRIBUTING.md",
    "README.md",
    ".github/**/*.yml",
)


def check_book_links(root: Path, rep: Report) -> None:
    nb = numbering(root)
    labels: dict[str, set[str]] = {}
    for (kind, lab), t in nb.targets.items():
        if kind == "sec":
            labels.setdefault(t.page.as_posix(), set()).add(lab)
    seen: set[Path] = set()
    for pat in BOOK_LINK_GLOBS:
        for f in sorted(root.glob(pat)):
            if f in seen or not f.is_file():
                continue
            seen.add(f)
            text = f.read_text(errors="replace")
            if "book/src/" not in text:
                continue
            for m in BOOK_LINK_RE.finditer(text):
                page, lab = m.group(1), m.group(2)
                line = text.count("\n", 0, m.start()) + 1
                where = f"{rel(root, f)}:{line}"
                if not (book_src(root) / page).is_file():
                    rep.err(where, f"book page not found: book/src/{page}")
                elif lab not in labels.get(page, set()):
                    rep.err(where, f"label {lab!r} is not a heading of book/src/{page}")


# ------------------------------------------------------------ theory indexes
# Each crates/<crate>/theory.md is a generated index into the book: the book
# owns the derivations. A page covers a crate when it cites code of that crate
# (``<crate>/src/file.rs::item``, in prose, an excerpt or a box).
THEORY_NOTE = (
    "<!-- Generated by `scripts/book_build.py --write-theory-index`. Do not edit "
    "by hand: `scripts/book_build.py --check` fails when this file differs from "
    "what the generator writes. -->"
)


def theory_index_crates(root: Path) -> list[str]:
    """Crates that carry a theory.md index, by directory name."""
    return sorted(p.parent.name for p in (root / "crates").glob("*/theory.md"))


def crate_of(path: str) -> str:
    return path.removeprefix("crates/").split("/", 1)[0]


def theory_index_rows(root: Path, crate: str) -> list[tuple[str, str, str, list, list]]:
    """(title, label, page path, scripts, box ids) of each page citing ``crate``, in book order."""
    rows = []
    gen = {GENERATED[k] for k in GENERATED}
    for p, _kind, _num, _ch in book_pages(root):
        if p.name in gen:
            continue
        text = strip_fences(p.read_text())
        if not any(crate_of(path) == crate for path, _ in expand_refs(text)):
            continue
        heads = [h for h in label_headings(p.read_text()) if h[3]]
        title, label = (heads[0][2], heads[0][3]) if heads else (p.stem, "")
        scripts: set[str] = set()
        boxes: list[str] = []
        for kind, body in BOX_RE.findall(text):
            f = parse_fields(body)
            spec = f.get("code", "") + " " + f.get("rust_test", "")
            if kind == "verified" and any(
                crate_of(path) == crate for path, _ in expand_refs(spec)
            ):
                boxes.append(f.get("id", "?"))
                if f.get("script"):
                    scripts.add(f["script"])
        rows.append((title, label, rel(root, p), sorted(scripts), sorted(set(boxes))))
    return rows


def theory_index(root: Path, crate: str) -> str:
    rows = theory_index_rows(root, crate)
    out = [
        f"# {crate}: theory index",
        "",
        THEORY_NOTE,
        "",
        f"The derivations, proofs and measurements for `{crate}` are in the ferric "
        "book (`book/src`, built with `scripts/book_build.py --build`); this file "
        "only lists the book sections that cite its code.",
        "",
        "| Section | Label | Page | Proof scripts | Verified boxes |",
        "|---|---|---|---|---|",
    ]
    for title, label, path, scripts, boxes in rows:
        link = f"[`{path}`](../../{path})"
        s = ", ".join(f"`{x}`" for x in scripts) or "—"
        b = ", ".join(f"`{x}`" for x in boxes) or "—"
        out.append(f"| {cell(title)} | `{label}` | {link} | {s} | {b} |")
    if not rows:
        out.append("| (no book section cites this crate) | | | | |")
    return "\n".join(out) + "\n"


def write_theory_index(root: Path) -> list[str]:
    written = []
    for crate in theory_index_crates(root):
        dest = root / "crates" / crate / "theory.md"
        dest.write_text(theory_index(root, crate))
        written.append(rel(root, dest))
    return written


def check_theory_index(root: Path, rep: Report) -> None:
    for crate in theory_index_crates(root):
        dest = root / "crates" / crate / "theory.md"
        where = rel(root, dest)
        want = theory_index(root, crate)
        if dest.read_text() != want:
            rep.err(where, "stale; run scripts/book_build.py --write-theory-index")
        if "(no book section cites this crate)" in want:
            rep.err(where, "no book section cites this crate's code")


# ------------------------------------------------------------------ PLAN.md
# A section row starts with the label of the section's title, in backticks.
PLAN_ROW_RE = re.compile(rf"^\|\s*`({LABEL})`\s*\|")
PLAN_BEGIN = "<!-- status-table:begin -->"
PLAN_END = "<!-- status-table:end -->"


def plan_rows(text: str) -> list[tuple[int, str, str, str]]:
    """(line index, part, section label, status) for each section row of PLAN section 3."""
    rows, part, in3 = [], "", False
    for i, line in enumerate(text.split("\n")):
        if line.startswith("## "):
            in3 = line.startswith("## 3.")
        if not in3:
            continue
        if line.startswith("### "):
            part = line[4:].replace("Part ", "", 1).strip()
            continue
        r = PLAN_ROW_RE.match(line)
        if r:
            status = line.rstrip().rstrip("|").rsplit("|", 1)[-1].strip()
            rows.append((i, part, r.group(1), status))
    return rows


def section_status(root: Path) -> dict[str, str]:
    """Header status of every written section and appendix, by label."""
    out = {}
    nb = numbering(root)
    src = book_src(root)
    for p in section_files(root) + appendix_files(root):
        m = HEADER_RE.match(p.read_text())
        if m:
            key = nb.page_key.get(p.relative_to(src), rel(root, p))
            out[key] = parse_fields(m.group(1)).get("status", "")
    return out


def plan_counts(rows: list[tuple[int, str, str, str]], actual: dict[str, str]) -> str:
    parts: dict[str, dict[str, int]] = {}
    order: list[str] = []
    for _, part, lab, status in rows:
        st = actual.get(lab, status)
        if part not in parts:
            parts[part] = {s: 0 for s in ("ready", "edit", "gap", "verify")}
            order.append(part)
        parts[part][st] = parts[part].get(st, 0) + 1
    tot = {
        s: sum(parts[p].get(s, 0) for p in order)
        for s in ("ready", "edit", "gap", "verify")
    }
    n = sum(tot.values())
    lines = [
        "| Part | ready | edit | gap | verify | Sections |",
        "|---|---|---|---|---|---|",
    ]
    for part in order:
        c = parts[part]
        lines.append(
            f"| {part} | {c['ready']} | {c['edit']} | {c['gap']} | {c['verify']} | {sum(c.values())} |"
        )
    lines.append(
        f"| **Total** | **{tot['ready']}** | **{tot['edit']}** | **{tot['gap']}** | "
        f"**{tot['verify']}** | **{n}** |"
    )
    pct = lambda k: round(100 * tot[k] / n) if n else 0  # noqa: E731
    lines += [
        "",
        f"{n} sections: {pct('ready')}% `ready`, {pct('edit')}% `edit`, "
        f"{pct('gap')}% `gap` and {pct('verify')}% `verify`.",
    ]
    return "\n".join(lines)


def plan_updated(root: Path) -> str | None:
    """PLAN.md with the section 3 statuses and the section 4 table brought up to date."""
    pp = root / "book" / "PLAN.md"
    if not pp.is_file():
        return None
    text = pp.read_text()
    rows = plan_rows(text)
    actual = section_status(root)
    lines = text.split("\n")
    for i, _, lab, status in rows:
        want = actual.get(lab)
        if want and want != status:
            head, _, _ = lines[i].rstrip().rstrip("|").rpartition("|")
            lines[i] = f"{head}| {want} |"
    text = "\n".join(lines)
    if PLAN_BEGIN in text and PLAN_END in text:
        a = text.index(PLAN_BEGIN) + len(PLAN_BEGIN)
        b = text.index(PLAN_END)
        text = text[:a] + "\n" + plan_counts(rows, actual) + "\n" + text[b:]
    return text


def check_plan(root: Path, rep: Report) -> None:
    pp = root / "book" / "PLAN.md"
    if not pp.is_file():
        return
    planned = {lab for _, _, lab, _ in plan_rows(pp.read_text())}
    for lab in sorted(set(section_status(root)) - planned, key=label_key):
        rep.err("book/PLAN.md", f"section {lab} has a file but no row in section 3")
    want = plan_updated(root)
    if want is not None and want != pp.read_text():
        drift = []
        actual = section_status(root)
        for _, _, lab, status in plan_rows(pp.read_text()):
            if lab in actual and actual[lab] != status:
                drift.append(f"{lab} (PLAN {status}, section {actual[lab]})")
        rep.err(
            "book/PLAN.md",
            "section statuses or counts differ from the section headers"
            + (": " + ", ".join(drift) if drift else "")
            + "; run scripts/book_build.py --write-plan",
        )


def run_check(
    root: Path, release: bool = False, ceiling_base: str | None = None
) -> tuple[Report, dict]:
    rep = Report()
    reg_path = root / "testdata/derivations/registry.json"
    registry = json.loads(reg_path.read_text()) if reg_path.is_file() else {}
    if not registry:
        rep.err("registry", f"{reg_path} not found")
    ctx = {
        "ids": set(),
        "unverified": [],
        "boxes": 0,
        "covered": set(),
        "status": {},
        "registry": registry,
        "headers": {},
        "page_key": numbering(root).page_key,
    }

    sections = section_files(root)
    if not sections:
        rep.err("book/src", "no section files found")
    for p in sections + appendix_files(root):
        check_section_header(root, p, rep, ctx)
    for p in all_pages(root):
        check_page(root, p, rep, ctx, release)

    summary = book_src(root) / "SUMMARY.md"
    if not summary.is_file() or summary.read_text() != build_summary(root):
        rep.err(
            "book/src/SUMMARY.md",
            "missing or stale; run scripts/book_build.py --write-summary",
        )

    check_chapter_titles(root, rep)
    check_numbering(root, rep)
    check_appendices(root, rep)
    check_theory_index(root, rep)
    check_book_links(root, rep)
    check_plan(root, rep)

    uncovered = sorted(set(registry.get("methods", {})) - ctx["covered"])
    if uncovered:
        msg = f"{len(uncovered)} registry methods covered by no section: {', '.join(uncovered)}"
        (rep.err if release else rep.warn)("registry", msg)

    count = len(ctx["unverified"])
    cfile = root / "book/unverified-ceiling.txt"
    ceiling = (
        int(cfile.read_text().strip())
        if cfile.is_file() and cfile.read_text().strip().isdigit()
        else None
    )
    if ceiling is None:
        (rep.err if release else rep.warn)(
            "book/unverified-ceiling.txt", "missing or not an integer"
        )
    elif count > ceiling:
        (rep.err if release else rep.warn)(
            "unverified", f"{count} unverified boxes exceed the ceiling {ceiling}"
        )
    if ceiling_base and ceiling is not None:
        base = git_show(root, ceiling_base, "book/unverified-ceiling.txt")
        if base and base.strip().isdigit() and ceiling > int(base.strip()):
            rep.err(
                "book/unverified-ceiling.txt",
                f"ceiling raised from {base.strip()} to {ceiling}; it may only go down",
            )

    rep.notes.insert(
        0,
        f"{len(sections)} sections, {ctx['boxes']} boxes ({count} unverified), statuses {ctx['status']}",
    )
    return rep, ctx


# ----------------------------------------------------------------- preprocess
def rewrite_math(text: str) -> str:
    """$..$ and $$..$$ -> MathJax \\( \\) / \\[ \\] safe for the Markdown parser."""

    def protect(m: str, inline: bool) -> str:
        m = m.replace("\\|", "\\Vert ").replace("\\\\", "\x00")
        if inline:
            m = m.replace("|", "\\vert ")
        m = m.replace("\\", "\\\\").replace("\x00", "\\\\\\\\")
        return (
            m.replace("_", "\\_")
            .replace("*", "\\*")
            .replace("<", "\\lt ")
            .replace(">", "\\gt ")
        )

    def do_line_chunk(chunk: str) -> str:
        chunk = re.sub(
            r"\$\$(.+?)\$\$",
            lambda m: "\\\\[" + protect(m.group(1), False) + "\\\\]",
            chunk,
            flags=re.S,
        )
        return re.sub(
            r"(?<![\\$])\$(?=\S)(.+?)(?<=\S)\$(?![\d$])",
            lambda m: "\\\\(" + protect(m.group(1), True) + "\\\\)",
            chunk,
        )

    # Split into code (kept) and prose chunks: fenced blocks and inline code spans.
    parts = re.split(
        r"(^(?:```|~~~)[^\n]*\n.*?^(?:```|~~~)[^\n]*$|`[^`\n]+`)",
        text,
        flags=re.S | re.M,
    )
    for i in range(0, len(parts), 2):
        parts[i] = do_line_chunk(parts[i])
    return "".join(parts)


def expand_includes(root: Path, text: str) -> str:
    def sub(m: re.Match) -> str:
        parts = []
        for path, anchors in re.findall(
            r'([\w./\-]+\.md)#((?:"[^"]*"|[^\s,"]+)(?:\s*,\s*(?:"[^"]*"|[^\s,"]+))*)',
            m.group(1),
        ):
            if not (root / path).is_file():
                continue  # check_theory reports the missing file
            for a in re.findall(r'"([^"]*)"|([^\s,"]+)', anchors):
                body = section_body((root / path).read_text(), a[0] or a[1])
                parts.append(body or "")
        return "\n\n".join(parts)

    return INCLUDE_RE.sub(sub, text)


def commit_of(root: Path) -> str:
    r = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    return r.stdout.strip() or "unknown"


def build_tree(root: Path, ctx: dict, out: Path) -> None:
    src = out / "src"
    if src.exists():
        shutil.rmtree(src)
    stamp = f"\n\n---\n*Built from commit {commit_of(root)}.*\n"
    nb = numbering(root)
    # mdBook copies the first page to index.html at the root, where its relative
    # links would point outside the book: that page gets plain numbers.
    first = book_pages(root)[0][0] if book_pages(root) else None
    for p in all_pages(root):
        page = p.relative_to(book_src(root))
        dest = src / page
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = number_page(p.read_text(), page, nb, link=p != first)
        dest.write_text(rewrite_math(expand_includes(root, text)) + stamp)
    (src / "SUMMARY.md").write_text(build_summary(root))
    # Figures (book/src/figures/<NN-slug>/: the generating script and its SVG) are
    # copied verbatim; mdBook serves them next to the preprocessed pages.
    figures = book_src(root) / "figures"
    if figures.is_dir():
        shutil.copytree(figures, src / "figures", dirs_exist_ok=True)


def concat(root: Path, ctx: dict) -> str:
    parts = []
    nb = numbering(root)
    src = book_src(root)
    pages = [
        p
        for p in sorted(src.glob("*.md"))
        if p.name != "SUMMARY.md" and not p.name.startswith("appendix-")
    ]
    pages += section_files(root) + appendix_files(root)
    for p in pages:
        parts.append(number_page(p.read_text(), p.relative_to(src), nb, link=False))
    text = expand_includes(root, "\n\n".join(parts))
    # Pages link figures as ../figures/<chapter>/<name>.svg, relative to the page.
    # The concatenation has no page directory: pandoc resolves paths against its
    # resource path, so name them from book/src (pass --resource-path=.:book/src).
    return text.replace("](../figures/", "](figures/")


# ------------------------------------------------------------------------ cli
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--check", action="store_true")
    ap.add_argument(
        "--release",
        action="store_true",
        help="strict: ceiling, pending-merge and registry coverage are errors",
    )
    ap.add_argument(
        "--ceiling-base", help="git ref; the ceiling may not exceed its value there"
    )
    ap.add_argument("--write-summary", action="store_true")
    ap.add_argument(
        "--write-appendices",
        action="store_true",
        help="regenerate appendices A, B and C",
    )
    ap.add_argument(
        "--write-theory-index",
        action="store_true",
        help="regenerate crates/*/theory.md, the per-crate indexes into the book",
    )
    ap.add_argument(
        "--write-plan",
        action="store_true",
        help="sync the section statuses and counts of book/PLAN.md with the section headers",
    )
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--concat", type=Path)
    a = ap.parse_args(argv)
    root = a.root.resolve()

    if a.write_summary:
        (book_src(root) / "SUMMARY.md").write_text(build_summary(root))
        print("wrote book/src/SUMMARY.md")
        if not (
            a.check
            or a.build
            or a.concat
            or a.write_appendices
            or a.write_plan
            or a.write_theory_index
        ):
            return 0

    if a.write_appendices:
        for name in write_appendices(root):
            print("wrote", name)
    if a.write_theory_index:
        for name in write_theory_index(root):
            print("wrote", name)
    if a.write_plan:
        new = plan_updated(root)
        if new is not None:
            (root / "book" / "PLAN.md").write_text(new)
            print("wrote book/PLAN.md")
    if (a.write_appendices or a.write_plan or a.write_theory_index) and not (
        a.check or a.build or a.concat or a.write_summary
    ):
        return 0

    rep, ctx = run_check(root, a.release, a.ceiling_base)
    for n in rep.notes:
        print("note:", n)
    for w in rep.warnings:
        print("warning:", w)
    for e in rep.errors:
        print("error:", e)
    if rep.errors:
        print(f"RESULT: FAIL ({len(rep.errors)} errors)")
        return 1
    print("RESULT: ok")

    if a.concat:
        a.concat.write_text(concat(root, ctx))
        print(f"wrote {a.concat}")
    if a.build:
        out = root / "book" / "out"
        build_tree(root, ctx, out)
        if shutil.which("mdbook") is None:
            print("error: mdbook not on PATH")
            return 1
        return subprocess.call(["mdbook", "build", str(root / "book")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
