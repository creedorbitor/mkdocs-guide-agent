"""Heading-aware chunking for the MkDocs user guide.

Method
------
MkDocs' user guide is already organised the way users ask questions: one
heading per task or configuration option (``### copyright``, ``### nav``,
``## Writing your docs``).  We therefore split at Markdown headings rather
than at a fixed character count:

* every heading of level >= 2 starts a new chunk;
* the chunk runs until the next heading of *any* level, so a parent H2 intro
  is not duplicated inside its H3 children;
* each chunk is prefixed with its heading breadcrumb
  (``Page title > H2 > H3``) so a small ``### copyright`` section is still
  intelligible on its own;
* sections longer than ``MAX_CHUNK_CHARS`` are split at paragraph/line
  boundaries with a small overlap;
* the intro before the first H2 becomes its own chunk;
* the page H1 is used as the page title, not embedded as body text.

Why: retrieval questions are short and task-shaped ("how do I add a page to
the navigation?").  A section is the smallest unit that contains a complete
answer plus its YAML example, and the breadcrumb restores the context that
the raw heading alone ("copyright") would lack.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from .cleaning import clean_markdown
from .config import (
    CHUNK_OVERLAP_CHARS,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    USER_GUIDE_DIR,
)

_FENCE = re.compile(r"^\s*(```+|~~~+)")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_ANCHOR = re.compile(r"\s*\{:\s*#[-\w]+\s*\}\s*$")


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)

    def chroma_metadata(self) -> dict:
        # Chroma metadata values must be str/int/float/bool/None.
        return {k: v for k, v in self.metadata.items() if isinstance(v, (str, int, float, bool))}


@dataclass
class _Heading:
    line: int
    level: int
    title: str


def _headings(lines: list[str]) -> list[_Heading]:
    """Find ATX headings, ignoring anything inside a fenced code block."""
    found: list[_Heading] = []
    fence: str | None = None
    for i, line in enumerate(lines):
        m = _FENCE.match(line)
        if m:
            marker = m.group(1)[:3]
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            continue
        if fence is not None:
            continue
        h = _HEADING.match(line)
        if h:
            title = _ANCHOR.sub("", h.group(2)).strip()
            if title:
                found.append(_Heading(i, len(h.group(1)), title))
    return found


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split on paragraph/line/word boundaries, with a character overlap."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        hard_end = min(start + max_chars, n)
        end = hard_end
        if hard_end < n:
            window_start = start + max(max_chars // 2, 1)
            for sep in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(sep, window_start, hard_end)
                if cut != -1:
                    end = cut + (1 if sep == ". " else 0)
                    break
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return parts


def _section_path(stack: list[_Heading], heading: _Heading, page_title: str) -> str:
    names = [page_title]
    for h in stack:
        if h.level > 1:
            names.append(h.title)
    names.append(heading.title)
    # Drop consecutive duplicates (an H2 followed by an identically named H3).
    deduped: list[str] = []
    for name in names:
        if not deduped or deduped[-1] != name:
            deduped.append(name)
    return " > ".join(deduped)


def _make_chunk(
    source: str,
    page_title: str,
    breadcrumb: str,
    body_raw: str,
    index: int,
    level: int,
) -> list[Chunk]:
    cleaned = clean_markdown(body_raw)
    if not cleaned:
        return []
    has_code = "```" in body_raw or bool(re.search(r"^( {4}|\t)\S", body_raw, re.M))
    pieces = _split_long(cleaned, MAX_CHUNK_CHARS, CHUNK_OVERLAP_CHARS)
    pieces = [p for p in pieces if len(p) >= MIN_CHUNK_CHARS] or ([cleaned] if cleaned else [])
    chunks: list[Chunk] = []
    for part_no, piece in enumerate(pieces, 1):
        suffix = f" (part {part_no}/{len(pieces)})" if len(pieces) > 1 else ""
        text = f"{breadcrumb}{suffix}\n\n{piece}"
        digest = hashlib.sha1(f"{source}|{breadcrumb}|{part_no}|{piece[:80]}".encode()).hexdigest()[:16]
        metadata = {
            "source": source,
            "page_title": page_title,
            "breadcrumb": breadcrumb,
            "section": breadcrumb.split(" > ")[-1],
            "heading_level": level,
            "part": part_no,
            "n_parts": len(pieces),
            "n_chars": len(text),
            "n_words": len(text.split()),
            "has_code": has_code,
            "chunk_index": index,
            "chunk_id": digest,
        }
        chunks.append(Chunk(id=digest, text=text, metadata=metadata))
    return chunks


def chunk_file(path: Path, source: str | None = None) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    lines = raw.split("\n")
    source = source or path.name
    headings = _headings(lines)

    page_title = path.stem.replace("-", " ").title()
    h1s = [h for h in headings if h.level == 1]
    if h1s:
        page_title = h1s[0].title

    chunks: list[Chunk] = []
    first_section_line = headings[0].line if headings else len(lines)

    # Intro before the first heading (usually the H1 and a sentence or two).
    intro_lines = lines[:first_section_line]
    if h1s and h1s[0].line < len(lines):
        intro_lines = lines[h1s[0].line + 1 : first_section_line]
    intro = _make_chunk(
        source, page_title, f"{page_title} > Introduction", "\n".join(intro_lines), 0, 1
    )
    chunks.extend(intro)

    stack: list[_Heading] = []
    for i, h in enumerate(headings):
        while stack and stack[-1].level >= h.level:
            stack.pop()
        end = headings[i + 1].line if i + 1 < len(headings) else len(lines)
        if h.level == 1:
            stack.append(h)
            continue
        breadcrumb = _section_path(stack, h, page_title)
        body = "\n".join(lines[h.line + 1 : end])
        chunks.extend(_make_chunk(source, page_title, breadcrumb, body, len(chunks), h.level))
        stack.append(h)
    return chunks


def load_chunks(docs_dir: Path = USER_GUIDE_DIR) -> list[Chunk]:
    files = sorted(docs_dir.glob("*.md"))
    chunks: list[Chunk] = []
    for path in files:
        chunks.extend(chunk_file(path, source=f"docs/user-guide/{path.name}"))
    # Deterministic ordering is useful for chunk ids and diffs.
    return chunks


def chunk_stats(chunks: list[Chunk]) -> dict:
    lengths = [c.metadata["n_chars"] for c in chunks]
    return {
        "n_chunks": len(chunks),
        "n_pages": len({c.metadata["source"] for c in chunks}),
        "avg_chars": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "min_chars": min(lengths) if lengths else 0,
        "max_chars": max(lengths) if lengths else 0,
        "median_chars": sorted(lengths)[len(lengths) // 2] if lengths else 0,
        "with_code": sum(bool(c.metadata["has_code"]) for c in chunks),
    }
