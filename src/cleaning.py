"""Markdown cleaning for retrieval.

The cleaned text is what gets embedded.  The goal is to remove markup and
navigation noise while keeping the words a user would search for: prose,
option names, default values, and code/YAML examples.

What is stripped or normalised, and why:

* YAML front matter / HTML comments / badges
  - never contains answers, only page metadata.
* HTML tags (`<br>`, `<h2>`, `<script>`, ...) and HTML entities
  - the embedding model should see the rendered words, not markup.
* Markdown link syntax, image syntax, bare URLs, reference definitions
  - URLs are long, high-entropy tokens; they crowd out the actual sentence.
    For `[text](url)` we keep `text`; for an image we keep a short alt-text
    marker; for `<https://...>` autolinks we drop the whole thing.
* Admonition markers (`!!! note`, `??? tip "Title"`)
  - these are MkDocs/Material presentation syntax, not content.  They are
    converted to a short plain-text label (`Note: Title`) and the body is kept.
* Heading hashes / anchor syntax (`## Configuration {: #configuration }`)
  - the heading text is valuable; the markup is not.
* Blockquote markers, emphasis markers, inline-code backticks, table padding
  - visual syntax only.  Underscores inside identifiers (`site_name`) are kept.
* Excess whitespace and repeated blank lines.

Code fences are deliberately **not** removed: YAML snippets and CLI commands
are often the exact answer ("how do I set copyright?").  We only remove the
fence lines themselves.  URLs inside code fences are kept because they can be
real configuration values (for example `repo_url`).
"""

from __future__ import annotations

import html
import re

_FRONT_MATTER = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.S)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_FENCE = re.compile(r"^\s*(```+|~~~+)(.*)$")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_HEADING_ANCHOR = re.compile(r"\s*\{:\s*#[-\w]+\s*\}\s*$")
_ADMONITION = re.compile(
    r"^(?P<indent>\s*)(?P<kind>!!!|\?\?\?\+?)\s*(?P<type>[\w-]+)?"
    r"\s*(?:\"(?P<title>[^\"]*)\")?\s*$"
)
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\((?:[^()]|\([^)]*\))*\)")
_REF_LINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_SHORTCUT_REF = re.compile(r"\[([^\]\n]+)\](?![\(\[])")
_LINK_DEF = re.compile(r"^\s*\[[^\]]+\]:\s*\S+.*$", re.M)
_AUTOLINK = re.compile(r"<https?://[^>\s]+>")
_URL = re.compile(r"https?://[^\s)>\]\"']+")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_BADGE = re.compile(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)")
_EMPHASIS_STRONG = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_EMPHASIS_EM = re.compile(r"(?<![\w*])([*_])(?=\S)([^*_\n]+?)(?<=\S)\1(?![\w*])")
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_TRAILING_ATTR = re.compile(r"\s*\{:[^}]*\}\s*$")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_BLANK = re.compile(r"\n{3,}")


def _clean_inline(line: str) -> str:
    """Clean one non-code line."""
    # Protect inline code first: URLs/links/emphasis inside backticks are code.
    codes: list[str] = []

    def _stash(match: re.Match) -> str:
        codes.append(match.group(1))
        return f"\x00CODE{len(codes) - 1}\x00"

    line = _INLINE_CODE.sub(_stash, line)
    line = _BADGE.sub("", line)
    line = _IMAGE.sub(lambda m: f"[image: {m.group(1)}]" if m.group(1).strip() else "", line)
    line = _LINK.sub(r"\1", line)
    line = _REF_LINK.sub(r"\1", line)
    line = _SHORTCUT_REF.sub(r"\1", line)
    line = _AUTOLINK.sub("", line)
    line = _HTML_TAG.sub("", line)
    line = _URL.sub("", line)
    line = re.sub(r"\(\s*\)", "", line)  # empty link target left behind
    line = _EMPHASIS_STRONG.sub(r"\2", line)
    line = _EMPHASIS_EM.sub(r"\2", line)
    line = _TRAILING_ATTR.sub("", line)
    line = re.sub(r"^\s*>\s?", "", line)  # one level of blockquote
    line = _MULTI_SPACE.sub(" ", line).strip()
    line = re.sub(r"\x00CODE(\d+)\x00", lambda m: codes[int(m.group(1))], line)
    return line


def clean_markdown(text: str) -> str:
    """Return a plain-text version of a Markdown chunk, ready for embedding."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _FRONT_MATTER.sub("", text)
    text = _HTML_COMMENT.sub("", text)
    text = html.unescape(text)
    text = _LINK_DEF.sub("", text)

    out: list[str] = []
    fence: str | None = None
    for raw in text.split("\n"):
        fence_match = _FENCE.match(raw)
        if fence_match:
            marker = fence_match.group(1)[:3]
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            # never emit the fence line itself
            continue

        if fence is not None:
            # Code stays byte-for-byte apart from trailing whitespace.
            out.append(raw.rstrip())
            continue

        line = raw.rstrip()
        if not line.strip():
            out.append("")
            continue

        admonition = _ADMONITION.match(line)
        if admonition:
            label = (admonition.group("type") or "note").capitalize()
            title = (admonition.group("title") or "").strip()
            out.append(f"{label}: {title}" if title else f"{label}:")
            continue

        heading = _HEADING.match(line)
        if heading:
            title = _HEADING_ANCHOR.sub("", heading.group(2)).strip()
            out.append(title)
            continue

        out.append(_clean_inline(line))

    cleaned = "\n".join(out)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = _MULTI_BLANK.sub("\n\n", cleaned)
    return cleaned.strip()


def cleaning_example(raw: str) -> tuple[str, str]:
    """Small helper used in the write-up / tests."""
    return raw, clean_markdown(raw)


if __name__ == "__main__":  # tiny smoke test
    demo = '''---
title: Demo
---
## Copyright {: #copyright }

Set the **copyright** information, see [the docs](https://example.com/a/b).
<!-- hidden -->
!!! note "Heads up"
    <b>Bold</b> text with `code` and ![shot](../img/a.png).
```yaml
copyright: Copyright &copy; 2026
```
'''
    print(clean_markdown(demo))
