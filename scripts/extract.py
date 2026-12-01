"""Extract the 45 stories from the PG Australia Damon Runyon Omnibus HTML.

The source is Latin-1. Stories are <h3> headings followed by <p> (and the odd
<blockquote>) paragraphs; <h2> headings are section titles; the book ends at
<h2>THE END</h2>.

Usage: python -m scripts.extract "Damon Runyon Omnibus.html" data
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path


@dataclass
class Story:
    id: int
    title: str
    slug: str
    paragraphs: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(self.paragraphs)

    @property
    def words(self) -> int:
        return len(self.text.split())


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()


def slugify(title: str) -> str:
    t = title.lower().replace("'", "")
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-")


class _OmnibusParser(HTMLParser):
    BLOCKS = {"p", "blockquote", "h2", "h3"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, str]] = []  # (tag, text) in document order
        self._tag: str | None = None
        self._buf: list[str] = []
        self._skip = 0  # inside <script>/<style>

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in self.BLOCKS:
            self._flush()
            self._tag = tag
        elif tag == "br" and self._tag:
            self._buf.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip -= 1
        elif tag in self.BLOCKS and tag == self._tag:
            self._flush()

    def handle_data(self, data):
        if self._tag and not self._skip:
            self._buf.append(data)

    def _flush(self):
        if self._tag:
            text = _clean("".join(self._buf))
            if text:
                self.blocks.append((self._tag, text))
        self._tag, self._buf = None, []

    def close(self):
        super().close()
        self._flush()


def extract_stories(html: str) -> list[Story]:
    parser = _OmnibusParser()
    parser.feed(html)
    parser.close()

    stories: list[Story] = []
    for tag, text in parser.blocks:
        if tag == "h2":
            if text.upper() == "THE END":
                break
            continue  # section heading
        if tag == "h3":
            stories.append(Story(len(stories) + 1, text, slugify(text)))
        elif stories:  # p / blockquote inside a story; front matter is skipped
            stories[-1].paragraphs.append(text)
    for s in stories:
        s.paragraphs = normalize_quotes(s.paragraphs)
    return stories


# Elisions that start with an apostrophe and must stay apostrophes.
_ELISIONS = re.compile(r"'(em|til|cause|twas|tis|n'|round|bout|nuff)\b", re.IGNORECASE)
_CLOSE_AFTER = set(".,!?;:-—")


_INNER = "\x01"  # stands in for the source's inner double quotes while converting


def _convert_paragraph(para: str) -> tuple[str, int]:
    """Convert single-quote dialogue marks to '"'. Returns (text, marks converted)."""
    chars = list(para)
    in_quote = False
    converted = 0
    n = len(para)
    for i, ch in enumerate(para):
        if ch != "'":
            continue
        prev = para[i - 1] if i else " "
        nxt = para[i + 1] if i + 1 < n else " "
        if prev.isalnum() and nxt.isalnum():
            continue  # o'clock, Hymie's
        if _ELISIONS.match(para, i) and prev not in _CLOSE_AFTER:
            continue  # 'em, 'til
        opening_ctx = i == 0 or prev.isspace() or prev in "(—-"
        if opening_ctx and (nxt.isalnum() or nxt in ".—-'" + _INNER):
            chars[i] = '"'
            in_quote = True
        elif (prev in _CLOSE_AFTER or prev == _INNER) and not nxt.isalnum():
            chars[i] = '"'
            in_quote = False
        elif prev.isalpha() and in_quote and (i + 1 == n or nxt in ".,!?;:—-"):
            chars[i] = '"'
            in_quote = False
        else:
            continue  # apostrophe: goin', the boys' hats
        converted += 1
    return "".join(chars), converted


def normalize_quotes(paragraphs: list[str]) -> list[str]:
    """Turn one story's British quoting into American quoting.

    British: 'dialogue' with "inner quotes". American: "dialogue" with 'inner'.
    A story that has no single-quote dialogue at all already uses double quotes
    (one story in this edition does), so its double quotes are left alone.
    """
    results = [_convert_paragraph(p.replace('"', _INNER)) for p in paragraphs]
    british = sum(c for _, c in results) > 0
    inner = "'" if british else '"'
    return [text.replace(_INNER, inner) for text, _ in results]


def write_outputs(stories: list[Story], out_dir: Path) -> None:
    story_dir = out_dir / "stories"
    story_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "stories.jsonl", "w", encoding="utf-8") as f:
        for s in stories:
            (story_dir / f"{s.id:02d}-{s.slug}.txt").write_text(s.text + "\n", encoding="utf-8")
            f.write(json.dumps({"id": s.id, "title": s.title, "slug": s.slug,
                                "text": s.text, "words": s.words}, ensure_ascii=False) + "\n")


def main(argv: list[str]) -> None:
    html_path, out_dir = Path(argv[0]), Path(argv[1])
    stories = extract_stories(html_path.read_text(encoding="latin-1"))
    write_outputs(stories, out_dir)
    for s in stories:
        print(f"{s.id:2d}  {s.words:5d}  {s.title}")
    print(f"{len(stories)} stories, {sum(s.words for s in stories):,} words")


if __name__ == "__main__":
    main(sys.argv[1:])
