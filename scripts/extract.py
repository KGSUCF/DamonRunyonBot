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
        s.paragraphs = normalize_quotes(apply_errata(s.title, s.paragraphs))
    return stories


# Words that start with an apostrophe (a dropped first letter) and must stay
# apostrophes: 'em, 'phone, and the nicknames 'Lasses (Molasses), 'Mely (Amelia).
_ELISIONS = re.compile(
    r"'(em|er|til|cause|twas|tis|round|bout|nuff|phone|plane|cello|twenties|lasses|mely)\b",
    re.IGNORECASE)
_CLOSE_AFTER = set(".,!?;:-—")
_SENTENCE_PUNCT = set(".,!?;:")
_INNER = "\x01"  # stands in for the source's inner double quotes while converting

# Typos in this edition's quoting, fixed before conversion. Each `old` must
# occur exactly once in its story, or extraction stops.
ERRATA: list[tuple[str, str, str]] = [
    ("Too Much Pep", "for Don Pep'.'", "for Don Pep.'"),
    ("Baseball Hattie", "very calm.' 'But just", "very calm. 'But just"),
    ("Cemetery Bait", "or anyway' she says", "or anyway,' she says"),
    ("All Horse Players Die Broke", "he says, I do not expect", "he says, 'I do not expect"),
    ("All Horse Players Die Broke", "'Dutch,' 'Willie says", "'Dutch,' Willie says"),
    # one quote mark stands for both the opening quote and the elision of 'Mely
    ("Breach of Promise", "he says. 'Mely,' he says", "he says. ''Mely,' he says"),
    # stray opening quotes where a speech simply continues after a full stop
    ("The Old Doll's House", "yonder door. 'Ah, yes,' she says", "yonder door. Ah, yes,' she says"),
    ("A Nice Price", "in the race. 'But,' Sam says", "in the race. But,' Sam says"),
    ("The Big Umbrella","He says,' Jonas says, 'that she", "'He says,' Jonas says, 'that she"),
]


def apply_errata(title: str, paragraphs: list[str]) -> list[str]:
    paras = list(paragraphs)
    for story, old, new in ERRATA:
        if story != title:
            continue
        hits = [i for i, p in enumerate(paras) if old in p]
        if len(hits) != 1 or paras[hits[0]].count(old) != 1:
            raise ValueError(f"erratum for {title!r} must match exactly once: {old!r}")
        paras[hits[0]] = paras[hits[0]].replace(old, new)
    return paras


def _is_title(span: str) -> bool:
    """A short run of capitalized words, like a song title or a full name."""
    words = span.split()
    return 1 <= len(words) <= 5 and all(w[0].isupper() for w in words)


def _convert_paragraph(para: str) -> tuple[str, int]:
    """Convert single-quote dialogue marks to '"'. Returns (text, marks converted).

    Two kinds of quotation are tracked: dialogue (opened at the start of a
    paragraph or after punctuation, as in: he says, 'Hello') and inline (a word
    or title quoted mid-sentence, opened right after a word: says 'Mamma' when).
    """
    chars = list(para)
    state: str | None = None  # None, "dialogue" or "inline"
    outer: str | None = None  # state to return to when an inline quote closes
    opened_at = -1
    converted = 0
    n = len(para)
    for i, ch in enumerate(para):
        if ch != "'":
            continue
        prev = para[i - 1] if i else " "
        before_prev = para[i - 2] if i > 1 else " "
        nxt = para[i + 1] if i + 1 < n else " "
        if prev.isalnum() and nxt.isalnum():
            continue  # o'clock, Hymie's
        if _ELISIONS.match(para, i) and prev not in _SENTENCE_PUNCT:
            continue  # 'em, 'phone, 'Lasses
        opening_ctx = i == 0 or prev.isspace() or prev in "(—-"
        if opening_ctx and (nxt.isalnum() or nxt in ".—-'" + _INNER):
            inline = prev == " " and before_prev.isalnum()
            outer, state = (state, "inline") if inline else (None, "dialogue")
            opened_at = i
        elif state == "inline" and not prev.isspace() and not nxt.isalnum():
            state = outer
        elif state == "dialogue" and prev.isalnum() and not nxt.isalnum() and _is_title(para[opened_at + 1:i]):
            state = None  # a quoted title or name: 'Stacker Lee' being a ditty
        elif (prev in _CLOSE_AFTER or prev == _INNER) and not nxt.isalnum():
            state = None
        elif prev.isalpha() and state == "dialogue" and (
                i + 1 == n or nxt in ".,!?;:—-" or para[i + 1:i + 3] == " ("):
            state = None
        else:
            continue  # apostrophe: goin', the boys' hats
        chars[i] = '"'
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


def americanize_stories(stories: list[Story]) -> list[tuple[int, str, str, str]]:
    """Convert titles and text to American spelling in place.

    Returns one (story id, title, old, new) row per change, for the review report.
    """
    from collections import Counter

    from scripts.spelling import americanize, load_map

    mapping, protected = load_map()
    rows = []
    for s in stories:
        s.title, title_changes = americanize(s.title, mapping, protected)
        s.slug = slugify(s.title)
        changes = list(title_changes)
        new_paras = []
        for p in s.paragraphs:
            p2, ch = americanize(p, mapping, protected)
            new_paras.append(p2)
            changes += ch
        s.paragraphs = new_paras
        rows += [(s.id, s.title, old, new) for old, new in changes]
    return rows


def write_spelling_report(rows: list[tuple[int, str, str, str]], path: Path) -> None:
    from collections import Counter

    path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(rows)
    with open(path, "w", encoding="utf-8") as f:
        f.write("story_id\ttitle\told\tnew\tcount\n")
        for (sid, title, old, new), c in sorted(counts.items()):
            f.write(f"{sid}\t{title}\t{old}\t{new}\t{c}\n")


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
    changes = americanize_stories(stories)
    write_spelling_report(changes, out_dir / "reports" / "spelling_changes.tsv")
    write_outputs(stories, out_dir)
    print(f"spelling: {len(changes)} changes -> {out_dir / 'reports' / 'spelling_changes.tsv'}")
    for s in stories:
        print(f"{s.id:2d}  {s.words:5d}  {s.title}")
    print(f"{len(stories)} stories, {sum(s.words for s in stories):,} words")


if __name__ == "__main__":
    main(sys.argv[1:])
