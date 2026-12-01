"""Whole-story premises: import the owner's drafts, write the review file, read edits back.

  python -m scripts.premises from-draft <premises_draft.jsonl> data
      -> data/premises.jsonl and data/reports/premises_review.md
  python -m scripts.premises apply-review data
      -> re-reads data/reports/premises_review.md into data/premises.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from scripts.extract import Story
from scripts.prompts import round_words
from scripts.spelling import americanize, load_map

_LENGTH_SENTENCE = re.compile(r"\s*About [\d,]+ words\.\s*$")
CONTRACTION = re.compile(
    r"\b(\w+n't|\w+'(re|ve|ll|d|m)|(it|he|she|that|there|what|who|where|here|let)'s)\b", re.IGNORECASE)
_HEADING = re.compile(r"^## (\d+)\. ")


def strip_length_sentence(premise: str) -> str:
    return _LENGTH_SENTENCE.sub("", premise).strip()


def match_drafts(drafts: list[dict], stories: list[Story]) -> tuple[list[dict], list[str]]:
    """Match drafts to stories by title (after American spelling).

    Returns premise rows in story order, and notes on every word-count or
    length-hint difference between the draft and this extraction.
    """
    mapping, protected = load_map()
    by_title = {s.title: s for s in stories}
    rows, notes, missing = {}, [], []
    for d in drafts:
        title = americanize(d["title"], mapping, protected)[0]
        s = by_title.get(title)
        if s is None:
            missing.append(d["title"])
            continue
        rows[s.id] = {"id": s.id, "title": s.title, "premise": strip_length_sentence(d["premise"])}
        if d.get("n") != s.id:
            notes.append(f"{s.id} {s.title}: draft number n={d.get('n')} differs from story id {s.id}")
        if d["words"] != s.words:
            notes.append(f"{s.id} {s.title}: draft says {d['words']} words, extraction counts {s.words}")
        if d["length_hint"] != round_words(s.words):
            notes.append(f"{s.id} {s.title}: draft hint {d['length_hint']}, "
                         f"prompt will say {round_words(s.words)}")
    if missing:
        raise ValueError(f"drafts with no matching story: {missing}")
    absent = [s.title for s in stories if s.id not in rows]
    if absent:
        raise ValueError(f"stories with no draft: {absent}")
    return [rows[i] for i in sorted(rows)], notes


def validate_premises(rows: list[dict], expected: int) -> list[str]:
    problems = []
    if len(rows) != expected:
        problems.append(f"expected {expected} premises, found {len(rows)}")
    for r in rows:
        n = len(r["premise"].split())
        if not 15 <= n <= 90:
            problems.append(f"{r['id']} {r['title']}: {n} words (want 15-90)")
        if CONTRACTION.search(r["premise"]):
            problems.append(f"{r['id']} {r['title']}: contraction {CONTRACTION.search(r['premise']).group(0)!r}")
        if _LENGTH_SENTENCE.search(r["premise"]):
            problems.append(f"{r['id']} {r['title']}: has its own length sentence; the prompt adds it")
    return problems


def render_review(rows: list[dict], stories: list[Story]) -> str:
    words = {s.id: s.words for s in stories}
    out = [
        "# Runyon premises: owner review",
        "",
        "Edit the premise text under each heading. Keep the `## N. Title` headings and the",
        "`<!-- -->` notes as they are. Line breaks inside a premise are fine. Each premise should",
        "set up the story and its main characters (with their nicknames) but NOT give away the",
        "twist, in plain modern English with no contractions, 15-90 words. The length sentence is",
        "added by the prompt, so leave it out.",
        "",
        "When you are done, I run `python -m scripts.premises apply-review data`.",
        "",
    ]
    for r in rows:
        w = words[r["id"]]
        out += [f"## {r['id']}. {r['title']}",
                f"<!-- {w:,} words; the prompt will say \"about {round_words(w):,} words\" -->",
                "", r["premise"], ""]
    return "\n".join(out)


def read_review(markdown: str) -> dict[int, str]:
    premises: dict[int, list[str]] = {}
    current = None
    for line in markdown.splitlines():
        m = _HEADING.match(line)
        if m:
            current = int(m.group(1))
            premises[current] = []
        elif current is not None and not line.lstrip().startswith("<!--"):
            premises[current].append(line.strip())
    return {k: " ".join(x for x in v if x) for k, v in premises.items()}


def _load_stories(data: Path) -> list[Story]:
    stories = []
    for line in (data / "stories.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        stories.append(Story(r["id"], r["title"], r["slug"], r["text"].split("\n\n")))
    return stories


def _write(rows: list[dict], stories: list[Story], data: Path) -> None:
    with open(data / "premises.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    review = data / "reports" / "premises_review.md"
    review.parent.mkdir(parents=True, exist_ok=True)
    review.write_text(render_review(rows, stories), encoding="utf-8")


def main(argv: list[str]) -> None:
    cmd = argv[0]
    data = Path(argv[-1])
    stories = _load_stories(data)
    if cmd == "from-draft":
        drafts = [json.loads(l) for l in Path(argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
        rows, notes = match_drafts(drafts, stories)
        for n in notes:
            print("note:", n)
    elif cmd == "apply-review":
        edited = read_review((data / "reports" / "premises_review.md").read_text(encoding="utf-8"))
        titles = {s.id: s.title for s in stories}
        rows = [{"id": i, "title": titles[i], "premise": edited[i]} for i in sorted(edited)]
    else:
        raise SystemExit(f"unknown command {cmd!r}")
    problems = validate_premises(rows, expected=len(stories))
    for p in problems:
        print("PROBLEM:", p)
    _write(rows, stories, data)
    print(f"{len(rows)} premises -> {data / 'premises.jsonl'}; review file -> "
          f"{data / 'reports' / 'premises_review.md'}")


if __name__ == "__main__":
    main(sys.argv[1:])
