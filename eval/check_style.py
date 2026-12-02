"""Automatic checks for generated stories against the owner's "not Runyon" tells.

  python -m eval.check_style <dir of .md stories> --corpus data/stories.jsonl --hint 3500
      writes <dir>/scores.csv and prints a pass/fail summary
  python -m eval.check_style --make-baseline --corpus data/stories.jsonl
      writes eval/baseline.json (the real stories' present-tense share)

The read-through tells (bystander narrator, mock-formal politeness, ironic twist,
overall believability) are scored by hand with eval/rubric.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from functools import lru_cache
from pathlib import Path

from scripts.premises import CONTRACTION

PRESENT = {"am", "is", "are", "says", "has", "does", "goes", "comes", "sees", "gets", "takes", "knows",
           "thinks", "wishes", "figures", "tells", "asks", "looks", "walks", "hears", "finds"}
PAST = {"was", "were", "said", "had", "did", "went", "came", "saw", "got", "took", "knew", "thought",
        "wished", "figured", "told", "asked", "looked", "walked", "heard", "found"}

# Post-1940s words a Runyon narrator would never use. A test asserts that none of
# these appear anywhere in the corpus. (Runyon himself uses okay, cool, chill,
# totally, no way and dude, as in Dave the Dude, so those are not on the list.)
MODERN_SLANG = ["ok", "awesome", "vibe", "vibes", "literally", "yeah", "gonna", "wanna", "gotta",
                "hey guys", "cool it"]

# Runyon's recurring stock phrases: overlap on these alone is style, not copying.
STOCK_PHRASES = ["more than somewhat", "a guy by the name of", "a doll by the name of",
                 "a character by the name of", "a party by the name of", "in fact", "of course",
                 "no little", "and all this and that", "ever-loving wife", "it is a matter of record",
                 "from around and about", "as follows"]

LONG_N, SHORT_N = 12, 8


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def count_contractions(text: str) -> int:
    return len(CONTRACTION.findall(text))


def _narration(text: str) -> str:
    """Text outside double quotes, per paragraph (an unclosed quote runs to the paragraph end)."""
    return "\n".join(re.sub(r'"[^"]*("|$)', " ", p) for p in text.split("\n"))


def narration_tense(text: str) -> dict:
    words = _words(_narration(text))
    present = sum(w in PRESENT for w in words)
    past = sum(w in PAST for w in words)
    share = present / (present + past) if present + past else 0.0
    return {"present": present, "past": past, "present_share": share}


def modern_slang_hits(text: str) -> list[str]:
    low = text.lower()
    hits = []
    for s in MODERN_SLANG:
        hits += [s] * len(re.findall(rf"(?<![\w']){re.escape(s)}(?![\w'])", low))
    return sorted(hits)


@lru_cache(maxsize=4)
def _corpus_ngrams(corpus_text: str, n: int) -> frozenset:
    w = _words(corpus_text)
    return frozenset(tuple(w[i:i + n]) for i in range(len(w) - n + 1))


def copy_report(text: str, corpus_text: str, long_n: int = LONG_N, short_n: int = SHORT_N,
                allow: list[str] = STOCK_PHRASES) -> dict:
    """Runs of long_n+ words shared with the corpus, and the share of short_n-grams shared."""
    w = _words(text)
    long_set = _corpus_ngrams(corpus_text, long_n)
    covered = [False] * len(w)
    for i in range(len(w) - long_n + 1):
        if tuple(w[i:i + long_n]) in long_set:
            for j in range(i, i + long_n):
                covered[j] = True
    runs, start = [], None
    for i, c in enumerate(covered + [False]):
        if c and start is None:
            start = i
        elif not c and start is not None:
            runs.append(" ".join(w[start:i]))
            start = None
    short_set = _corpus_ngrams(corpus_text, short_n)
    grams = [" ".join(w[i:i + short_n]) for i in range(len(w) - short_n + 1)]
    grams = [g for g in grams if not any(a in g for a in allow)]
    shared = sum(tuple(g.split()) in short_set for g in grams)
    return {"long_runs": runs, "short_overlap": shared / len(grams) if grams else 0.0}


_NICK = [re.compile(r"\b[A-Z][a-z]+ the [A-Z][a-z]+\b"),                  # Harry the Horse
         re.compile(r"\b([A-Z][a-z]+)-\1\b"),                               # Nicely-Nicely
         re.compile(r"\b(?:Big|Little|Good Time|Dancing|Handsome|Hot Horse|Sorrowful|Feet|Rusty|"
                    r"Spanish|Gentleman|Society|Dream Street|Regret|Asleep) [A-Z][a-z]+\b")]


def nickname_count(text: str) -> int:
    found = set()
    for pat in _NICK:
        found |= {m.group(0) for m in pat.finditer(text)}
    return len(found)


def clean_output(text: str) -> tuple[str, list[str]]:
    notes = []
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if stripped != text:
        notes.append("removed <think> block")
    lines = stripped.strip().split("\n")
    first = lines[0].strip()
    if len(lines) > 1 and (first.startswith("#") or (len(first.split()) <= 8 and first[-1:] not in '.!?"')):
        notes.append(f"removed title line: {first[:60]}")
        lines = lines[1:]
    return "\n".join(lines).strip(), notes


_STRAIGHT = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def score_story(text: str, hint_words: int, corpus_text: str, baseline_present_share: float) -> dict:
    # Base models often write curly quotes; the checks below look for straight ones.
    body, notes = clean_output(text.translate(_STRAIGHT))
    words = len(body.split())
    tense = narration_tense(body)
    copy = copy_report(body, corpus_text)
    contractions = count_contractions(body)
    ratio = words / hint_words if hint_words else 0.0
    return {
        "words": words, "length_ratio": round(ratio, 2), "contractions": contractions,
        "present_share": round(tense["present_share"], 3), "slang": " ".join(modern_slang_hits(body)),
        "long_copied_runs": len(copy["long_runs"]), "short_overlap": round(copy["short_overlap"], 3),
        "nicknames": nickname_count(body), "notes": "; ".join(notes),
        "pass_contractions": contractions == 0,
        "pass_tense": abs(tense["present_share"] - baseline_present_share) <= 0.10,
        "pass_copying": not copy["long_runs"],
        "pass_length": 0.8 <= ratio <= 1.2,
        "pass_slang": not modern_slang_hits(body),
    }


def _corpus(path: Path) -> str:
    return "\n".join(json.loads(l)["text"] for l in path.read_text(encoding="utf-8").splitlines())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", type=Path)
    ap.add_argument("--corpus", type=Path, default=Path("data/stories.jsonl"))
    ap.add_argument("--hint", type=int, default=3500)
    ap.add_argument("--baseline", type=Path, default=Path("eval/baseline.json"))
    ap.add_argument("--make-baseline", action="store_true")
    a = ap.parse_args(argv)
    corpus = _corpus(a.corpus)
    if a.make_baseline:
        t = narration_tense(corpus)
        a.baseline.write_text(json.dumps({"present_share": round(t["present_share"], 3),
                                          "contractions": count_contractions(corpus)}, indent=2) + "\n")
        print(f"baseline -> {a.baseline}: present share {t['present_share']:.3f}")
        return
    base = json.loads(a.baseline.read_text())["present_share"]
    rows = []
    for f in sorted(a.dir.glob("*.md")):
        rows.append({"file": f.name, **score_story(f.read_text(encoding="utf-8"), a.hint, corpus, base)})
    with open(a.dir / "scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    marks = [k for k in rows[0] if k.startswith("pass_")]
    for m in marks:
        print(f"{m:18s} {sum(r[m] for r in rows)}/{len(rows)}")
    print(f"scores -> {a.dir / 'scores.csv'}")


if __name__ == "__main__":
    main()
