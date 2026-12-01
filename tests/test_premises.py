import json
from pathlib import Path

import pytest

from scripts.extract import Story
from scripts.premises import (match_drafts, read_review, render_review, strip_length_sentence,
                              validate_premises)

DATA = Path(__file__).resolve().parents[1] / "data" / "premises.jsonl"
PREMISE = "A tout named Hot Horse Herbie meets a rich professor with a system for picking horses."


def story(i, title, words):
    return Story(i, title, title.lower().replace(" ", "-"), [" ".join(["w"] * words)])


def test_strip_length_sentence():
    assert strip_length_sentence(PREMISE + " About 5,300 words.") == PREMISE
    assert strip_length_sentence(PREMISE) == PREMISE


def test_match_by_title_after_american_spelling():
    stories = [story(1, "Sense of Humor", 3807), story(2, "Lillian", 5372)]
    drafts = [{"n": 18, "title": "Sense of Humour", "words": 3807, "length_hint": 3800,
               "premise": PREMISE + " About 3,800 words."},
              {"n": 19, "title": "Lillian", "words": 5370, "length_hint": 5400, "premise": PREMISE}]
    rows, notes = match_drafts(drafts, stories)
    assert rows == [{"id": 1, "title": "Sense of Humor", "premise": PREMISE},
                    {"id": 2, "title": "Lillian", "premise": PREMISE}]
    assert any("Lillian" in n and "5370" in n and "5372" in n for n in notes)
    # draft numbers 18/19 differ from these toy story ids 1/2, so they are flagged
    assert any("n=18" in n for n in notes)


def test_hint_mismatch_is_reported():
    stories = [story(1, "Tight Shoes", 6050)]
    drafts = [{"n": 1, "title": "Tight Shoes", "words": 6050, "length_hint": 6000, "premise": PREMISE}]
    _, notes = match_drafts(drafts, stories)
    assert any("Tight Shoes" in n and "6000" in n and "6100" in n for n in notes)


def test_unmatched_titles_raise():
    with pytest.raises(ValueError, match="Nowhere"):
        match_drafts([{"n": 1, "title": "Nowhere", "words": 1, "length_hint": 100, "premise": PREMISE}],
                     [story(1, "Lillian", 5372)])


def test_review_round_trip_keeps_edits():
    stories = [story(1, "Lillian", 5372), story(2, "Earthquake", 3534)]
    rows = [{"id": 1, "title": "Lillian", "premise": PREMISE},
            {"id": 2, "title": "Earthquake", "premise": "A detective tells how he caught a giant gunman."}]
    md = render_review(rows, stories)
    assert "about 5,400 words" in md and "## 2. Earthquake" in md
    edited = md.replace("caught a giant gunman.", "caught\na giant gunman abroad.")
    assert read_review(edited) == {1: PREMISE, 2: "A detective tells how he caught a giant gunman abroad."}


def test_validate_premises_flags_problems():
    rows = [{"id": 1, "title": "A", "premise": "Too short."},
            {"id": 2, "title": "B", "premise": PREMISE.replace("meets", "doesn't meet")},
            {"id": 3, "title": "C", "premise": PREMISE + " About 5,300 words."}]
    problems = validate_premises(rows, expected=3)
    assert any("1" in p and "words" in p for p in problems)
    assert any("2" in p and "contraction" in p for p in problems)
    assert any("3" in p and "length" in p for p in problems)


@pytest.mark.skipif(not DATA.exists(), reason="data/premises.jsonl not built")
def test_premises_file_valid():
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == list(range(1, 48))
    assert validate_premises(rows, expected=47) == []
