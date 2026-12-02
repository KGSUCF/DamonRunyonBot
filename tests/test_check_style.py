import json
from pathlib import Path

import pytest

from eval.check_style import (MODERN_SLANG, STOCK_PHRASES, clean_output, copy_report, count_contractions,
                              modern_slang_hits, narration_tense, nickname_count, score_story)

DATA = Path(__file__).resolve().parents[1] / "data" / "stories.jsonl"
CORPUS = ("One evening I am standing in front of Mindy's restaurant on Broadway thinking of "
          "practically nothing whatever when Harry the Horse comes along and says he wishes to speak with me.")


def test_count_contractions():
    assert count_contractions("I do not know. It's late.") == 1
    assert count_contractions("Hymie's ever-loving wife does not care.") == 0
    assert count_contractions("He won't go and they're gone and I'd say so.") == 3


def test_narration_tense_ignores_dialogue():
    t = narration_tense('"I was there and I said so," he says. I am standing by.')
    assert t["past"] == 0
    assert t["present"] >= 1  # "says"
    assert t["present_share"] == 1.0


def test_narration_tense_counts_past():
    t = narration_tense("He was there and he said so. She is happy.")
    assert t["past"] == 2 and t["present"] == 1


def test_modern_slang_hits():
    assert modern_slang_hits("Yeah, that is awesome, I am gonna go.") == ["awesome", "gonna", "yeah"]
    assert modern_slang_hits("Okay, says Dave the Dude.") == []  # Runyon's own words
    assert modern_slang_hits("A guy and a doll go to Mindy's.") == []


def test_copy_report_flags_long_runs_but_not_stock_phrases():
    copied = "Then " + " ".join(CORPUS.split()[:14]) + " today."
    rep = copy_report(copied, CORPUS)
    assert rep["long_runs"] and len(rep["long_runs"][0].split()) >= 12
    rep2 = copy_report("He is more than somewhat surprised by a guy by the name of Joe.", CORPUS)
    assert rep2["long_runs"] == []
    assert "more than somewhat" in STOCK_PHRASES


def test_nickname_count():
    text = "Harry the Horse and Dave the Dude meet Nicely-Nicely Jones and Big Jule and plain Robert."
    assert nickname_count(text) >= 3


def test_clean_output_strips_think_and_title():
    text, notes = clean_output("<think>x</think>\n# A Title\nBody text here.")
    assert text == "Body text here."
    assert len(notes) == 2
    assert clean_output("Body only.") == ("Body only.", [])


def test_score_story_length_marks():
    body = "I am standing in Mindy's. " * 540  # 2,700 words
    s = score_story(body, hint_words=3500, corpus_text=CORPUS, baseline_present_share=0.9)
    assert s["pass_length"] is False
    s2 = score_story("I am standing in Mindy's. " * 580, hint_words=3500, corpus_text=CORPUS,
                     baseline_present_share=0.9)
    assert s2["pass_length"] is True
    assert s2["pass_contractions"] is True and s2["pass_copying"] is True


def test_score_story_handles_curly_quotes_and_apostrophes():
    curly = "“I was there,” he says. He’s gonna go and I’m standing by. I am here."
    s = score_story(curly, hint_words=100, corpus_text=CORPUS, baseline_present_share=0.9)
    assert s["contractions"] == 2       # He's, I'm
    assert s["present_share"] == 1.0    # "was" is inside the dialogue
    assert s["slang"] == "gonna"


@pytest.mark.skipif(not DATA.exists(), reason="corpus not built")
def test_corpus_has_no_contractions_or_modern_slang():
    rows = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines()]
    text = "\n".join(r["text"] for r in rows)
    # 15 in 254,000 words: 5 in song lyrics, 3 in the magazine title "Let's Keep House",
    # "what's-this", and only 6 in dialogue. Generated stories are held to 0.
    assert count_contractions(text) == 15
    hits = modern_slang_hits(text)
    assert hits == [], f"remove from MODERN_SLANG (Runyon uses them): {sorted(set(hits))}"
    assert MODERN_SLANG
