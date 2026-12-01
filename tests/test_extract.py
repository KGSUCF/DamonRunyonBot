import re
from pathlib import Path

import pytest

from scripts.extract import extract_stories, normalize_quotes, slugify

FIXTURE = Path(__file__).parent / "fixtures" / "mini_omnibus.html"
REAL = Path(__file__).resolve().parents[1] / "Damon Runyon Omnibus.html"


@pytest.fixture
def stories():
    return extract_stories(FIXTURE.read_text(encoding="latin-1"))


def test_extracts_only_stories_in_order(stories):
    assert [s.title for s in stories] == ["Story One", "Story Two"]
    assert [s.id for s in stories] == [1, 2]
    assert stories[0].slug == "story-one"


def test_drops_front_matter_and_footer(stories):
    for s in stories:
        assert "Gutenberg" not in s.text
        assert "PART" not in s.text


def test_html_entities_and_inline_tags(stories):
    first = stories[0].paragraphs[0]
    assert first == ("One evening I am standing in Mindy's restaurant when a guy "
                     "by the name of Harry the Horse comes in.")


def test_blockquote_kept_as_paragraph(stories):
    assert "Oh, the moon is bright tonight" in stories[0].paragraphs


def test_words_count(stories):
    assert stories[1].words == len(stories[1].text.split())


def test_normalize_quotes():
    assert normalize_quotes(["'No,' Solly says, 'I do not.'"]) == ['"No," Solly says, "I do not."']
    assert normalize_quotes(["Hymie's ever-loving"]) == ["Hymie's ever-loving"]
    assert normalize_quotes(["at four o'clock"]) == ["at four o'clock"]
    assert normalize_quotes(["'Well,' he says, 'it is ten o'clock.'"]) == ['"Well," he says, "it is ten o\'clock."']


def test_normalize_quotes_question_and_dash():
    assert normalize_quotes(["'Who?' I ask. 'Me--'"]) == ['"Who?" I ask. "Me--"']


def test_nested_quotes_flip_to_american():
    src = ["'She says,' he says, '\"Oh, sir, help us.\" She says,' Manuel says."]
    assert normalize_quotes(src) == ['"She says," he says, "\'Oh, sir, help us.\' She says," Manuel says.']


def test_inner_title_quotes_flip():
    src = ["'It is the Yales' \"Undertaker Song.\" They sing it,' the guy says."]
    assert normalize_quotes(src) == ['"It is the Yales\' \'Undertaker Song.\' They sing it," the guy says.']


def test_story_already_in_double_quotes_is_left_alone():
    src = ['"Well," I say, "it is Jack\'s heart."']
    assert normalize_quotes(src) == src


def test_quote_before_elision():
    src = ["he says, ''Lasses is not well,' he says."]
    assert normalize_quotes(src) == ['he says, "\'Lasses is not well," he says.']


@pytest.mark.parametrize("src,expected", [
    ("'Now, now, 'Mely,' he says.", "\"Now, now, 'Mely,\" he says."),
    ("results by 'phone and 'plane", "results by 'phone and 'plane"),
    ("such as a 'cello.", "such as a 'cello."),
    ("in the late 'twenties, he", "in the late 'twenties, he"),
    ("these git-'em-up guys", "these git-'em-up guys"),
    ("'Hit 'er, Buttsy.'", "\"Hit 'er, Buttsy.\""),
    ("he muffs 'Lasses' foot", "he muffs 'Lasses' foot"),
    ("'No,' 'Lasses says, 'I am.'", "\"No,\" 'Lasses says, \"I am.\""),
])
def test_elisions(src, expected):
    assert normalize_quotes([src]) == [expected]


@pytest.mark.parametrize("src,expected", [
    ("a doll which says 'Mamma' when you squeeze", 'a doll which says "Mamma" when you squeeze'),
    ("in Georgie White's 'Scandals' as long", 'in Georgie White\'s "Scandals" as long'),
    ("think of how 'Oh, Promise Me' goes, when", 'think of how "Oh, Promise Me" goes, when'),
    ("'Dear Joe' (or Tony), 'please call.'", '"Dear Joe" (or Tony), "please call."'),
    ("to his customers, 'Stacker Lee' being a ditty", 'to his customers, "Stacker Lee" being a ditty'),
    ("announces, 'Mister Herbert Bayard Swope' in an extra", 'announces, "Mister Herbert Bayard Swope" in an extra'),
    ("'Well,' he says, 'the boys' hats are new.'", '"Well," he says, "the boys\' hats are new."'),
])
def test_inline_quoted_titles_and_words(src, expected):
    assert normalize_quotes([src]) == [expected]


def test_errata_fix_source_typos():
    from scripts.extract import apply_errata
    paras = ["'Yes,' he says, 'but,' he says, I do not expect it.'",
             "'Dutch,' 'Willie says, 'it will be a pleasure.'"]
    assert apply_errata("All Horse Players Die Broke", paras) == [
        "'Yes,' he says, 'but,' he says, 'I do not expect it.'",
        "'Dutch,' Willie says, 'it will be a pleasure.'"]


def test_errata_must_match_exactly_once():
    from scripts.extract import apply_errata
    with pytest.raises(ValueError):
        apply_errata("Too Much Pep", ["text without the typo"])
    with pytest.raises(ValueError):
        apply_errata("Too Much Pep", ["for Don Pep'.' and for Don Pep'.'"])


def test_americanize_stories_converts_titles_and_text():
    from scripts.extract import Story, americanize_stories
    s = Story(1, "Sense of Humour", "sense-of-humour", ["A grey colour at the Model Theatre."])
    rows = americanize_stories([s])
    assert s.title == "Sense of Humor" and s.slug == "sense-of-humor"
    assert s.paragraphs == ["A gray color at the Model Theatre."]
    assert [(old, new) for _, _, old, new in rows] == [("Humour", "Humor"), ("grey", "gray"), ("colour", "color")]


def test_errata_titles_are_real_story_titles():
    from scripts.extract import ERRATA
    if not REAL.exists():
        pytest.skip("source HTML not present")
    titles = {s.title for s in extract_stories(REAL.read_text(encoding="latin-1"))}
    assert {t for t, _, _ in ERRATA} <= titles


def test_multi_paragraph_quote():
    assert normalize_quotes(["'First part.", "'Second part.'"]) == ['"First part.', '"Second part."']


def test_slugify():
    assert slugify("'Gentlemen, the King!'") == "gentlemen-the-king"
    assert slugify("What, No Butler?") == "what-no-butler"


@pytest.mark.skipif(not REAL.exists(), reason="source HTML not present")
def test_real_file_has_47_stories():
    real = extract_stories(REAL.read_text(encoding="latin-1"))
    assert len(real) == 47
    assert real[0].title == "Breach of Promise"
    assert real[-1].title == "All Horse Players Die Broke"
    total = sum(s.words for s in real)
    assert 240_000 <= total <= 260_000
    # double quotes balance: a paragraph with an odd count must be a speech
    # that runs on, so the next paragraph opens with a quote
    unbalanced = []
    for s in real:
        ps = s.paragraphs
        for i, p in enumerate(ps):
            if p.count('"') % 2 == 1:
                runs_on = i + 1 < len(ps) and ps[i + 1].startswith('"')
                if not runs_on:
                    unbalanced.append(f"{s.id}: {p[:100]}")
    assert unbalanced == [], unbalanced[:10]
    # dialogue is in double quotes in every story
    for s in real:
        assert s.text.count('"') >= 10, s.title
