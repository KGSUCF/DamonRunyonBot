from pathlib import Path

from scripts.spelling import americanize, load_map

MAP_PATH = Path(__file__).resolve().parents[1] / "scripts" / "spelling_map.tsv"
SMALL = ({"colour": "color", "honour": "honor", "grey": "gray", "theatre": "theater"},
         ["Model Theatre"])


def test_basic():
    text, changes = americanize("a nice colour", *SMALL)
    assert text == "a nice color"
    assert changes == [("colour", "color")]


def test_case_preserved():
    assert americanize("Honour and HONOUR and honour", *SMALL)[0] == "Honor and HONOR and honor"


def test_whole_words_only():
    assert americanize("greyhound colourful", *SMALL)[0] == "greyhound colourful"


def test_hyphenated_compounds_convert():
    assert americanize("grey-haired, iron-grey", *SMALL)[0] == "gray-haired, iron-gray"


def test_unmapped_untouched():
    assert americanize("glamour surprise promise", *SMALL)[0] == "glamour surprise promise"


def test_protected_phrases_kept():
    text, changes = americanize("the Model Theatre is a theatre", *SMALL)
    assert text == "the Model Theatre is a theater"
    assert changes == [("theatre", "theater")]


def test_report_lists_every_change():
    _, changes = americanize("colour, colour, grey", *SMALL)
    assert changes == [("colour", "color"), ("colour", "color"), ("grey", "gray")]


def test_real_map_loads_and_is_sane():
    mapping, protected = load_map(MAP_PATH)
    assert mapping["colour"] == "color"
    assert mapping["jewellery"] == "jewelry"
    assert "Rockville Centre" in protected
    for brit, amer in mapping.items():
        assert brit == brit.lower() and amer == amer.lower()
        assert brit != amer
    # words that are the same in American English must never be in the map
    for same in ["surprise", "promise", "advise", "merchandise", "towards", "hour", "four", "your"]:
        assert same not in mapping
    # owner's decision: keep the period hyphenated forms as in the source
    for kept in ["to-day", "to-night", "to-morrow"]:
        assert kept not in mapping
        assert americanize(f"see you {kept}", mapping, protected)[0] == f"see you {kept}"
