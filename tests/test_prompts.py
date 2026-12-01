from scripts.prompts import SYSTEM_PROMPT, continuation_prompt, round_words, scene_prompt, story_prompt


def test_round_words():
    assert round_words(3534) == 3500
    assert round_words(6823) == 6800
    assert round_words(5851) == 5900
    assert round_words(40) == 100


def test_story_prompt_ends_with_length_hint():
    p = story_prompt("A gambler falls for a church singer.", 3534)
    assert p.startswith("Write a story in Runyon's voice. Premise: A gambler falls for a church singer.")
    assert p.endswith("Length: about 3,500 words.")


def test_scene_prompt_has_characters_and_length():
    p = scene_prompt("Harry the Horse asks for a favor.", ["Harry the Horse", "Spanish John"], 1012)
    assert "Harry the Horse, Spanish John" in p
    assert p.endswith("Length: about 1,000 words.")


def test_continuation_prompt_contains_prior_text():
    p = continuation_prompt("A premise.", "The story so far.", 980)
    assert "A premise." in p and "The story so far." in p
    assert p.endswith("Length: about 1,000 words.")


def test_system_prompt_names_the_rules():
    for rule in ["first person", "present tense", "contractions", "bystander", "nicknames", "ironic twist"]:
        assert rule in SYSTEM_PROMPT
