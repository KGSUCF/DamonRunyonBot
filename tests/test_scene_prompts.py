import json
from pathlib import Path

import pytest

from scripts.scene_prompts import merge_parts, sample_rows, shared_run, validate_scene_prompts

DATA = Path(__file__).resolve().parents[1] / "data"
SCENE_TEXT = "One evening I am standing in front of Mindy's restaurant when Harry the Horse comes along."
GOOD = {"story_id": 1, "scene_idx": 0,
        "description": "The narrator is outside a Broadway restaurant when a Brooklyn hoodlum arrives "
                       "with a business proposition.",
        "characters": ["Harry the Horse"]}
SCENES = [{"story_id": 1, "scene_idx": 0, "text": SCENE_TEXT, "words": 16}]


def test_shared_run_finds_longest_common_word_sequence():
    assert shared_run("a b c d e", "x b c d y") == 3
    assert shared_run("I am standing in front of Mindy's", SCENE_TEXT) == 7


def test_valid_row_has_no_problems():
    assert validate_scene_prompts([GOOD], SCENES) == []


def test_missing_and_extra_scenes_reported():
    extra = dict(GOOD, scene_idx=5)
    problems = validate_scene_prompts([extra], SCENES)
    assert any("missing" in p for p in problems)
    assert any("extra" in p for p in problems)


def test_bad_descriptions_reported():
    rows = [dict(GOOD, description="Too short."),
            dict(GOOD, scene_idx=1, description=GOOD["description"].replace("is outside", "isn't inside")),
            dict(GOOD, scene_idx=2, description="One evening I am standing in front of Mindy's restaurant "
                                                "when he arrives.")]
    scenes = SCENES + [dict(SCENES[0], scene_idx=1), dict(SCENES[0], scene_idx=2)]
    problems = validate_scene_prompts(rows, scenes)
    assert any("1/0" in p and "words" in p for p in problems)
    assert any("1/1" in p and "contraction" in p for p in problems)
    assert any("1/2" in p and "copies" in p for p in problems)


def test_merge_parts_sorts_and_rejects_duplicates(tmp_path):
    (tmp_path / "scene_prompts_part2.jsonl").write_text(json.dumps(dict(GOOD, story_id=2)) + "\n", encoding="utf-8")
    (tmp_path / "scene_prompts_part1.jsonl").write_text(json.dumps(GOOD) + "\n", encoding="utf-8")
    assert [r["story_id"] for r in merge_parts(tmp_path)] == [1, 2]
    (tmp_path / "scene_prompts_part3.jsonl").write_text(json.dumps(GOOD) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        merge_parts(tmp_path)


def test_sample_is_repeatable():
    rows = [dict(GOOD, scene_idx=i) for i in range(100)]
    assert sample_rows(rows, 20) == sample_rows(rows, 20)
    assert len(sample_rows(rows, 20)) == 20


@pytest.mark.skipif(not (DATA / "scene_prompts.jsonl").exists(), reason="scene prompts not built")
def test_real_scene_prompts_valid():
    rows = [json.loads(l) for l in (DATA / "scene_prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    scenes = [json.loads(l) for l in (DATA / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert validate_scene_prompts(rows, scenes) == []
