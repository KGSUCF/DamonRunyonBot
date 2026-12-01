import json
from pathlib import Path

import pytest

from scripts.scenes import split_scenes

DATA = Path(__file__).resolve().parents[1] / "data" / "scenes.jsonl"


def para(words, quoted=False):
    body = " ".join(["word"] * words)
    return f'"{body}," he says.' if quoted else body + "."


def wc(scene):
    return sum(len(p.split()) for p in scene)


def test_keeps_all_paragraphs_in_order():
    paras = [para(120) for _ in range(40)]
    scenes = split_scenes(paras)
    assert [p for s in scenes for p in s] == paras


def test_no_empty_scenes_and_min_size():
    scenes = split_scenes([para(120) for _ in range(40)])
    assert all(scenes)
    assert all(wc(s) >= 600 for s in scenes)


def test_scenes_stay_under_max_when_possible():
    scenes = split_scenes([para(120) for _ in range(40)])
    assert all(wc(s) <= 1500 for s in scenes)


def test_short_story_is_one_scene():
    assert split_scenes([para(100), para(100), para(100)]) == [[para(100), para(100), para(100)]]


def test_giant_paragraph_is_its_own_scene():
    paras = [para(700), para(2000), para(700)]
    scenes = split_scenes(paras)
    assert [para(2000)] in scenes
    assert [p for s in scenes for p in s] == paras


def test_small_tail_merges_into_previous():
    paras = [para(1000), para(1000), para(200)]
    scenes = split_scenes(paras)
    assert scenes[-1][-1] == para(200)
    assert all(wc(s) >= 600 for s in scenes)


def test_prefers_to_break_after_narration_not_dialogue():
    # 900 words of narration, then dialogue, then narration: the break should
    # come after a narration paragraph
    paras = [para(300), para(300), para(300), para(150, quoted=True), para(300), para(300), para(300)]
    scenes = split_scenes(paras)
    for s in scenes[:-1]:
        assert not s[-1].startswith('"')


@pytest.mark.skipif(not DATA.exists(), reason="data/scenes.jsonl not built")
def test_real_scenes_file():
    rows = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines()]
    assert {r["story_id"] for r in rows} == set(range(1, 48))
    assert 180 <= len(rows) <= 320
    assert all(r["words"] > 0 for r in rows)
