import json

import pytest

from scripts.build_dataset import build_examples, kaggle_metadata, split_train_val
from scripts.prompts import SYSTEM_PROMPT


def para(tag, words):
    return " ".join([tag] * words) + "."


def fixture():
    # story 1: three scenes of 1,000 words; story 2: one long 3,000-word scene list
    s1_scenes = [para("a", 1000), para("b", 1000), para("c", 1000)]
    s2_scenes = [para("x", 1200), para("y", 1200), para("z", 1200)]
    stories = [
        {"id": 1, "title": "One", "text": "\n\n".join(s1_scenes), "words": 3000},
        {"id": 2, "title": "Two", "text": "\n\n".join(s2_scenes), "words": 3600},
    ]
    premises = [{"id": 1, "title": "One", "premise": "Premise one."},
                {"id": 2, "title": "Two", "premise": "Premise two."}]
    scenes, prompts = [], []
    for sid, sc in [(1, s1_scenes), (2, s2_scenes)]:
        for i, text in enumerate(sc):
            scenes.append({"story_id": sid, "scene_idx": i, "text": text, "words": len(text.split())})
            prompts.append({"story_id": sid, "scene_idx": i, "description": f"Scene {sid}/{i} happens.",
                            "characters": ["Harry the Horse"]})
    return stories, premises, scenes, prompts


def user(ex):
    return ex["messages"][1]["content"]


def test_one_whole_story_example_per_story():
    examples, left_out = build_examples(*fixture(), max_story_words=None)
    stories = [e for e in examples if e["kind"] == "story"]
    assert [e["story_id"] for e in stories] == [1, 2] and left_out == []
    assert user(stories[0]).startswith("Write a story in Runyon's voice. Premise: Premise one.")
    assert stories[0]["messages"][2]["content"] == fixture()[0][0]["text"]


def test_scenes_alternate_scene_and_continuation():
    examples, _ = build_examples(*fixture(), max_story_words=None)
    kinds = [(e["story_id"], e["kind"]) for e in examples if e["kind"] != "story"]
    assert kinds == [(1, "scene"), (1, "continuation"), (1, "scene"),
                     (2, "scene"), (2, "continuation"), (2, "scene")]


def test_continuation_prior_text_is_the_end_of_the_story_so_far_and_capped():
    stories, premises, scenes, prompts = fixture()
    # make story 1's first scene 2,500 words so the cap matters
    scenes[0]["text"] = para("p", 1000) + "\n\n" + para("q", 1500)
    examples, _ = build_examples(stories, premises, scenes, prompts, max_story_words=None)
    cont = next(e for e in examples if e["kind"] == "continuation" and e["story_id"] == 1)
    prior = user(cont).split("Story so far:\n", 1)[1].split("\n\nWrite the next part.", 1)[0]
    assert len(prior.split()) <= 1850
    assert prior == para("q", 1500)  # whole trailing paragraph kept, earlier one dropped


def test_every_example_has_system_prompt_and_length_hint():
    examples, _ = build_examples(*fixture(), max_story_words=None)
    for e in examples:
        assert e["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert "Length: about" in user(e)
        assert [m["role"] for m in e["messages"]] == ["system", "user", "assistant"]


def test_long_story_left_out_and_named():
    examples, left_out = build_examples(*fixture(), max_story_words=3300)
    assert [e["story_id"] for e in examples if e["kind"] == "story"] == [1]
    assert left_out == ["Two"]
    assert any(e["story_id"] == 2 and e["kind"] == "scene" for e in examples)


def test_split_train_val_is_deterministic_and_keeps_stories_in_train():
    examples, _ = build_examples(*fixture(), max_story_words=None)
    examples = examples * 10
    train, val = split_train_val(examples, val_frac=0.2, seed=1926)
    assert (train, val) == split_train_val(examples, val_frac=0.2, seed=1926)
    assert all(e["kind"] != "story" for e in val)
    assert len(train) + len(val) == len(examples)
    assert len(val) == round(0.2 * sum(1 for e in examples if e["kind"] != "story"))


def test_missing_premise_raises():
    stories, premises, scenes, prompts = fixture()
    with pytest.raises(KeyError):
        build_examples(stories, premises[:1], scenes, prompts, max_story_words=None)


def test_kaggle_metadata_is_private():
    meta = kaggle_metadata("someuser")
    assert meta["id"] == "someuser/runyon-training-data"
    assert meta["isPrivate"] is True
    json.dumps(meta)


def test_v2_mix_repeats_stories_and_drops_continuations():
    examples, _ = build_examples(*fixture(), max_story_words=None, story_repeats=2, continuations=False)
    kinds = [(e["story_id"], e["kind"]) for e in examples]
    assert kinds.count((1, "story")) == 2 and kinds.count((2, "story")) == 2
    assert not any(k == "continuation" for _, k in kinds)
    # the even-numbered scenes stay scene examples, exactly as in v1
    assert [(s, k) for s, k in kinds if k == "scene"] == [(1, "scene"), (1, "scene"), (2, "scene"), (2, "scene")]
    train, val = split_train_val(examples, val_frac=0.25, seed=1926)
    assert sum(e["kind"] == "story" for e in train) == 4 and all(e["kind"] == "scene" for e in val)


def test_v2_kaggle_metadata_has_its_own_slug():
    meta = kaggle_metadata("someuser", slug="runyon-training-data-v2", title="Runyon Training Data v2")
    assert meta["id"] == "someuser/runyon-training-data-v2" and meta["title"] == "Runyon Training Data v2"
    assert meta["isPrivate"] is True
