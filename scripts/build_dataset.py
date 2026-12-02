"""Build chat-format training examples and the private Kaggle dataset folder.

  python -m scripts.build_dataset data [--kaggle-user USER] [--max-story-words N]
      -> data/kaggle/train.jsonl, data/kaggle/val.jsonl (+ dataset-metadata.json with --kaggle-user)

  v2 (whole stories twice, no continuation examples):
  python -m scripts.build_dataset data --kaggle-user USER --story-repeats 2 --no-continuations \
      --out data/kaggle-v2 --slug runyon-training-data-v2 --title "Runyon Training Data v2"
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from scripts.prompts import SYSTEM_PROMPT, continuation_prompt, scene_prompt, story_prompt

PRIOR_WORDS = 1850   # about 2,500 tokens of "story so far" for continuations
TOKENS_PER_WORD = 1.35
MAX_SEQ = 10240


def _example(kind: str, story_id: int, prompt: str, response: str) -> dict:
    return {"kind": kind, "story_id": story_id, "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]}


def _tail(paragraphs: list[str], max_words: int) -> str:
    """The end of the text, dropping whole leading paragraphs to fit max_words."""
    kept, total = [], 0
    for p in reversed(paragraphs):
        n = len(p.split())
        if total + n > max_words:
            if not kept:  # one paragraph longer than the cap: keep its last words
                kept.append(" ".join(p.split()[-max_words:]))
            break
        kept.append(p)
        total += n
    return "\n\n".join(reversed(kept))


def build_examples(stories: list[dict], premises: list[dict], scenes: list[dict],
                   scene_prompts: list[dict], max_story_words: int | None,
                   story_repeats: int = 1, continuations: bool = True
                   ) -> tuple[list[dict], list[str]]:
    """v1: story_repeats=1, continuations=True. v2 (after run 1/2 stories never ended):
    story_repeats=2, continuations=False, so whole stories carry more of the training."""
    premise = {p["id"]: p["premise"] for p in premises}
    prompt_for = {(p["story_id"], p["scene_idx"]): p for p in scene_prompts}
    examples, left_out = [], []
    for s in stories:
        if max_story_words is not None and s["words"] > max_story_words:
            left_out.append(s["title"])
        else:
            for _ in range(story_repeats):
                examples.append(_example("story", s["id"], story_prompt(premise[s["id"]], s["words"]), s["text"]))
        story_scenes = sorted((x for x in scenes if x["story_id"] == s["id"]), key=lambda x: x["scene_idx"])
        so_far: list[str] = []
        for sc in story_scenes:
            if sc["scene_idx"] % 2 == 0:
                p = prompt_for[(s["id"], sc["scene_idx"])]
                examples.append(_example("scene", s["id"],
                                         scene_prompt(p["description"], p["characters"], sc["words"]), sc["text"]))
            elif continuations:
                prior = _tail(so_far, PRIOR_WORDS)
                examples.append(_example("continuation", s["id"],
                                         continuation_prompt(premise[s["id"]], prior, sc["words"]), sc["text"]))
            so_far += sc["text"].split("\n\n")
    return examples, left_out


def split_train_val(examples: list[dict], val_frac: float = 0.05, seed: int = 1926
                    ) -> tuple[list[dict], list[dict]]:
    """Validation draws only from scene/continuation examples; every whole story trains."""
    candidates = [i for i, e in enumerate(examples) if e["kind"] != "story"]
    val_idx = set(random.Random(seed).sample(candidates, round(val_frac * len(candidates))))
    train = [e for i, e in enumerate(examples) if i not in val_idx]
    val = [e for i, e in enumerate(examples) if i in val_idx]
    return train, val


def kaggle_metadata(user: str, slug: str = "runyon-training-data", title: str = "Runyon Training Data") -> dict:
    return {"title": title, "id": f"{user}/{slug}", "licenses": [{"name": "other"}], "isPrivate": True}


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _approx_tokens(e: dict) -> int:
    return round(sum(len(m["content"].split()) for m in e["messages"]) * TOKENS_PER_WORD)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--kaggle-user")
    ap.add_argument("--max-story-words", type=int)
    ap.add_argument("--story-repeats", type=int, default=1)
    ap.add_argument("--no-continuations", action="store_true")
    ap.add_argument("--out", type=Path, help="default: <data>/kaggle")
    ap.add_argument("--slug", default="runyon-training-data")
    ap.add_argument("--title", default="Runyon Training Data")
    a = ap.parse_args(argv)
    examples, left_out = build_examples(_read(a.data / "stories.jsonl"), _read(a.data / "premises.jsonl"),
                                        _read(a.data / "scenes.jsonl"), _read(a.data / "scene_prompts.jsonl"),
                                        a.max_story_words, a.story_repeats, not a.no_continuations)
    train, val = split_train_val(examples)
    out = a.out or a.data / "kaggle"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train.jsonl", train), ("val.jsonl", val)]:
        with open(out / name, "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps({"kind": e["kind"], "story_id": e["story_id"], "messages": e["messages"]},
                                   ensure_ascii=False) + "\n")
    test_premises = Path("eval/test_premises.jsonl")  # read by notebooks/generate_export.ipynb
    if test_premises.exists():
        (out / test_premises.name).write_text(test_premises.read_text(encoding="utf-8"), encoding="utf-8")
    if a.kaggle_user:
        (out / "dataset-metadata.json").write_text(
            json.dumps(kaggle_metadata(a.kaggle_user, a.slug, a.title), indent=2), encoding="utf-8")
    kinds = {k: sum(1 for e in examples if e["kind"] == k) for k in ("story", "scene", "continuation")}
    longest = max(examples, key=_approx_tokens)
    print(f"examples: {kinds}; train {len(train)}, val {len(val)}; left out of whole-story set: {left_out or 'none'}")
    print(f"longest example: {longest['kind']} story {longest['story_id']}, about {_approx_tokens(longest):,} "
          f"tokens (limit {MAX_SEQ:,})")


if __name__ == "__main__":
    main()
