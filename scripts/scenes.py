"""Split stories into scenes at paragraph boundaries.

  python -m scripts.scenes data   ->  data/scenes.jsonl  {story_id, scene_idx, text, words}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

TARGET = 1000
DIALOGUE_PENALTY = 200  # words of "distance" we accept to avoid cutting after dialogue


def _words(p: str) -> int:
    return len(p.split())


def _is_dialogue(p: str) -> bool:
    return p.lstrip().startswith('"')


def _balance(paras: list[str], min_words: int) -> list[list[str]]:
    """Cut a run of paragraphs into about-equal scenes near TARGET words each."""
    total = sum(map(_words, paras))
    k = max(1, round(total / TARGET))
    if k == 1:
        return [paras]
    ideal = total / k
    cum, c = [], 0
    for p in paras:
        c += _words(p)
        cum.append(c)  # cum[i] = words up to and including paragraph i
    cuts, last = [], -1
    for j in range(1, k):
        goal = j * ideal
        best, best_score = None, None
        for i in range(last + 1, len(paras) - 1):
            size = cum[i] - (cum[last] if last >= 0 else 0)
            rest = total - cum[i]
            if size < min_words or rest < min_words:
                continue
            score = abs(cum[i] - goal) + (DIALOGUE_PENALTY if _is_dialogue(paras[i]) else 0)
            if best_score is None or score < best_score:
                best, best_score = i, score
        if best is None:
            break
        cuts.append(best)
        last = best
    bounds = [-1] + cuts + [len(paras) - 1]
    return [paras[a + 1:b + 1] for a, b in zip(bounds, bounds[1:])]


def split_scenes(paragraphs: list[str], min_words: int = 600, max_words: int = 1500) -> list[list[str]]:
    """Scenes are whole paragraphs, in order. A paragraph over max_words is its own scene."""
    scenes: list[list[str]] = []
    run: list[str] = []
    for p in paragraphs:
        if _words(p) > max_words:
            if run:
                scenes += _balance(run, min_words)
                run = []
            scenes.append([p])
        else:
            run.append(p)
    if run:
        scenes += _balance(run, min_words)
    return scenes


def main(argv: list[str]) -> None:
    data = Path(argv[0])
    rows = []
    for line in (data / "stories.jsonl").read_text(encoding="utf-8").splitlines():
        story = json.loads(line)
        for idx, scene in enumerate(split_scenes(story["text"].split("\n\n"))):
            text = "\n\n".join(scene)
            rows.append({"story_id": story["id"], "scene_idx": idx, "text": text, "words": _words(text)})
    with open(data / "scenes.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sizes = sorted(r["words"] for r in rows)
    print(f"{len(rows)} scenes; words min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}; "
          f"stories with 1 scene: {sum(1 for r in rows if r['scene_idx'] == 0) - sum(1 for r in rows if r['scene_idx'] == 1)}")


if __name__ == "__main__":
    main(sys.argv[1:])
