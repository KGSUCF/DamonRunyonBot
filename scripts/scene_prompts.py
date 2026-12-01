"""Merge, validate and sample the scene prompts written per batch of stories.

  python -m scripts.scene_prompts data
      reads data/scene_prompts_part*.jsonl -> data/scene_prompts.jsonl
      writes data/reports/scene_prompt_sample.md (20 rows, seed 1926) for the owner
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from scripts.premises import CONTRACTION

MIN_WORDS, MAX_WORDS = 8, 60
MAX_SHARED_RUN = 7  # 8 or more consecutive words shared with the scene counts as copying
SEED = 1926


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.lower())


def shared_run(a: str, b: str) -> int:
    """Length of the longest run of consecutive words that appears in both texts."""
    x, y = _tokens(a), _tokens(b)
    best = 0
    prev = [0] * (len(y) + 1)
    for i in range(1, len(x) + 1):
        cur = [0] * (len(y) + 1)
        for j in range(1, len(y) + 1):
            if x[i - 1] == y[j - 1]:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def validate_scene_prompts(rows: list[dict], scenes: list[dict]) -> list[str]:
    problems = []
    want = {(s["story_id"], s["scene_idx"]): s for s in scenes}
    have = {(r["story_id"], r["scene_idx"]) for r in rows}
    problems += [f"missing prompt for scene {k[0]}/{k[1]}" for k in sorted(want.keys() - have)]
    problems += [f"extra prompt for nonexistent scene {k[0]}/{k[1]}" for k in sorted(have - want.keys())]
    for r in rows:
        key = f"{r['story_id']}/{r['scene_idx']}"
        d = r.get("description", "")
        n = len(d.split())
        if not MIN_WORDS <= n <= MAX_WORDS:
            problems.append(f"{key}: description has {n} words (want {MIN_WORDS}-{MAX_WORDS})")
        if CONTRACTION.search(d):
            problems.append(f"{key}: contraction {CONTRACTION.search(d).group(0)!r}")
        if not isinstance(r.get("characters"), list) or len(r["characters"]) > 8:
            problems.append(f"{key}: characters must be a list of at most 8 names")
        scene = want.get((r["story_id"], r["scene_idx"]))
        if scene and shared_run(d, scene["text"]) > MAX_SHARED_RUN:
            problems.append(f"{key}: description copies {shared_run(d, scene['text'])} consecutive words "
                            f"from the scene")
    return problems


def merge_parts(data: Path) -> list[dict]:
    rows, seen = [], set()
    for part in sorted(data.glob("scene_prompts_part*.jsonl")):
        for line in part.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["story_id"], r["scene_idx"])
            if key in seen:
                raise ValueError(f"duplicate prompt for scene {key} (in {part.name})")
            seen.add(key)
            rows.append({"story_id": r["story_id"], "scene_idx": r["scene_idx"],
                         "description": r["description"].strip(), "characters": r["characters"]})
    return sorted(rows, key=lambda r: (r["story_id"], r["scene_idx"]))


def sample_rows(rows: list[dict], n: int) -> list[dict]:
    return sorted(random.Random(SEED).sample(rows, min(n, len(rows))),
                  key=lambda r: (r["story_id"], r["scene_idx"]))


def render_sample(sample: list[dict], scenes: list[dict], titles: dict[int, str]) -> str:
    by_key = {(s["story_id"], s["scene_idx"]): s for s in scenes}
    out = ["# Scene prompts: spot-check sample (20 of all, seed 1926)", "",
           "For each: does the description match the scene, is it usable as a writing prompt,",
           "and does it avoid giving away later scenes? Note any problems; I fix them in bulk.", ""]
    for r in sample:
        s = by_key[(r["story_id"], r["scene_idx"])]
        words = s["text"].split()
        out += [f"## {titles[r['story_id']]}: scene {r['scene_idx'] + 1} ({s['words']} words)",
                f"**Description:** {r['description']}",
                f"**Characters:** {', '.join(r['characters']) or '(none named)'}",
                f"> Scene opens: {' '.join(words[:50])} ...",
                f"> Scene ends: ... {' '.join(words[-35:])}", ""]
    return "\n".join(out)


def main(argv: list[str]) -> None:
    data = Path(argv[0])
    scenes = [json.loads(l) for l in (data / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
    titles = {json.loads(l)["id"]: json.loads(l)["title"]
              for l in (data / "stories.jsonl").read_text(encoding="utf-8").splitlines()}
    rows = merge_parts(data)
    problems = validate_scene_prompts(rows, scenes)
    for p in problems:
        print("PROBLEM:", p)
    with open(data / "scene_prompts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = data / "reports" / "scene_prompt_sample.md"
    report.write_text(render_sample(sample_rows(rows, 20), scenes, titles), encoding="utf-8")
    print(f"{len(rows)} scene prompts, {len(problems)} problems -> {data / 'scene_prompts.jsonl'}; "
          f"sample -> {report}")


if __name__ == "__main__":
    main(sys.argv[1:])
