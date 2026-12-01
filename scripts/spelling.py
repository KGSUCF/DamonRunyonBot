"""British -> American spelling, driven only by the reviewed map in spelling_map.tsv."""
from __future__ import annotations

import re
from pathlib import Path

MAP_PATH = Path(__file__).with_name("spelling_map.tsv")


def load_map(path: Path = MAP_PATH) -> tuple[dict[str, str], list[str]]:
    """Return ({british: american}, [protected phrases])."""
    mapping: dict[str, str] = {}
    protected: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("!"):
            protected.append(line[1:].strip())
            continue
        brit, amer = line.split("\t")
        mapping[brit.strip()] = amer.strip()
    return mapping, protected


def _match_case(original: str, replacement: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def americanize(text: str, mapping: dict[str, str], protected: list[str] = ()
                ) -> tuple[str, list[tuple[str, str]]]:
    """Replace whole mapped words, keeping their case. Protected phrases are untouched.

    Returns the new text and every (old, new) replacement made, in order.
    """
    keys = sorted(mapping, key=len, reverse=True)
    word_re = re.compile(r"(?<![\w'])(" + "|".join(map(re.escape, keys)) + r")(?![\w'])", re.IGNORECASE)
    guard_re = re.compile("|".join(map(re.escape, protected))) if protected else None
    guarded = [m.span() for m in guard_re.finditer(text)] if guard_re else []
    changes: list[tuple[str, str]] = []

    def repl(m: re.Match) -> str:
        if any(a <= m.start() < b for a, b in guarded):
            return m.group(0)
        new = _match_case(m.group(0), mapping[m.group(0).lower()])
        changes.append((m.group(0), new))
        return new

    return word_re.sub(repl, text), changes
