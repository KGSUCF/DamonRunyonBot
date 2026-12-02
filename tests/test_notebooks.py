"""The notebooks run on Kaggle, not here; these checks keep them in step with the repo."""
import ast
import json
from pathlib import Path

import pytest

from scripts.prompts import SYSTEM_PROMPT, story_prompt

NB = Path(__file__).resolve().parents[1] / "notebooks"


def code_cells(name):
    nb = json.loads((NB / name).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("name", ["train.ipynb", "generate_export.ipynb"])
def test_cells_parse_and_have_no_outputs(name):
    nb = json.loads((NB / name).read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            assert c["outputs"] == []
            src = "\n".join(l for l in "".join(c["source"]).splitlines()
                            if not l.lstrip().startswith(("%", "!")))
            ast.parse(src)


def test_training_keeps_best_epoch_by_validation_loss():
    src = "\n".join(code_cells("train.ipynb"))
    assert 'load_best_model_at_end=not DRY_RUN, metric_for_best_model="eval_loss"' in src


def test_generation_settings_for_rerun():
    """Run 1 (2026-12-01) used 0.8 / 1.1 / 7000; the penalty mangled repeated names and t6 hit the cap."""
    ns = {}
    exec(next(c for c in code_cells("generate_export.ipynb") if "CONFIG" in c), ns)
    assert (ns["TEMPERATURE"], ns["REP_PENALTY"], ns["MAX_NEW"]) == (0.7, 1.0, 9000)
    assert ns["MAX_NEW"] + 300 <= ns["MAX_SEQ"]  # room for the prompt


def test_generation_prompts_match_scripts():
    ns = {}
    prompt_cell = next(c for c in code_cells("generate_export.ipynb") if "SYSTEM_PROMPT =" in c)
    exec(prompt_cell, ns)
    assert ns["SYSTEM_PROMPT"] == SYSTEM_PROMPT
    for words in (3500, 3534, 6050):
        assert ns["story_prompt"]("A premise.", words) == story_prompt("A premise.", words)


@pytest.mark.parametrize("name", ["train.ipynb", "generate_export.ipynb"])
def test_thinking_is_off_and_repos_private(name):
    src = "\n".join(code_cells(name))
    assert "enable_thinking=False" in src
    assert "HF_TOKEN = UserSecretsClient()" in src
    assert "hf_" not in src  # no token pasted into a cell
    assert "whoami(token=HF_TOKEN)" in src  # HF username comes from the token, not the public code
    assert "YOUR-HF-USERNAME" not in src
