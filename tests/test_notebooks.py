"""The notebooks run on Kaggle, not here; these checks keep them in step with the repo."""
import ast
import importlib
import json
from pathlib import Path

import pytest

from scripts.prompts import SYSTEM_PROMPT, story_prompt

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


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


def config(name):
    ns = {}
    exec(next(c for c in code_cells(name) if "---- CONFIG" in c), ns)
    return ns


def test_generation_settings_for_run_3():
    """Run 1: penalty 1.1 on all tokens mangled names. Run 2: no penalty, so loops. Run 3: windowed."""
    c = config("generate_export.ipynb")
    assert (c["TEMPERATURE"], c["REP_PENALTY"], c["REP_WINDOW"], c["NO_REPEAT"], c["MAX_NEW"]) == \
        (0.8, 1.1, 256, 16, 9000)
    assert c["MAX_NEW"] + 300 <= c["MAX_SEQ"]  # room for the prompt
    src = "\n".join(code_cells("generate_export.ipynb"))
    assert "repetition_penalty=" not in src     # Hugging Face's whole-text penalty stays off
    assert "logits_processor=processors" in src


def test_generation_uses_the_repo_sampling_code_and_self_tests_it():
    cell = next(c for c in code_cells("generate_export.ipynb") if "class NGramBlocker" in c)
    assert (ROOT / "scripts" / "sampling.py").read_text(encoding="utf-8") in cell
    assert cell.rstrip().endswith("self_test()")


def test_generation_zips_with_python_and_checks_the_zip():
    src = "\n".join(code_cells("generate_export.ipynb"))
    assert "zip -qr" not in src and "zip_outputs(expected=" in src


def test_v2_names_agree_across_notebooks():
    train, gen = config("train.ipynb"), config("generate_export.ipynb")
    assert train["HF_REPO_NAME"] == gen["ADAPTERS"]["v2"] == "runyon-qwen3-8b-lora-v2"
    assert gen["ADAPTERS"]["v1"] == "runyon-qwen3-8b-lora"
    assert train["DATASET"] == gen["DATASET"] == "runyon-training-data-v2"
    assert gen["EXPORT_ADAPTER"] in gen["ADAPTERS"]


def test_training_pushes_each_epoch_for_the_copying_fallback():
    src = "\n".join(code_cells("train.ipynb"))
    assert 'f"{HF_REPO}-epoch{epoch}"' in src and "optimizer.pt" in src


@pytest.mark.parametrize("module, name", [("notebooks.make_train_nb", "train.ipynb"),
                                          ("notebooks.make_generate_nb", "generate_export.ipynb")])
def test_notebooks_match_their_generators(module, name, tmp_path):
    importlib.import_module(module).write(tmp_path / name)
    assert (tmp_path / name).read_text(encoding="utf-8") == (NB / name).read_text(encoding="utf-8")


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
