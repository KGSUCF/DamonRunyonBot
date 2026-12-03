"""The notebooks run on Kaggle, not here; these checks keep them in step with the repo."""
import ast
import importlib
import json
import re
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


def test_export_settings_publish_v1():
    c = config("generate_export.ipynb")
    assert (c["GENERATE"], c["EXPORT"], c["REPAIR"]) == (False, False, True)  # the export is done; repair it
    assert (c["EXPORT_ADAPTER"], c["PUBLIC"]) == ("v1", True)
    assert c["ADAPTERS"]["v1"] == "runyon-qwen3-8b-lora" and c["GGUF_NAME"] == "runyon-qwen3-8b-gguf"


def test_repair_fixes_card_before_gguf_and_uses_repo_patch():
    src = "\n".join(code_cells("generate_export.ipynb"))
    cell = next(c for c in code_cells("generate_export.ipynb") if "if EXPORT or REPAIR:" in c)
    order = [cell.index(s) for s in ("OLLAMA_FILES.items()", 'delete_file("Modelfile"', "thinking_off(old)",
                                     "assert chat_template(fixed) == new", "api.upload_file(path_or_fileobj=fixed")]
    assert order == sorted(order)
    assert (ROOT / "scripts" / "think_off.py").read_text(encoding="utf-8") in src


def test_export_goes_public_only_after_q5_and_ollama_files():
    cell = next(c for c in code_cells("generate_export.ipynb") if "push_to_hub_gguf" in c)
    order = [cell.index(s) for s in ('create_repo(GGUF_REPO, private=True', 'quantization_method=["q5_k_m"]',
                                     "OLLAMA_FILES.items()", 'assert any("q5_k_m"', "private=False", "EXTRA_QUANTS")]
    assert order == sorted(order)
    assert "load_in_4bit=True" in cell  # a 16-bit 8B model does not fit on one T4


def test_ollama_files_in_notebook_match_repo():
    ns = {}
    exec(next(c for c in code_cells("generate_export.ipynb") if "OLLAMA_FILES =" in c), ns)
    files = ns["OLLAMA_FILES"]
    assert files["system"] == SYSTEM_PROMPT
    for name in ("template", "params", "README.md"):
        assert files[name] == (ROOT / "hf" / name).read_text(encoding="utf-8")


def test_ollama_template_matches_training_prompt():
    """Training rendered system + user, then an empty think block; the template must do the same."""
    t = (ROOT / "hf" / "template").read_text(encoding="utf-8")
    assert t.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "<|im_start|>system\n{{ .System }}<|im_end|>\n" in t
    assert "<|im_start|>user\n{{ .Content }}<|im_end|>\n" in t


def test_ollama_params():
    p = json.loads((ROOT / "hf" / "params").read_text(encoding="utf-8"))
    assert (p["temperature"], p["top_p"], p["repeat_penalty"], p["repeat_last_n"]) == (0.8, 0.95, 1.05, 256)
    assert p["num_predict"] + 300 <= p["num_ctx"]
    assert "<|im_end|>" in p["stop"]


def test_model_card_keeps_usernames_and_source_out():
    card = (ROOT / "hf" / "README.md").read_text(encoding="utf-8")
    assert "ollama run hf.co/<hf-user>/runyon-qwen3-8b-gguf:Q5_K_M" in card
    for must in ("Qwen3-8B", "QLoRA", "47 Damon Runyon stories", "not included", "copyright", "misses it"):
        assert must in card
    assert set(re.findall(r"hf\.co/([^/\s]+)/", card)) == {"<hf-user>"}  # filled in on Kaggle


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
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", src)  # no token pasted into a cell
    assert "whoami(token=HF_TOKEN)" in src  # HF username comes from the token, not the public code
    assert "YOUR-HF-USERNAME" not in src
