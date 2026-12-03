"""Writes notebooks/generate_export.ipynb (outputs cleared).

  python -m notebooks.make_generate_nb notebooks/generate_export.ipynb

The prompts and decoding helpers are copied in from scripts/; tests check the notebook matches.
"""
import json
import sys
from pathlib import Path

from scripts.prompts import SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[1]
SAMPLING_SRC = (ROOT / "scripts" / "sampling.py").read_text(encoding="utf-8")
THINK_OFF_SRC = (ROOT / "scripts" / "think_off.py").read_text(encoding="utf-8")
# Files Ollama reads from the Hugging Face repo, plus the model card. "<hf-user>" is filled in on Kaggle.
OLLAMA_FILES = {name: (ROOT / "hf" / name).read_text(encoding="utf-8") for name in ("template", "params", "README.md")}
OLLAMA_FILES["system"] = SYSTEM_PROMPT

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Runyon bot: test stories and GGUF export on Kaggle

1. **Generate:** the 6 test premises with the **base** Qwen3-8B, then with each fine-tuned adapter
   in `ADAPTERS`. Settings are identical and each premise gets the same seed, so the comparison is
   fair. Stories are saved to `/kaggle/working/outputs/{base,v1,v2}/t*.md`, and the per-story lines
   to `outputs/generation_log.txt`; everything is zipped into `outputs.zip` at the end.
2. **Export** (`EXPORT = True`, in its own session): merge the chosen adapter, convert to GGUF
   Q5_K_M (then Q8_0 if disk allows), upload it with Ollama's files and the model card, and make
   the repo **public** once the Q5_K_M file is there.
3. **Repair** (runs after an export, or alone with `REPAIR = True`): re-upload the model card and
   Ollama's files, delete Unsloth's `Modelfile`, and patch each GGUF's built-in chat template so
   thinking is off by default (Ollama uses that template, not the repo's `template` file).

**Before running:**
- **Accelerator:** GPU T4 x2 (Unsloth does not support the P100 well).
- **Internet:** On.
- **Input** (generating only): your private `runyon-training-data-v2` dataset (it contains `test_premises.jsonl`).
- **Secret:** `HF_TOKEN`.
""")
code("""
# ---- CONFIG ----
GENERATE       = False           # run 3 (base, v1, v2) is done
EXPORT         = False           # done on 2026-12-02; run in its own session
REPAIR         = True            # card, Modelfile, thinking off inside the GGUFs (also runs after EXPORT)
BASE_MODEL     = "unsloth/Qwen3-8B"
ADAPTERS       = {"v1": "runyon-qwen3-8b-lora",       # first training run
                  "v2": "runyon-qwen3-8b-lora-v2"}    # retrain: whole stories x2, no continuations
EXPORT_ADAPTER = "v1"            # run 3: v1 2.38 vs v2 2.13, and the owner's blind picks
GGUF_NAME      = "runyon-qwen3-8b-gguf"
PUBLIC         = True            # v1 passed the copying check; the training text is never uploaded
EXTRA_QUANTS   = ["q8_0"]        # tried after Q5_K_M is public; skipped if it fails (disk)
DATASET        = "runyon-training-data-v2"
MAX_SEQ        = 12288
TEMPERATURE    = 0.8             # run 2 used 0.7
TOP_P          = 0.95
REP_PENALTY    = 1.1             # only on the last REP_WINDOW tokens; run 1 applied it to all, run 2 had none
REP_WINDOW     = 256
NO_REPEAT      = 16              # no run of 16 tokens (about 12 words) may appear twice: stops loops
MAX_NEW        = 9000
SEED           = 1926
OUT            = "/kaggle/working/outputs"
SCRATCH        = "/kaggle/tmp/export"   # not /kaggle/working (20 GB limit)
""")
code(f"""
# Copied verbatim from scripts/prompts.py (a repo test checks they match).
SYSTEM_PROMPT = {SYSTEM_PROMPT!r}


def round_words(n):
    return max(100, (n + 50) // 100 * 100)


def story_prompt(premise, words):
    return f"Write a story in Runyon's voice. Premise: {{premise}} Length: about {{round_words(words):,}} words."
""")
code("""
%%capture
!pip install -q unsloth
""")
code("# Copied verbatim from scripts/sampling.py (a repo test checks they match).\n"
     + SAMPLING_SRC + "\n\nself_test()")
code("""
import gc, glob, json, os, shutil, time, zipfile
import torch
from kaggle_secrets import UserSecretsClient
from transformers import LogitsProcessorList
from unsloth import FastLanguageModel

HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
from huggingface_hub import whoami
HF_USER = whoami(token=HF_TOKEN)["name"]   # username comes from the token
GGUF_REPO = f"{HF_USER}/{GGUF_NAME}"
print("adapters:", {k: f"{HF_USER}/{v}" for k, v in ADAPTERS.items()})
if GENERATE:   # the export alone needs no dataset
    hits = glob.glob(f"/kaggle/input/**/{DATASET}/**/test_premises.jsonl", recursive=True)
    assert len(hits) == 1, f"attach the {DATASET} dataset; found {hits}"
    PREMISES = [json.loads(l) for l in open(hits[0], encoding="utf-8")]
    print(len(PREMISES), "test premises")
""")
code("""
LOG = f"{OUT}/generation_log.txt"

def generate_all(model_name, label, token=None):
    model, tok = FastLanguageModel.from_pretrained(model_name=model_name, max_seq_length=MAX_SEQ,
                                                   load_in_4bit=True, token=token)
    FastLanguageModel.for_inference(model)
    os.makedirs(f"{OUT}/{label}", exist_ok=True)
    for i, p in enumerate(PREMISES):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": story_prompt(p["premise"], p["words"])}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                      return_tensors="pt").to("cuda")
        processors = LogitsProcessorList([WindowedRepetitionPenalty(REP_PENALTY, REP_WINDOW),
                                          NoRepeatLongNGram(NO_REPEAT)])   # fresh for each story
        torch.manual_seed(SEED + i)
        t0 = time.time()
        out = model.generate(input_ids=ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMPERATURE,
                             top_p=TOP_P, logits_processor=processors)
        new = out[0][ids.shape[1]:]
        text = tok.decode(new, skip_special_tokens=True).strip()
        with open(f"{OUT}/{label}/{p['id']}.md", "w", encoding="utf-8") as f:
            f.write(text + "\\n")
        line = (f"{label} {p['id']}: {len(text.split()):,} words, {len(new):,} tokens, "
                f"{len(new) / (time.time() - t0):.1f} tok/s" + ("  (hit the cap)" if len(new) >= MAX_NEW else ""))
        print(line)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\\n")
    del model, tok
    gc.collect(); torch.cuda.empty_cache()


def zip_outputs(expected):
    \"\"\"Zip with Python and check the zip really holds every story (run 2's zip held only folders).\"\"\"
    path = shutil.make_archive("/kaggle/working/outputs", "zip", root_dir="/kaggle/working", base_dir="outputs")
    stories = sorted(n for n in zipfile.ZipFile(path).namelist() if n.endswith(".md"))
    print(f"{path}: {len(stories)} stories, {os.path.getsize(path):,} bytes")
    assert len(stories) == expected, f"expected {expected} stories in the zip, found {stories}"


if GENERATE:
    os.makedirs(OUT, exist_ok=True)
    generate_all(BASE_MODEL, "base")
    for label, repo in ADAPTERS.items():
        generate_all(f"{HF_USER}/{repo}", label, token=HF_TOKEN)   # Unsloth loads the base + adapter
    zip_outputs(expected=len(PREMISES) * (1 + len(ADAPTERS)))
    print(open(LOG, encoding="utf-8").read())
""")
md("""
## Export to GGUF (public repo for Ollama)

The merged 16-bit model is about 16 GB, so the work happens in `SCRATCH`, not `/kaggle/working`.
The repo is created **private**. It turns public only after the Q5_K_M file, Ollama's files
(`template`, `system`, `params`) and the model card are all uploaded, so nobody sees it half-done.
Then Q8_0 is tried; if the disk runs out, Q5_K_M is still there.
""")
code(f"""
# Copied from hf/ and scripts/prompts.py (a repo test checks they match).
OLLAMA_FILES = {OLLAMA_FILES!r}
""")
code("""
def gguf_files(api):
    return sorted(f for f in api.list_repo_files(GGUF_REPO) if f.endswith(".gguf"))


if EXPORT:
    !df -h /kaggle/tmp /kaggle/working | cat
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    api.create_repo(GGUF_REPO, private=True, exist_ok=True)
    adapter_repo = f"{HF_USER}/{ADAPTERS[EXPORT_ADAPTER]}"
    # Load in 4-bit as in Unsloth's own notebooks: a 16-bit 8B model does not fit on one T4.
    # The GGUF save merges the adapter into 16-bit weights before converting.
    model, tok = FastLanguageModel.from_pretrained(model_name=adapter_repo, max_seq_length=MAX_SEQ,
                                                   load_in_4bit=True, token=HF_TOKEN)
    os.makedirs(SCRATCH, exist_ok=True)
    os.chdir(SCRATCH)
    model.push_to_hub_gguf(GGUF_REPO, tok, quantization_method=["q5_k_m"], token=HF_TOKEN)
    for name, text in OLLAMA_FILES.items():   # after the GGUF, so our model card replaces any default one
        api.upload_file(path_or_fileobj=text.replace("<hf-user>", HF_USER).encode("utf-8"),
                        path_in_repo=name, repo_id=GGUF_REPO)
    files = gguf_files(api)
    print("GGUF files:", files)
    assert any("q5_k_m" in f.lower() for f in files), "no Q5_K_M file uploaded; the repo stays private"
    if PUBLIC:
        if hasattr(api, "update_repo_settings"):
            api.update_repo_settings(GGUF_REPO, private=False)
        else:
            api.update_repo_visibility(GGUF_REPO, private=False)
    print("repo", GGUF_REPO, "is", "private" if api.model_info(GGUF_REPO).private else "PUBLIC")
    print(f"try it: ollama run hf.co/{GGUF_REPO}:Q5_K_M")
    for q in EXTRA_QUANTS:
        shutil.rmtree(SCRATCH, ignore_errors=True); os.makedirs(SCRATCH); os.chdir(SCRATCH)  # free the disk
        try:
            model.push_to_hub_gguf(GGUF_REPO, tok, quantization_method=[q], token=HF_TOKEN)
            print("added", q)
        except Exception as e:
            print(f"skipped {q}: {e!r}")
    print("GGUF files:", gguf_files(api))
""")
md("""
## Repair: model card, Modelfile, thinking off

1. Small files first, so they are fixed even if a GGUF step fails: the model card and Ollama's files
   are uploaded again (the Q8_0 export had replaced the card with Unsloth's default), and Unsloth's
   `Modelfile` (temperature 0.6, no system prompt) is deleted.
2. Each GGUF is downloaded, its chat template patched so thinking is always off, checked, and
   uploaded under the same name. Already-patched files are skipped.
""")
code("# Copied verbatim from scripts/think_off.py (a repo test checks they match).\n" + THINK_OFF_SRC)
code("""
if EXPORT or REPAIR:
    !pip install -q gguf
    import subprocess, sys
    from gguf import GGUFReader
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=HF_TOKEN)

    def chat_template(path):
        field = GGUFReader(path).fields["tokenizer.chat_template"]
        return bytes(field.parts[field.data[0]]).decode("utf-8")

    # 1. The model card and Ollama's files; remove Unsloth's Modelfile.
    for name, text in OLLAMA_FILES.items():
        api.upload_file(path_or_fileobj=text.replace("<hf-user>", HF_USER).encode("utf-8"),
                        path_in_repo=name, repo_id=GGUF_REPO)
    if "Modelfile" in api.list_repo_files(GGUF_REPO):
        api.delete_file("Modelfile", repo_id=GGUF_REPO)
    print("model card restored; files now:", api.list_repo_files(GGUF_REPO))

    # 2. Thinking off inside each GGUF.
    os.makedirs(SCRATCH, exist_ok=True)
    for name in gguf_files(api):
        local = hf_hub_download(GGUF_REPO, name, token=HF_TOKEN, local_dir=SCRATCH)
        old = chat_template(local)
        new = thinking_off(old)
        if new == old:
            print(name, "already has thinking off"); os.remove(local); continue
        jinja, fixed = f"{SCRATCH}/chat_template.jinja", f"{SCRATCH}/fixed.gguf"
        with open(jinja, "w", encoding="utf-8") as f:
            f.write(new)
        subprocess.run([sys.executable, "-m", "gguf.scripts.gguf_new_metadata", local, fixed,
                        "--chat-template-file", jinja, "--force"], check=True)
        assert chat_template(fixed) == new, "patched template did not stick"
        api.upload_file(path_or_fileobj=fixed, path_in_repo=name, repo_id=GGUF_REPO)
        print(name, "now has thinking off")
        os.remove(local); os.remove(fixed)
    print("repo", GGUF_REPO, "is", "private" if api.model_info(GGUF_REPO).private else "PUBLIC")
    print("files:", api.list_repo_files(GGUF_REPO))
""")


def write(path):
    nb = {"cells": [dict(c, source=c["source"].splitlines(keepends=True)) for c in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    Path(path).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write(sys.argv[1])
    print("wrote", sys.argv[1], len(cells), "cells")
