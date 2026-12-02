"""Writes notebooks/generate_export.ipynb (outputs cleared).

  python -m notebooks.make_generate_nb notebooks/generate_export.ipynb

The prompts and decoding helpers are copied in from scripts/; tests check the notebook matches.
"""
import json
import sys
from pathlib import Path

from scripts.prompts import SYSTEM_PROMPT

SAMPLING_SRC = (Path(__file__).resolve().parents[1] / "scripts" / "sampling.py").read_text(encoding="utf-8")

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Runyon bot: test stories and GGUF export on Kaggle

1. **Generate:** the 6 test premises with the **base** Qwen3-8B, then with each fine-tuned adapter
   in `ADAPTERS`. Settings are identical and each premise gets the same seed, so the comparison is
   fair. Stories are saved to `/kaggle/working/outputs/{base,v1,v2}/t*.md`, and the per-story lines
   to `outputs/generation_log.txt`; everything is zipped into `outputs.zip` at the end.
2. **Export** (set `EXPORT = True`, in its own session): merge the chosen adapter, convert to GGUF
   Q5_K_M and Q8_0, and upload to a **private** Hugging Face repo.

**Before running:**
- **Accelerator:** GPU T4 x2 (Unsloth does not support the P100 well).
- **Internet:** On.
- **Input:** your private `runyon-training-data-v2` dataset (it contains `test_premises.jsonl`).
- **Secret:** `HF_TOKEN`.
""")
code("""
# ---- CONFIG ----
GENERATE       = True
EXPORT         = False           # needs ~30 GB of scratch disk; run in its own session
BASE_MODEL     = "unsloth/Qwen3-8B"
ADAPTERS       = {"v1": "runyon-qwen3-8b-lora",       # first training run
                  "v2": "runyon-qwen3-8b-lora-v2"}    # retrain: whole stories x2, no continuations
EXPORT_ADAPTER = "v2"            # which adapter to export; set after scoring
GGUF_NAME      = "runyon-qwen3-8b-gguf"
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
## Export to GGUF (private repo)

The merged 16-bit model is about 16 GB, so the work happens in `SCRATCH`, not `/kaggle/working`.
Set `EXPORT_ADAPTER` to the adapter that scored best, and check free disk space first.
""")
code("""
if EXPORT:
    !df -h /kaggle/tmp /kaggle/working | cat
    from huggingface_hub import create_repo
    create_repo(GGUF_REPO, private=True, exist_ok=True, token=HF_TOKEN)
    adapter_repo = f"{HF_USER}/{ADAPTERS[EXPORT_ADAPTER]}"
    model, tok = FastLanguageModel.from_pretrained(model_name=adapter_repo, max_seq_length=MAX_SEQ,
                                                   load_in_4bit=False, token=HF_TOKEN)
    os.makedirs(SCRATCH, exist_ok=True)
    os.chdir(SCRATCH)
    model.push_to_hub_gguf(GGUF_REPO, tok, quantization_method=["q5_k_m", "q8_0"], token=HF_TOKEN)
    print("uploaded GGUF files from", adapter_repo, "to private repo", GGUF_REPO)
""")


def write(path):
    nb = {"cells": [dict(c, source=c["source"].splitlines(keepends=True)) for c in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    Path(path).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write(sys.argv[1])
    print("wrote", sys.argv[1], len(cells), "cells")
