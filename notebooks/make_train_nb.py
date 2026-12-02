"""Writes notebooks/train.ipynb (outputs cleared).

  python -m notebooks.make_train_nb notebooks/train.ipynb
"""
import json
import sys
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Runyon bot: QLoRA training on Kaggle

Fine-tunes **Qwen3-8B (thinking off)** on a private training dataset with Unsloth.

- **v1** (`runyon-training-data`): 47 whole stories, 139 scenes, 116 continuations.
- **v2** (`runyon-training-data-v2`, the default): each whole story twice, plus the scenes, with no continuations.
  After v1, generated stories never reached an ending and sometimes opened mid-story.

**Before running:**
- **Accelerator:** GPU T4 x2 (Unsloth does not support the P100 well).
- **Internet:** On.
- **Input:** attach the private dataset named in `DATASET`.
- **Secret:** add `HF_TOKEN` (a Hugging Face write token) under Add-ons → Secrets.

Run the dry run first (`DRY_RUN = True`), then set it to `False` and run all cells.
""")
code("""
# ---- CONFIG: the only cell to edit (values from the design doc) ----
DRY_RUN       = True            # True: 5 steps to check memory; False: full training
DATASET       = "runyon-training-data-v2"
MODEL_NAME    = "unsloth/Qwen3-8B"
MAX_SEQ       = 10240           # fallback 8192 (then rebuild data with --max-story-words)
LORA_RANK     = 32
LORA_ALPHA    = 32
LEARNING_RATE = 1.5e-4
EPOCHS        = 2
BATCH_SIZE    = 1
GRAD_ACCUM    = 8
SEED          = 1926
HF_REPO_NAME  = "runyon-qwen3-8b-lora-v2"   # private repo under the HF_TOKEN's account (v1: runyon-qwen3-8b-lora)
OUT_DIR       = "/kaggle/working/checkpoints"
""")
code("""
%%capture
!pip install -q unsloth
""")
code("""
import glob, inspect, json, os
from collections import Counter
import torch
from kaggle_secrets import UserSecretsClient
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
from huggingface_hub import whoami
HF_REPO = f"{whoami(token=HF_TOKEN)['name']}/{HF_REPO_NAME}"   # username comes from the token
print("adapter repo:", HF_REPO)
print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GB")
""")
code("""
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME, max_seq_length=MAX_SEQ, load_in_4bit=True, dtype=None)
model = FastLanguageModel.get_peft_model(
    model, r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=SEED)
""")
md("""
## Render examples exactly as generation will see them

Each training text = the chat template's prompt (system + user, `add_generation_prompt=True`,
`enable_thinking=False`) + the story + end-of-turn. With thinking off, Qwen3's template ends
the prompt with an **empty** `<think></think>` block. That block is part of the prompt, so
the loss covers only the story.
""")
code("""
def find(name):
    hits = glob.glob(f"/kaggle/input/**/{DATASET}/**/{name}", recursive=True)
    assert len(hits) == 1, f"expected one {name} in the {DATASET} dataset, found {hits}"
    return hits[0]

def load(name):
    with open(find(name), encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def render(example):
    msgs = example["messages"]
    prompt = tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    assert prompt.rstrip().endswith("</think>"), "thinking block missing: check enable_thinking"
    think = prompt[prompt.rindex("<think>"):]
    assert think.replace("<think>", "").replace("</think>", "").strip() == "", "non-empty think block"
    return {"text": prompt + msgs[2]["content"] + "<|im_end|>\\n"}

train_rows, val_rows = load("train.jsonl"), load("val.jsonl")
print("train kinds:", dict(Counter(e["kind"] for e in train_rows)), "| val kinds:", dict(Counter(e["kind"] for e in val_rows)))
train_ds = Dataset.from_list([render(e) for e in train_rows])
val_ds = Dataset.from_list([render(e) for e in val_rows])

lengths = [len(tokenizer(t)["input_ids"]) for t in train_ds["text"]]
print(f"train {len(train_ds)}, val {len(val_ds)}; tokens: max {max(lengths):,}, "
      f"mean {sum(lengths) // len(lengths):,}; over MAX_SEQ: {sum(l > MAX_SEQ for l in lengths)}")
assert max(lengths) <= MAX_SEQ, "an example is too long: lower MAX_SEQ needs --max-story-words; see design"
print(train_ds[0]["text"][:600])
""")
code("""
# TRL renamed max_seq_length -> max_length; use whichever this version has.
params = inspect.signature(SFTConfig).parameters
seq_key = "max_seq_length" if "max_seq_length" in params else "max_length"

config = SFTConfig(
    output_dir=OUT_DIR, dataset_text_field="text", **{seq_key: MAX_SEQ},
    per_device_train_batch_size=BATCH_SIZE, gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS, max_steps=5 if DRY_RUN else -1,
    learning_rate=LEARNING_RATE, lr_scheduler_type="cosine", warmup_ratio=0.05,
    optim="adamw_8bit", weight_decay=0.01, seed=SEED,
    fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
    logging_steps=5, eval_strategy="no" if DRY_RUN else "epoch",
    save_strategy="no" if DRY_RUN else "epoch", save_total_limit=EPOCHS,
    load_best_model_at_end=not DRY_RUN, metric_for_best_model="eval_loss", greater_is_better=False,
    per_device_eval_batch_size=1, report_to="none")

# TRL also renamed tokenizer -> processing_class.
tok_key = "processing_class" if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters else "tokenizer"
trainer = SFTTrainer(model=model, train_dataset=train_ds, eval_dataset=val_ds, args=config,
                     **{tok_key: tokenizer})
trainer = train_on_responses_only(
    trainer, instruction_part="<|im_start|>user\\n",
    response_part="<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n")
""")
code("""
torch.cuda.reset_peak_memory_stats()
stats = trainer.train()
print(stats)
print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
for row in trainer.state.log_history:
    if "eval_loss" in row or "loss" in row:
        print({k: row[k] for k in ("epoch", "loss", "eval_loss") if k in row})
""")
md("""
## Push the adapters (full run only)

`load_best_model_at_end` reloads the epoch with the lowest validation loss, which goes to
`HF_REPO`. Each epoch's adapter also goes to its own private repo (`…-epoch1`, `…-epoch2`). The
design picks by copying rate too, so if the best-loss adapter copies too much, the other epoch can be
tested in the generation notebook without retraining.
""")
code("""
if DRY_RUN:
    print("Dry run finished. Note the peak memory above, then set DRY_RUN = False and run all.")
else:
    from huggingface_hub import HfApi
    model.push_to_hub(HF_REPO, token=HF_TOKEN, private=True)
    tokenizer.push_to_hub(HF_REPO, token=HF_TOKEN, private=True)
    print("pushed best adapter to private repo", HF_REPO)
    api = HfApi(token=HF_TOKEN)
    checkpoints = sorted(glob.glob(f"{OUT_DIR}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    for epoch, ckpt in enumerate(checkpoints, start=1):
        repo = f"{HF_REPO}-epoch{epoch}"
        api.create_repo(repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=ckpt, repo_id=repo,
                          ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*", "training_args.bin"])
        print(f"pushed {os.path.basename(ckpt)} (epoch {epoch}) to private repo", repo)
""")


def write(path):
    nb = {"cells": [dict(c, source=c["source"].splitlines(keepends=True)) for c in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    Path(path).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write(sys.argv[1])
    print("wrote", sys.argv[1], len(cells), "cells")
