# Runyon Bot — Design

Date: 2026-12-01
Status: draft, awaiting owner approval

## Intent

Build a privately held, fine-tuned open model that writes **complete, new short stories in Damon Runyon's voice** from a short premise the owner supplies (for example, "a horse player falls for a church singer"). Staying in character in a chat isn't the goal. The test is whether a story it writes reads as authentic Runyonese from start to finish.

The owner will write with the finished model on their own PC.

## Goals

- Given a premise, produce a full-length story (about 3,500–7,000 words, like the source stories) with:
  - first-person narration in the present tense, by a narrator who is a **bystander** to the action
  - no contractions, in narration or dialogue
  - Broadway slang of Runyon's era, and his guys and dolls
  - Runyon-style nicknames (Harry the Horse, Nicely-Nicely, Dave the Dude), not ordinary names
  - mock-formal politeness in the dialogue ("more than somewhat," "I will be greatly obliged")
  - an ending with an ironic twist
- An optional length hint in the prompt, for the occasional shorter piece.
- The finished model runs locally on the owner's PC.

## Non-goals

- A chat persona or Q&A bot.
- Publishing the dataset or model. Both stay private (see Constraints).
- Training a model from scratch.

## Anti-goals (it fails even if it technically works)

The owner's definite tells that it is **not** Runyon:
- contractions
- past-tense narration
- modern slang
- a narrator who isn't a bystander (the narrator drives the plot or is its hero)
- ordinary names instead of Runyon-style nicknames
- dialogue that loses his mock-formal politeness
- an ending without his ironic twist

Also a failure: **copying real Runyon passages verbatim**. It's a copyright problem and it means the model has memorized the text rather than learning the style.

## Constraints

- **Source text:** `Damon Runyon Omnibus.html` (Project Gutenberg Australia). It's **Latin-1 (ISO-8859-1)**, not UTF-8. Each story starts with an HTML heading. Ignore the PG Australia front matter, the section headings (MORE THAN SOMEWHAT, FURTHERMORE, TAKE IT EASY, THE END), the "CONTENTS" heading and the `Damon Runyon Omnibus_files/` folder. The PDF is only a backup.
- **The corpus is 45 stories, about 254,000 words.** Stories run about 3,500–6,800 words (Earthquake is the shortest; It Comes Up Mud and All Horse Players Die Broke are the longest at about 6,800). That's about 5,000–9,500 tokens per story, so whole-story training and generation need a context of roughly **10k tokens**.
- **Spelling:** this edition uses British spelling (about 98 British forms to 13 American). Convert it to **American spelling**, as Runyon published it. The owner approved this.
- **Contractions:** the source has only 4 (check them in context; they may be legitimate dialect). The "no contractions" check is therefore reliable.
- **Compute for training:** no NVIDIA GPU. Train on **Kaggle free tier** (about 30 GPU-hours a week, sessions up to 12 hours, T4 16 GB or P100 16 GB). If the results are weak, the owner may rent a bigger GPU later, so the training notebook should port to a rented GPU with only config changes (model name, batch size, sequence length).
- **Local hardware for running the model:** Windows 11, AMD Ryzen AI 9 HX PRO 370 with Radeon 890M integrated graphics, 88 GB of RAM. No CUDA. Local inference uses a GGUF model via llama.cpp or LM Studio (Vulkan backend).
- **Copyright and privacy:** the stories are public domain in Australia, but most were first published in 1931 or later and are **still under US copyright**. The training dataset (Kaggle) and the model (Hugging Face) must be **private**. Generated training data must not be committed to a public place.
  - **Owner's decision:** the GitHub repo `KGSUCF/DamonRunyonBot` stays **public** (the owner's professor reviews it), but holds only code, notebooks, the write-up, and hand-picked sample generated stories in `samples/`. Only the source text, training data and model stay private. Before a sample goes public, it must pass the copying check (no long verbatim runs from the source), so `samples/` never leaks the copyrighted text. The source text (HTML, PDF, `_files/`) and all training data never go in it. They're git-ignored, and the repo history was rebuilt to remove the earlier commits of the source files. The source text and training data live only on the owner's PC and in **private** Kaggle datasets (and a private HF repo if needed).

## Approaches considered

How the 45 stories become training examples:

- **A. Whole stories only:** 45 premise → full-story examples. It's the simplest option and an exact match for the goal. But 45 examples is very few: either the voice comes through weakly or the model memorizes and reproduces passages.
- **B. Whole stories plus scene-sized examples. Chosen.** The 45 whole-story examples teach overall structure (bystander setup, build, twist). A few hundred shorter examples cut from the same stories soak the model in the voice:
  - continuation: "here is the story so far, write the next part"
  - scene: "write a scene where…"

  It takes one training run and fits Kaggle.
- **C. Two passes.** First train on the raw text, then do a second run for premise → story. It can give a strong voice, but it means two runs, more GPU hours and more things to go wrong. Renting a bigger GPU is a cheaper fix if B falls short.

**The owner picked B** because it gets the most voice practice out of a small corpus while still teaching whole-story structure, all in one Kaggle run.

## Decided by the owner

- Approach B.
- Kaggle for training (rather than Colab), and a model of about 8 billion parameters.
- American spelling.
- Run the finished model locally on the owner's PC, if possible.
- Dataset and model stay private.
- **Claude drafts the 45 whole-story premises, and the owner reviews and edits all 45.** Scene and continuation prompts are generated automatically; the owner spot-checks a sample rather than editing them all.

## The design

### 1. Extracting and cleaning the text

- Read the HTML as Latin-1. Split it into stories on the heading tags, keeping only the 45 story titles listed in CONTENTS.
- Convert HTML to plain text, keeping paragraph breaks. Normalize characters to UTF-8 output (curly quotes, dashes, and so on). Normalize quotes to one consistent style.
- Remove page artifacts: page numbers, footnote markers, stray headings.
- Convert British spelling to American with an **explicit, reviewed word list** (colour→color, honour→honor, humour→humor, favour→favor, grey→gray, -ise→-ize only for listed words, and so on), not a blanket rule. Save a diff report of every substitution for review. Don't change titles inside quoted dialogue dialect.
- Output: `data/stories/NN-slug.txt` (one per story) and `data/stories.jsonl` (title, text, word count).

### 2. Premises (whole-story prompts)

- Claude drafts one premise per story: 1–3 sentences, in plain modern English, in the form a user would type it. It should describe the setup and main characters, but **not give away the twist**. The model has to learn to invent the twist, and the owner's real prompts won't contain one.
- Store them in `data/premises.jsonl` (`story_id`, `title`, `premise`). The owner edits this file directly.
- Some premises (about a third) also carry a length hint such as "about 4,000 words," using the real story's word count rounded, so that hints work at inference time.

### 3. Scene and continuation examples

- Split each story into **scenes** at natural breaks: paragraph boundaries, aiming at about 600–1,500 words. Never split mid-paragraph.
- For each scene, build two kinds of examples:
  - **Scene example:** prompt = a 1–2 sentence scene description (generated by Claude in this session; no API key or extra cost), plus the names of the characters who appear. Response = the scene text.
  - **Continuation example:** prompt = the story's premise + the preceding text (truncated from the front to about 2,500 tokens) + "continue the story." Response = the next scene.
- Expected volume: about 45 stories × ~5 scenes × 2 ≈ 400–500 examples, plus the 45 whole-story examples.
- Store them in `data/scenes.jsonl`. The owner spot-checks a random sample of about 20 scene prompts.

### 4. Training-data format

- Chat format (system / user / assistant) using the base model's own chat template.
- **One fixed system prompt** that's also used at inference, roughly: "You are a storyteller who writes in the voice of Damon Runyon: first person, present tense, no contractions, a narrator who is a bystander, Broadway guys and dolls with Runyon nicknames, mock-formal politeness, and an ironic twist at the end."
- Hold out about 5% of the scene and continuation examples as a validation set, to watch for overfitting. All 45 whole stories stay in training (there are too few to hold any out). Freshly written premises test generalization instead (see Evaluation).
- Output: `data/train.jsonl`, `data/val.jsonl`. Upload as a **private Kaggle dataset**.

### 5. Base model and training

- **Base model (Claude's call):** an instruct model of about 8 billion parameters, good at long-form English prose, supported by Unsloth, with a context of at least 16k. The default is **Llama 3.1 8B Instruct**. At build time, check whether a newer ~8B instruct model with a strong creative-writing reputation and Unsloth support is available, and prefer that if so. Avoid models whose "thinking" mode would pollute output, or turn it off.
- **Method:** QLoRA (4-bit base + LoRA adapters) with **Unsloth** in a Kaggle notebook, on one T4 or P100.
- **Starting hyperparameters (builder tunes them):** LoRA rank 32–64 on all attention and MLP projections; learning rate about 1e-4 to 2e-4; 2–3 epochs; max sequence length about 10,240 so the longest whole stories fit; gradient checkpointing on; loss only on the assistant (story) tokens.
- If 10k context won't fit in T4 memory, fall back to 8,192 and leave out of the whole-story set the few stories that don't fit. They still contribute scenes.
- Save LoRA checkpoints at each epoch to the Kaggle output, so a 12-hour session timeout doesn't lose work. Keep the notebook config in one cell so it moves to a rented GPU easily.
- Push the adapter and the merged model to a **private Hugging Face repo**.

### 6. Running it on the owner's PC

- Merge the LoRA into the base and convert to **GGUF**: Q5_K_M as the default, plus Q8_0 for best quality (88 GB of RAM handles either easily). Unsloth's GGUF export or llama.cpp's conversion script both work.
- Run in **LM Studio** (Vulkan, using the 890M) or llama.cpp's `llama-cli`/`llama-server`. Context of at least 12k. Use the same system prompt as in training.
- Estimated speed: about 8–15 tokens per second, so a full story takes roughly 10–15 minutes. Not measured yet.
- Provide a short usage guide (`docs/running-locally.md`): which file to download from the private HF repo, the LM Studio settings (system prompt, temperature about 0.8, repeat penalty about 1.1, max tokens about 10k), and a sample prompt.

### 7. Evaluation

- **A test set of about 10 fresh premises** that don't match any real story. Claude drafts them, and the owner can add their own.
- **Automatic checks** (`eval/check_style.py`) on each generated story:
  - contractions: count, target 0
  - past-tense narration: share of past-tense verbs **in narration outside quotation marks** (spaCy tags), compared with the real stories' baseline
  - modern slang: hits against a list of post-1940s words and phrases ("okay," "cool," "awesome," "dude," "guy" in the modern plural sense is fine, and so on)
  - **copying:** any sequence of 12 or more words shared with the source corpus is flagged, as is the share of 8-word sequences that overlap. Runyon's recurring stock phrases ("more than somewhat," "a guy by the name of") are on an allow-list.
  - nicknames: a rough count of "X the Y"-style and Runyonesque names
- **Read-through rubric** (the owner and Claude): bystander narrator, mock-formal politeness, ironic twist, and overall "would I believe Runyon wrote this?", each scored 1–5.
- Compare the **base model with no fine-tuning** (same system prompt) against the fine-tuned model on the same premises, so the improvement is visible.

## Repository layout

```
scripts/          extraction, cleaning, spelling, scene splitting, dataset building (Python)
notebooks/        Kaggle training notebook, GGUF export notebook
eval/             check_style.py, test premises, rubric
docs/             this design, running-locally.md, kaggle-setup.md
samples/          PUBLIC, for the owner's professor to review:
                    stories/   hand-picked generated stories (with their premises and eval scores)
                    writeup.md the project write-up: method, evaluation results, base vs fine-tuned comparison
data/             generated text and datasets — git-ignored, never committed
```

The source HTML, PDF and `_files/` sit in the repo folder on the owner's PC but are git-ignored, as are `data/`, `outputs/`, `checkpoints/`, `models/`, `eval/runs/` and model weight files.

### Getting data into Kaggle

- **Source dataset (private):** `runyon-omnibus-source`, holding the HTML and `_files/`. The owner uploads it through the Kaggle website (step-by-step in `docs/kaggle-setup.md`). It's kept as a record and as an input should we ever want to rebuild the data on Kaggle.
- **Training dataset (private):** `runyon-training-data`, holding `train.jsonl` and `val.jsonl`, built locally by the scripts. Uploaded with the Kaggle CLI (`kaggle datasets create` / `version`). The `dataset-metadata.json` is generated into the git-ignored `data/` folder, so the dataset id and username stay out of the public repo.
- The training notebook attaches the training dataset as an input. Hugging Face access uses a token stored as a **Kaggle secret** (`HF_TOKEN`), never in the notebook.
- **Model:** private HF repo (for example `<hf-user>/runyon-8b-lora` and `-gguf`).

## Left to the builder

- Exact cleaning rules and the spelling word list (subject to the diff review).
- Scene-boundary heuristics and the exact scene and continuation counts.
- The final base model choice (within the criteria above), and hyperparameter tuning.
- The exact slang list and the past-tense measurement method.
