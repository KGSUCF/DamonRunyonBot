# Runyon Bot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune Qwen3-8B (thinking off) on Kaggle so it writes complete, new Damon Runyon–style stories from a premise with a length hint, then run it locally as GGUF and publish a write-up with samples.

**Architecture:** Local Python scripts turn the Latin-1 Omnibus HTML into cleaned, American-spelled stories, then into chat-format training examples (47 whole stories plus about 235 scene or continuation examples, each with a length hint). The examples go to a private Kaggle dataset. Kaggle notebooks run QLoRA training with Unsloth, generate the test stories (base and fine-tuned), and export GGUF to a private Hugging Face repo. A local style checker scores the outputs against the success criteria.

**Tech Stack:**
- Local: Python 3.14, standard library (`html.parser`, `re`, `json`), pytest, kaggle CLI, in `.venv`
- Kaggle: Unsloth, TRL, transformers, Qwen3-8B
- PC: llama.cpp GGUF in LM Studio (Vulkan)

**Spec:** `docs/superpowers/specs/2026-12-01-runyon-bot-design.md`

## Global Constraints

- **Source:** `Damon Runyon Omnibus.html`, read as **Latin-1** (`encoding="latin-1"`). Stories are `<h3>` headings with `<p>` paragraphs. `<h2>` headings are sections (skip them), and the text stops at `<h2>THE END</h2>`. Keep `<blockquote>` song lyrics as paragraphs.
- **Exactly 47 stories**, in CONTENTS order, with ids 1–47.
- **Never commit** source text, anything under `data/`, model weights, `kaggle.json`, or generated stories outside `samples/`. Tests use **synthetic fixtures only**; tests that need the real HTML are skipped when it's absent.
- **Spelling:** convert British to American using only the reviewed map `scripts/spelling_map.tsv`, and write every change to `data/reports/spelling_changes.tsv`.
- **Dialogue quotes:** convert the source's single-quote dialogue to double quotes, leaving apostrophes alone.
- **Base model:** `unsloth/Qwen3-8B` (4-bit for training), with `enable_thinking=False` in the chat template for training and generation. No `<think>` content anywhere.
- **Length hint on every prompt:** "about N words," with N = word count rounded to the nearest 100. **The test premises use "about 3,500 words."**
- **Each scene is used in only one format,** alternating scene and continuation by scene index. Continuation context is the preceding text, cut from the front to at most 2,500 tokens (about 1,850 words).
- **Training:** LoRA rank 32 on all attention and MLP projections; learning rate 1.5e-4; **2 epochs**; max sequence length 10,240 (fallback 8,192, dropping whole stories that are too long); loss on the assistant tokens only; a checkpoint saved every epoch.
- **Validation:** 5% of the scene/continuation examples, seed 1926. All 47 whole stories stay in training.
- **Success marks:**
  - 0 contractions outside song lyrics
  - present-tense share within 0.10 of the corpus baseline
  - no copied run of 12 or more words
  - read-through average of at least 3.5/5, above the base model
  - length within ±20% of the hint
- **Deadline:** Dec 4, 2026. **Budget:** $0.

## Review Focus

1. **Apostrophes misread as quote marks:** "Hymie's," "o'clock," "'em," and a quotation that runs across several paragraphs (an opening quote with no closing quote until a later paragraph). A wrong conversion puts the wrong text inside quotes, and the tense check, which only looks at narration outside quotes, breaks. Covered by tests in Task 1.
2. **Spelling replacements touching other words:** for example "colour" inside "colourful," capitalized forms, "Honour" at the start of a sentence. Words not in the map must never change. Covered by tests in Task 2.
3. **A story with fewer than 2 scenes, or one very long paragraph:** the splitter must still return whole paragraphs with no empty scenes. Covered by tests in Task 4.
4. **A whole story too long for the sequence limit:** the builder must leave it out of the whole-story set and say so, not cut it off silently. Covered by tests in Task 5.
5. **A model output that includes `<think>` tags or a title line:** the checker strips a leading title and any `<think>…</think>` before scoring, and reports that it did. Covered by tests in Task 6.

---

## File map

| File | Responsibility |
|---|---|
| `requirements.txt` | Local dependencies: pytest, kaggle |
| `scripts/extract.py` | Turn the HTML into a list of `Story` objects, and write `data/stories/` and `data/stories.jsonl` |
| `scripts/spelling.py`, `scripts/spelling_map.tsv` | British-to-American conversion and the change report |
| `scripts/prompts.py` | The system prompt and every prompt template (shared with the notebooks) |
| `scripts/scenes.py` | Split a story into scenes at paragraph boundaries |
| `scripts/build_dataset.py` | Build the examples, split train and validation, write the Kaggle dataset folder |
| `eval/check_style.py` | Automatic style and copying checks |
| `eval/test_premises.jsonl` | The 6 test premises (public; original text) |
| `eval/rubric.md` | The read-through rubric |
| `notebooks/train.ipynb` | Kaggle: QLoRA training and push of the adapter to private HF |
| `notebooks/generate_export.ipynb` | Kaggle: generate test stories with the base and fine-tuned models; GGUF export to private HF |
| `docs/kaggle-setup.md`, `docs/running-locally.md` | Owner instructions |
| `samples/writeup.md`, `samples/stories/*.md` | Public deliverables |
| `tests/` | pytest, with synthetic fixtures only |
| `data/premises.jsonl`, `data/scene_prompts.jsonl` | Written by Claude, git-ignored |

---

### Task 1: Extraction and quote normalization

**Files:**
- Create: `requirements.txt`, `scripts/__init__.py`, `scripts/extract.py`, `tests/test_extract.py`, `tests/fixtures/mini_omnibus.html`

**Interfaces:**
- Produces:
  - `@dataclass Story(id: int, title: str, slug: str, paragraphs: list[str])`, plus `text` (paragraphs joined by `"\n\n"`) and `words` (whitespace token count)
  - `extract_stories(html: str) -> list[Story]`
  - `normalize_quotes(paragraphs: list[str]) -> list[str]`
  - `slugify(title: str) -> str`
  - `write_outputs(stories: list[Story], out_dir: Path) -> None`, which writes `out_dir/stories/{id:02d}-{slug}.txt` and `out_dir/stories.jsonl` with the keys `id, title, slug, text, words`
  - CLI: `python -m scripts.extract "Damon Runyon Omnibus.html" data`

- [ ] **Step 1:** Create `.venv` and install `requirements.txt`. Run `.venv\Scripts\python -m pytest --version`; it should print a version.
- [ ] **Step 2: Write the fixture and the failing tests.** The fixture is a small HTML file in the same shape as the real one: front matter, a CONTENTS list linking 2 stories, an `<h2>` section, 2 `<h3>` stories with `<p>` and `<i>` and `&nbsp;`, a `<blockquote>`, `<h2>THE END</h2>`, and the footer. Tests:
  - `test_extracts_only_stories_in_order`: 2 stories, titles in order, ids 1 and 2.
  - `test_drops_front_matter_and_footer`: no "Gutenberg" text in any paragraph.
  - `test_html_entities_and_inline_tags`: `&nbsp;` becomes a space, `<i>x</i>` becomes `x`, and whitespace inside a paragraph collapses to single spaces.
  - `test_blockquote_kept_as_paragraph`
  - `test_normalize_quotes`:
    - `"'No,' Solly says, 'I do not.'"` becomes `'"No," Solly says, "I do not."'`
    - `"Hymie's ever-loving"` is unchanged
    - `"at four o'clock"` is unchanged
    - `"'Well,' he says, 'it is ten o'clock.'"` becomes `'"Well," he says, "it is ten o\'clock."'`
  - `test_multi_paragraph_quote`: `["'First part.", "'Second part.'"]` becomes `['"First part.', '"Second part."']`
  - `test_real_file_has_47_stories`: skipped if the HTML is absent. It checks 47 stories, `stories[0].title == "Breach of Promise"`, `stories[-1].title == "All Horse Players Die Broke"`, a total word count between 240,000 and 260,000, and zero `'` characters used as quote marks. In other words, every remaining `'` sits between letters or matches the apostrophe allow-list (`'em`, `'til`, `goin'`, plural possessive `s'`).
- [ ] **Step 3:** Run `.venv\Scripts\python -m pytest tests/test_extract.py -v`. It should fail (import error).
- [ ] **Step 4: Implement** with `html.parser.HTMLParser`. Collect `h2`/`h3`/`p`/`blockquote` text in document order. Story titles come from the `<h3>` text. Stop at the `h2` whose text is `THE END`. Ignore everything before the first `h3`.
  - **Quote rule:** an opening `'` comes at the start of the paragraph or after whitespace, `(` or `—`, and is followed by a letter, digit or `.`. A closing `'` comes after `[.,!?;:—-]` and is followed by whitespace, the end of the paragraph, or punctuation. Apply the allow-list (`'em`, `'til`, `'cause`, `'n'`) before the rule.
  - **Across paragraphs:** a paragraph that opens a quote without closing it starts the next paragraph inside the quote (the British convention). That's fine, because the next paragraph's own opening `'` is converted on its own.
- [ ] **Step 5:** Run the tests. They should all pass, including the real-file test on the owner's PC.
- [ ] **Step 6:** Run the CLI. Check that `data/stories.jsonl` has 47 lines, and print a per-story word-count table.
- [ ] **Step 7: Commit** the scripts, tests, fixture and `requirements.txt` (not `data/`).

### Task 2: American spelling

**Files:**
- Create: `scripts/spelling.py`, `scripts/spelling_map.tsv`, `tests/test_spelling.py`
- Modify: `scripts/extract.py`, so `write_outputs` applies `americanize` and writes the report

**Interfaces:**
- Produces:
  - `load_map(path: Path) -> tuple[dict[str, str], list[str]]`, giving lowercase British to American, plus protected phrases (TSV lines starting with `!`, such as "Rockville Centre")
  - `americanize(text: str, mapping: dict[str, str], protected: list[str]) -> tuple[str, list[tuple[str, str]]]`, returning the new text and a list of (old, new) pairs
  - In `scripts/extract.py`: `americanize_stories(stories) -> list[(id, title, old, new)]`, which also converts titles and rebuilds slugs ("Sense of Humor", "A Very Honorable Guy")

- [ ] **Step 1: Write the failing tests:**
  - `test_basic`: "colour" becomes "color"
  - `test_case_preserved`: "Honour" becomes "Honor"; "HONOUR" becomes "HONOR"
  - `test_whole_words_only`: map {"colour": "color"}; "colourful" is unchanged unless "colourful" is itself in the map
  - `test_unmapped_untouched`: "glamour" is unchanged when it isn't in the map
  - `test_report_lists_changes`
- [ ] **Step 2:** Run the tests. They should fail.
- [ ] **Step 3: Implement** with a word-boundary regex built from the map's keys (longest first), keeping the original case pattern.
  - **Build the map** from the real corpus. List every token matching `our\b|ise[ds]?\b|isation|yse|tre\b|ogue|grey|cheque|kerb|gaol|tyre|pyjama` and similar patterns, then keep only true British forms.
  - **Keep as is:** words that are the same in American (for example "promise," "surprise," "advertise," "exercise," "otherwise," "theatre" in proper names such as "Hippodrome Theatre," "Our"), and slang.
  - **Note in a `# comment` line** at the top of the TSV that it was reviewed.
- [ ] **Step 4:** Run the tests. They should pass.
- [ ] **Step 5:** Re-run the extraction CLI. Open `data/reports/spelling_changes.tsv`, give the counts per word, and check there are no false positives.
- [ ] **Step 6: Commit.**

### Task 3: Premises (Claude-written; owner reviews tonight)

**Files:**
- Create: `scripts/prompts.py`, `scripts/digest.py`, `tests/test_prompts.py`, `data/premises.jsonl` (git-ignored), `data/reports/digests/NN.txt`

**Interfaces:**
- Produces, from `prompts.py`:
  - `SYSTEM_PROMPT: str`. The exact text: "You are a storyteller who writes in the voice of Damon Runyon. Narrate in the first person and the present tense, as a Broadway bystander who sees the action rather than drives it. Never use contractions. Use Broadway slang of the 1930s, guys and dolls with Runyon-style nicknames, mock-formal politeness in the dialogue, and end with an ironic twist."
  - `round_words(n: int) -> int`, to the nearest 100, minimum 100
  - `story_prompt(premise: str, words: int) -> str`, giving `f"Write a story in Runyon's voice. Premise: {premise} Length: about {round_words(words):,} words."`
  - `scene_prompt(description: str, characters: list[str], words: int) -> str`
  - `continuation_prompt(premise: str, prior_text: str, words: int) -> str`
- Also `data/premises.jsonl` rows: `{"id": int, "title": str, "premise": str}`. 1–3 sentences each, in plain modern English, naming the main characters with their nicknames, and **not giving away the twist**.

- [ ] **Step 1: Write the failing tests.**
  - `round_words(3534) == 3500`; `round_words(6823) == 6800`; `round_words(40) == 100`
  - `story_prompt("X.", 3534)` ends with `"Length: about 3,500 words."`
  - `SYSTEM_PROMPT` contains "present tense" and "contractions"
  - `test_premises_file_valid` (skipped if absent): 47 rows, ids 1–47, every premise between 15 and 90 words, and no contractions
- [ ] **Step 2:** Run them; they fail. Implement `prompts.py`; the tests pass except the premises test.
- [ ] **Step 3: Write the digests.** `scripts/digest.py` writes, per story, the first 900 words, the last 150 words (so Claude knows the twist in order to *avoid* it), and the 15 most frequent capitalized name phrases.
- [ ] **Step 4: Draft the premises.** Claude reads the digests in batches of about 9 and writes `data/premises.jsonl`.
- [ ] **Step 5:** Run the tests. They should pass. Then write `data/reports/premises_review.md` (title, word count, premise), a readable file for the owner to edit.
- [ ] **Step 6: Commit** the code only, then send the owner the review file path.

### Task 4: Scene splitting and scene prompts

**Files:**
- Create: `scripts/scenes.py`, `tests/test_scenes.py`, `data/scenes.jsonl`, `data/scene_prompts.jsonl` (git-ignored)

**Interfaces:**
- Produces:
  - `split_scenes(paragraphs: list[str], min_words: int = 600, max_words: int = 1500) -> list[list[str]]`
  - `data/scenes.jsonl` rows: `{story_id, scene_idx, text, words}`
  - `data/scene_prompts.jsonl` rows: `{story_id, scene_idx, description, characters: [str]}`

- [ ] **Step 1: Write the failing tests:**
  - All paragraphs are kept in order (concatenating the scenes gives back the input).
  - No scene is empty.
  - Every scene has at least `min_words` words, except possibly the last, which merges into the previous one if it's under half of `min_words`.
  - A single paragraph longer than `max_words` becomes its own scene.
  - A 300-word story gives exactly 1 scene.
- [ ] **Step 2:** Run them; they fail. Implement greedily: build up paragraphs; close a scene when it reaches `min_words` and the next paragraph would push it past `max_words`, or when it reaches the target of about 1,000 words and the paragraph ends with narration (not in the middle of a quote). Run the tests; they pass.
- [ ] **Step 3:** Write `data/scenes.jsonl`. Expect about 235 scenes. Report the count and the minimum, median and maximum word counts.
- [ ] **Step 4: Write the scene prompts.** Claude reads the scenes in batches by story and writes the descriptions and character lists. This is the largest reading job: about 254,000 words. It's split by stories into parallel batches. The description is 1–2 sentences of plain English, and it must not quote the scene.
- [ ] **Step 5:** Validate: every scene has a prompt, descriptions are 8–60 words, and none shares an 8-word run with its scene. Write `data/reports/scene_prompt_sample.md` with 20 random rows (seed 1926) for the owner to spot-check.
- [ ] **Step 6: Commit** the code.

### Task 5: Dataset build and Kaggle upload

**Files:**
- Create: `scripts/build_dataset.py`, `tests/test_build_dataset.py`, `docs/kaggle-setup.md`

**Interfaces:**
- Consumes: `Story`, the `prompts.py` functions, the scenes and scene prompts, and the premises.
- Produces:
  - `build_examples(stories, premises, scenes, scene_prompts, max_story_words: int | None) -> tuple[list[dict], list[str]]`, where each input is a list of JSONL records as written by the earlier tasks (stories: `id, title, text, words`). It returns the examples and the titles it left out. Each example is `{"kind": "story"|"scene"|"continuation", "story_id", "messages": [system, user, assistant]}`.
  - `split_train_val(examples, val_frac=0.05, seed=1926) -> tuple[list, list]`. Only scene and continuation examples can land in validation.
  - CLI: `python -m scripts.build_dataset data --kaggle-user <user>`. It writes `data/kaggle/train.jsonl`, `val.jsonl`, and `dataset-metadata.json` with `"id": "<user>/runyon-training-data"` and `"isPrivate": true`.

- [ ] **Step 1: Write the failing tests** with fixture stories:
  - One example per story; scene index 0 is a scene example and index 1 is a continuation (alternating).
  - Continuation `prior_text` holds at most 1,850 words and is the *end* of the preceding text.
  - Every user message contains "Length: about".
  - Every system message equals `SYSTEM_PROMPT`.
  - A story over `max_story_words` is left out of `kind == "story"` and named in the left-out list.
  - Validation contains no `story` examples; the split is the same on every run.
  - The metadata has `isPrivate: true`.
- [ ] **Step 2:** Run them; they fail. Implement it, then run them again; they pass.
- [ ] **Step 3:** Build the real dataset. Report the counts per kind, the train/validation sizes, and the longest example in words (× 1.35 as a rough token count) against 10,240.
- [ ] **Step 4: Write `docs/kaggle-setup.md`.** It covers the source upload (zip, private), phone verification, the API token location, the HF write token saved as the Kaggle secret `HF_TOKEN`, and attaching the datasets to notebooks.
- [ ] **Step 5: Upload (after the owner has installed `kaggle.json`).** Run `.venv\Scripts\kaggle datasets create -p data/kaggle --dir-mode zip`, then `kaggle datasets list --mine` to show it's private.
- [ ] **Step 6: Commit.**

### Task 6: Style checker and test premises

**Files:**
- Create: `eval/check_style.py`, `eval/test_premises.jsonl`, `eval/rubric.md`, `tests/test_check_style.py`

**Interfaces:**
- Produces:
  - `clean_output(text: str) -> tuple[str, list[str]]`, which strips `<think>…</think>` and a leading title line and returns notes on what it stripped
  - `count_contractions(text: str) -> int`, ignoring lines that look like song lyrics, which aren't counted in generated text
  - `narration_tense(text: str) -> dict`, giving `{"present": int, "past": int, "present_share": float}`. It works on narration **outside double quotes**, using fixed marker lists: present (`is, are, says, has, does, goes, comes, sees, gets, takes, knows, thinks, wishes, figures`) and past (`was, were, said, had, did, went, came, saw, got, took, knew, thought, wished, figured`). **This replaces spaCy (my call, to keep dependencies light on Python 3.14).**
  - `modern_slang_hits(text: str) -> list[str]`, matching whole words, case-insensitive, from `MODERN_SLANG` in the module. Start with: okay, ok, cool, awesome, dude, vibe, totally, literally, yeah, gonna, wanna, gotta, hey guys, no way, super, like (as a filler is out of scope). A test asserts that **no** `MODERN_SLANG` entry appears in the corpus. Drop any entry that does.
  - `copy_report(text: str, corpus_text: str, long_n: int = 12, short_n: int = 8, allow: set[str] = STOCK_PHRASES) -> dict`, giving `{"long_runs": [str], "short_overlap": float}`
  - `nickname_count(text: str) -> int`, counting "X the Y" names and "-Nicely" style doubles
  - `score_story(text: str, hint_words: int, corpus_text: str, baseline_present_share: float) -> dict`, which combines all the checks with pass/fail per success mark
  - CLI: `python -m eval.check_style <dir_of_.md_outputs> --corpus data/stories.jsonl`, writing `eval/runs/<name>/scores.csv`

- [ ] **Step 1: Write the failing tests:**
  - `count_contractions("I do not know. It's late.") == 1`
  - `narration_tense('"I was there," he says. I am standing by.')` counts "says" as present and doesn't count "was"
  - `copy_report` on a text that contains a 12-word run from the corpus flags it; the stock phrase "more than somewhat" alone isn't flagged
  - `clean_output("<think>x</think>\n# Title\nBody")` returns `"Body"` with 2 notes
  - `score_story`: a hint of 3,500 with 2,700 words fails length, and 2,900 passes
- [ ] **Step 2:** Run them; they fail. Implement, then run them again; they pass.
- [ ] **Step 3:** Run `narration_tense` on the whole corpus and save the baseline `present_share` in `eval/baseline.json`. Run `count_contractions` on the corpus and expect 0.
- [ ] **Step 4: Write the test set and rubric.** `eval/test_premises.jsonl` has 6 original premises, each ending with "about 3,500 words," with no overlap with real story plots. `eval/rubric.md` has bystander narrator, mock-formal politeness, ironic twist, and believability, each scored 1–5 with anchor descriptions.
- [ ] **Step 5: Commit.**

### Task 7: Kaggle training notebook

**Files:**
- Create: `notebooks/train.ipynb`

**Interfaces:**
- Consumes:
  - The Kaggle dataset `<user>/runyon-training-data` (`train.jsonl`, `val.jsonl`)
  - The Kaggle secret `HF_TOKEN`
- Produces:
  - A private HF repo `<hf-user>/runyon-qwen3-8b-lora` holding the adapter at its best checkpoint
  - Kaggle output `checkpoints/epoch-{1,2}`

- [ ] **Step 1: Write the notebook cells:**
  - one CONFIG cell, with the values from Global Constraints
  - installing Unsloth
  - loading `unsloth/Qwen3-8B` in 4-bit with `max_seq_length`
  - applying the chat template with `enable_thinking=False`; assert that no rendered example contains `<think>` text with content (an empty think block from the template is stripped)
  - `train_on_responses_only`
  - SFTTrainer with an evaluation and checkpoint every epoch
  - pushing the adapter to the private HF repo
- [ ] **Step 2: Dry-run cell.** Set `MAX_STEPS=5` and `MAX_SEQ=10240`, and print the peak GPU memory. If it's out of memory, set the fallback to 8,192 and rebuild the dataset with `max_story_words` (Task 5 CLI flag).
- [ ] **Step 3:** The owner runs it on Kaggle (GPU T4 or P100, internet on, both datasets attached). Record the training and validation loss per epoch and the wall time.
- [ ] **Step 4: Commit** the notebook with outputs cleared.

### Task 8: Generation and GGUF export notebook

**Files:**
- Create: `notebooks/generate_export.ipynb`, `docs/running-locally.md`

**Interfaces:**
- Consumes:
  - the adapter repo
  - `eval/test_premises.jsonl`, uploaded alongside the training data
  - `SYSTEM_PROMPT` and `story_prompt`, copied verbatim into the notebook
- Produces:
  - Kaggle output `outputs/base/*.md` and `outputs/ft/*.md` (6 each)
  - a private HF repo `<hf-user>/runyon-qwen3-8b-gguf` with Q5_K_M and Q8_0

- [ ] **Step 1: Write the notebook cells.**
  - **Generation:** temperature 0.8, top_p 0.95, repetition penalty 1.1, max_new_tokens 7,000, `enable_thinking=False`, one fixed seed per premise. The base model runs first, then the adapter is loaded.
  - **Export:** merge the adapter, run `save_pretrained_gguf` for `q5_k_m` and `q8_0`, and push to the private repo.
- [ ] **Step 2:** Copy `eval/test_premises.jsonl` into `data/kaggle/`, then run `kaggle datasets version -p data/kaggle -m "add test premises" --dir-mode zip`. Expected: the new version appears and is still private.
- [ ] **Step 3:** The owner runs it. Download the outputs to `eval/runs/2026-12-02/`, which is git-ignored.
- [ ] **Step 4: Write `docs/running-locally.md`.** Cover LM Studio download/import of the Q5_K_M GGUF, the Vulkan runtime, context 12,288, the system prompt, temperature 0.8, repeat penalty 1.1, max tokens 7,000, thinking off, and a sample prompt.
- [ ] **Step 5: Commit.**

### Task 9: Evaluation, local demo, samples and write-up

**Files:**
- Create: `samples/writeup.md`, `samples/stories/*.md`

- [ ] **Step 1: Automatic checks.** Run `python -m eval.check_style eval/runs/2026-12-02/base` and `…/ft`, and record which marks each passes.
- [ ] **Step 2: Score the rubric.** Claude scores all 12 stories; the owner reads 2 (one base, one fine-tuned) and confirms or adjusts.
- [ ] **Step 3: Decide on an adjustment.** If a mark is missed and it's before the evening of Dec 3, make **one** adjustment run, choosing a single change from the evidence:
  - a copying failure: 1 epoch or rank 16
  - a weak voice: rank 64 or 3 epochs
  - missing the length: check the hint format
- [ ] **Step 4: Local demo.** Generate one story in LM Studio on the PC, and record tokens per second and total time.
- [ ] **Step 5: Choose the samples.** Pick fine-tuned stories that pass the copying check (and 1 base story for contrast). Each goes in `samples/stories/NN-slug.md` with its premise and score table.
- [ ] **Step 6: Write `samples/writeup.md`.** It covers:
  - the goal and why
  - the data pipeline (no source text quoted beyond short fair-use snippets)
  - the training setup
  - the success marks, with a base vs fine-tuned table
  - the read-through findings
  - the local performance
  - limitations and next steps, including what a bigger GPU or approach C would change
- [ ] **Step 7:** Before committing, run `copy_report` on every file in `samples/`. There must be 0 long runs. Then commit, and push after the owner approves.
