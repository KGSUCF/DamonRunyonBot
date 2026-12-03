# Project status

A running log of where the project stands, newest entry first. Stories and
scores stay in `eval/runs/` (git-ignored); this file only summarizes them.

## 2026-12-03 (afternoon): repair done; release checked

- **Kaggle repair: succeeded.** Both GGUFs patched (thinking off by default), repo PUBLIC, our model
  card restored, and Unsloth's `Modelfile` deleted. The owner checked the card while logged out.
- **Re-test:** after `ollama pull`, `ollama run hf.co/kstrouseUCF/runyon-qwen3-8b-gguf:Q5_K_M`
  starts the story with no thinking.
- The repair wrote only to the GGUF repo; the private v1/v2 adapter repos are not touched by the
  notebook (owner to confirm in each repo's commit history).
- Local test copies (the `runyon-nothink` Ollama model and the 5.85 GB patched file) deleted.
- **More local-test findings** (owner), now in the write-up and model card:
  - An anachronistic premise (a Broadway guy with crypto money who forgets his password) was ignored:
    the story became a poker story with no crypto. The model falls back on its 1930s material.
  - The model sometimes names "Damon Runyon" in the story (locally, and in run 3 v1 t2, "Mr. Runyon";
    v1 t5 also has "Damon"). Runyon's narrator never names himself; the system prompt naming him is
    the likely cause.
- **Re-check with thinking off** (owner): two new premises, a banker who wants to give his money to
  an old lady and the crypto-password premise. Names held; the banker story's ending was interesting
  but not a solid Runyon twist; the crypto premise was again ignored.
- Model card: added a `/clear` between prompts tip. `samples/writeup.md` is complete.

## 2026-12-03: export done; local demo with Ollama

### Export
- `runyon-qwen3-8b-gguf` is public with `Qwen3-8B.Q5_K_M.gguf` and `Qwen3-8B.Q8_0.gguf`, plus Ollama's
  `params` and `system` files, which Ollama applied (temperature 0.8, repeat penalty 1.05 over 256
  tokens, 12,288 context, the training system prompt).
- **Problems found:**
  - **Thinking was on.** Ollama (0.40.16) ignored the repo's `template` file and used the Jinja template
    inside the GGUF (`template source: gguf_chat_template`). That template turns thinking off only when
    asked to, so Qwen3 thinks first. Ollama has no `think` parameter (`unknown parameter 'think'`), so the
    fix is to change the template inside the GGUF files themselves.
  - The Q8_0 step ran after our uploads, so Unsloth's default card replaced our `README.md`, and it added
    a `Modelfile` with other settings (temperature 0.6, no system prompt).

### Thinking-off fix: tested locally, then the Kaggle repair
- `ollama run … --think=false` (or `/set nothink`) works as a fallback: no thinking, the story starts at once.
- **Patched GGUF, local test: passed.** A copy of the Q5_K_M file with the template patched by
  `scripts/think_off.py` (the empty think block always added) wrote the story at once, with no thinking,
  through both the API and `ollama run` with no flags. Ollama still lists "thinking" as a capability;
  that is harmless.
- **Speed on the owner's PC:** 12 tokens a second, `100% GPU` (Radeon 890M), so a 3,500-word story
  (about 4,500 tokens) takes about 6 to 7 minutes.
- `generate_export.ipynb` now has `REPAIR = True`. It re-uploads the card (with the `/set nothink`
  tip) and Ollama's files, deletes Unsloth's `Modelfile`, then patches and re-uploads both GGUFs.

### Local demo (owner's PC, Ollama, Q5_K_M, repeat penalty 1.05)
- Premise t1 (the church organist and Nothing-Doing Ned).
- **Names stayed consistent all the way through.** The lighter penalty fixed the name drift seen at 1.1
  (run 3: "Nobody-/Somebody-/Everybody-Doing Ned").
- **It followed the premise**, unlike v1's t1 in runs 1 and 3.
- **The plot is weak, and there is still no signature Runyon twist at the end.**
- This run had thinking on (the template problem above), so the model reasoned before writing,
  which is not how it was trained. Re-test once thinking is off.

## 2026-12-02 (night): release plan

The owner decided to release **v1** publicly so people can run it with Ollama, the way the
instructor's model runs (`ollama run hf.co/<user>/<repo>`). It does not have to be perfect for the
course; work continues afterward.

- **Export (Kaggle, tonight):** `generate_export.ipynb` with `GENERATE = False`, `EXPORT = True`,
  `EXPORT_ADAPTER = "v1"`, `PUBLIC = True`. It builds Q5_K_M, uploads Ollama's `template`, `system`
  and `params` files and the model card (`hf/README.md`), checks that Q5_K_M arrived, then makes
  `runyon-qwen3-8b-gguf` public. Q8_0 is tried afterwards and skipped if the disk runs out.
- **Ollama settings:** temperature 0.8, top_p 0.95, **repeat penalty 1.05** over the last 256 tokens
  (1.1 made names drift in run 3), 12,288 context, 9,000 new tokens, thinking off through the
  template. Ollama has no long-phrase block like the Kaggle runs, so 1.05 is untested for loops;
  the Dec 3 test checks this.
- **Samples:** `samples/stories/` holds v1 run 3 t3 (Frosty McGurk, the owner's blind pick) and t4
  (Soft-Touch Sammy, rubric 2.75). Both: no copied 12+ word runs, no contractions.
- **Dec 3:** run it with Ollama on the PC (speed, GPU or CPU, names, loops), then `samples/writeup.md`.

## 2026-12-02

### Owner's read of ft t1 and ft t2
- **t1:** the owner confirmed Claude's scores. The names mutate (the German organist Sheckles becomes
  "Mayer" and then "Mayer Mayer"; Nothing-Doing Ned becomes "Nobody-Doing Ned" and then
  "Somebody-Doing-Something"). Miss Pendergast's story is dropped halfway, and there is no twist.
- **t2:** "better than t1; it held my interest," but the plot points go nowhere: Charlie Sackville,
  the move to Boston, the columnist Bill Smithson, the Elizabeth Merle headline, and Mergatroyd's son.
  The narrator suddenly has a son and a past, which breaks the bystander. The ending is not a
  Runyonesque twist. **Rescored from 4/4/2/3 to the owner's 3/4/1/3.**
- **Revised fine-tuned rubric:** bystander 3.33, politeness 3.83, twist 1.00, believability 2.50,
  **overall 2.67** (base 1.50; mark 3.5).
- **What both reads add up to:** the model keeps introducing characters and side plots and never
  pays them off. Lowering the repetition penalty should fix the garbled names, but probably not this.
  That points to the training mix (mostly middle-of-story examples). Unless the rerun surprises us,
  plan the retrain that gives the whole stories more weight.

### Rerun (generate_export Version 2): worse; penalty-off was the wrong fix
- Settings: temperature 0.7, repetition penalty 1.0 (off), 9,000 max new tokens. 1 h 38 min.
- `outputs.zip` contained only empty folders; the 12 stories were downloaded individually and match the printed counts.
- **Loops:** all 6 base stories and 5 of 6 fine-tuned stories fall into a verbatim loop
  ("we will go home to Rochester, N.Y." ×100+) and run to the 9,000-token cap.
  Fine-tuned loops start at words 1,569 / 4,147 / 3,444 / none / 2,327 / 2,274.
- Checks (fine-tuned): contractions 6/6 (up from 3/6), tense 6/6, copying 6/6, slang 6/6, length 1/6.
- **Rubric (fine-tuned): 1.88 overall, down from 2.67 in run 1.** Base: 1.25.
  Details: `eval/runs/2026-12-02/rubric_scores.md` (git-ignored).
- **Lessons:**
  1. A penalty is needed against loops, but Hugging Face's applies to *every* earlier token, which is
     what mangled names in run 1. The fix is a penalty only over recent tokens (as llama.cpp, and so
     LM Studio, does by default), plus a block on repeating any long exact phrase.
  2. Stories again ignore the premise and never end. Two fine-tuned stories (run 1 t6, run 2 t6) open
     mid-story, as if continuing an earlier passage: a sign that the 116 "continuation" training
     examples are teaching the model to write middles.

### Approved by the owner and built (2026-12-02 afternoon)
- `data/kaggle-v2/`: train 226 (94 whole stories + 132 scenes), val 7 scenes; longest example
  about 9,370 tokens. Built with `scripts.build_dataset --story-repeats 2 --no-continuations`.
- `scripts/sampling.py`: the windowed penalty and long-run blocker, tested here and self-tested on Kaggle.
- Training notebook: `DATASET`/`HF_REPO_NAME` for v2. It also pushes each epoch to `…-v2-epoch1`/`-epoch2`
  (the fallback if v2 copies too much: each story is now seen four times).
- Generation notebook: base, v1 and v2 under the new decoding. The zip is made with Python and checked
  (run 2's zip held only empty folders), and the per-story lines go to `outputs/generation_log.txt`.
- The notebook builders now live in `notebooks/make_*_nb.py`; a test checks the notebooks match them.

### Run 3 (base, v1, v2 under the windowed penalty): v2 is not better than v1
- **Fixed:** no loops in any of the 18 stories (longest self-repeat 17 words), and no copying.
  Each story was seen four times in v2 training, but no v2 story has a copied run of 12+ words.
- **Not fixed:** endings. Only one story (v2 t2) has even a mild payoff. Names still mutate within a
  story (v2 t1 "Nobody-/Somebody-/Everybody-Doing Ned", with glued words like "althoughEverybody"),
  so a 1.1 penalty is still too strong for Runyon's repeated names, even over 256 tokens.
- v2 t6 stopped after 247 words, opening mid-story; v2 t5 hit the cap and drifted off the premise.
- **Owner's blind picks:** v1 for t3 and t6, v2 for t2, neither for t1, t4, t5 (twists unclear).
- **Claude's rubric:** v1 2.38, v2 2.13 (mark 3.5). Neither meets the mark; v1 is the better adapter.

### v2 training: done (2026-12-02 evening)
- Kaggle T4, `notebooks/train.ipynb` on `runyon-training-data-v2`, 5,419 s (about 1 h 30 min).
  30 steps per epoch, 60 in all. Peak GPU memory 11.8 GB.
- Training loss 2.46 → 2.11 (end of epoch 1) → 2.01 (end of epoch 2).
- **Validation loss 2.146 (epoch 1) → 2.081 (epoch 2).** Epoch 2 was best and is in the private repo
  `runyon-qwen3-8b-lora-v2`; both epochs are also in `…-v2-epoch1` and `…-v2-epoch2`.
- v1's validation loss (2.036) was measured on a different validation set, so the two can't be compared
  directly. The generated stories decide between v1 and v2.

### Recommendation: the one retrain (v2), plus a decoding fix
- **Data v2:** each whole story twice (94 examples), the 139 scene examples, and none of the 116
  continuation examples. Upload as a new private Kaggle dataset; v1 stays as it is.
- **Training:** same settings; push to a new private repo `runyon-qwen3-8b-lora-v2`, so v1 stays as a fallback.
  About the same training time (~1.5 h). Watch the copy check, since each story is seen 4 times.
- **Decoding:** repetition penalty 1.1 over the last 256 tokens only; no exact repeat of any
  16-token (about 12-word) run; temperature back to 0.8.
- **Generation:** base, v1 and v2 with the same decoding (18 stories, about 2.5 h), so we can tell
  what the decoding fixed and what the retrain fixed.

## 2026-12-01 (evening)

### Training: done
- Kaggle T4, `notebooks/train.ipynb` Version 3, 1 h 30 min. Unsloth packed the 289 training
  examples into 86 rows: 43 steps per epoch, 86 steps in all. Peak GPU memory 11.4 GB.
- Training loss 2.57 → 2.10 (end of epoch 1) → 1.99 (end of epoch 2).
- **Validation loss 2.089 (epoch 1) → 2.036 (epoch 2).** Epoch 2 was best and is the adapter
  on Hugging Face (private repo `runyon-qwen3-8b-lora`). Epoch 1 stays in the Kaggle output.

### First generation run (`generate_export.ipynb` Version 1)
Settings: temperature 0.8, top_p 0.95, repetition penalty 1.1, max 7,000 new tokens.
6 test premises, ~3,500-word hint, base and fine-tuned with the same seeds. About 1 hour; the
fine-tuned model ran at 17–19 tokens/s on a T4.

Automatic checks (`eval.check_style`):

| Check | Base | Fine-tuned | Mark |
|---|---|---|---|
| No contractions | 0/6 (31–192 each) | 3/6 (one "don't" each in t3, t4, t6) | miss |
| Present tense within 0.10 of 0.996 | 1/6 | 6/6 | pass |
| No copied run of 12+ words | 6/6 | 6/6 | pass |
| No modern slang | 1/6 | 6/6 | pass |
| Length within ±20% | 0/6 | 1/6 | miss |

Fine-tuned lengths: 2,672 / 5,041 / 3,459 / 5,103 / 1,826 / 5,955 words (t6 hit the token cap).
Base lengths: 1,071 / 1,959 / 4,359 / 1,178 / 1,215 / 1,494.

Rubric (Claude's read of all 12; the owner is checking ft t1 and ft t2):

| Model | Bystander | Politeness | Twist | Believability | Overall |
|---|---|---|---|---|---|
| Base | 2.50 | 1.00 | 1.50 | 1.00 | 1.50 |
| Fine-tuned | 3.50 | 3.83 | 1.17 | 2.50 | **2.75** (mark: 3.5); revised on 12-02 to 2.67, see above |

The fine-tuned model clearly beats the base model, but it misses the 3.5 mark.

### Diagnosis
- **The voice works; the structure doesn't.** Present tense, mock-formal talk ("a guy by the name of",
  "as follows") and bystander narration come through. But no story reaches a real ending.
  Several drift off the premise: t1 never mentions the prize, t4 turns into an architecture ramble,
  and t6 drops Lucky Lew.
- **The repetition penalty is the likely cause of the garbled names.** At 1.1 it penalizes every
  token already used. Runyon repeats full names constantly, so names mutate ("Nobody-Doing Ned",
  "Somebody-Doing-Something", "Joe the-Hand"). It may also push the plot off course.
- **The training mix favors middles over endings.** 255 of the 302 examples are scenes or
  continuations; only 47 are whole stories with endings. Fixing that needs a retrain.
- **Checker fix.** Base Qwen3 writes curly quotes. The checker now straightens them before
  counting, so the base model's contractions and tense are scored correctly (commit `efaad29`).

### Planned rerun (generation only, no retraining)
- `notebooks/generate_export.ipynb`: **temperature 0.7, repetition penalty 1.0, max 9,000 new
  tokens**. Rerun base and fine-tuned with the same settings, so the comparison stays fair.
- The write-up must say that sampling settings were changed after the first test run.
- If endings are still missing, use the one retrain allowed before the evening of Dec 3:
  give the 47 whole stories more weight (for example, repeat them, or drop some continuation examples).

### Next steps
1. Owner reads ft t2 and ft t1 and gives scores to compare with Claude's.
2. Owner runs the updated generation notebook on Kaggle (T4 x2, `GENERATE = True`, `EXPORT = False`)
   and unzips `outputs.zip` into `eval\runs\2026-12-02\`.
3. Score the rerun; decide on a retrain; then run the GGUF export once, for the final adapter.
