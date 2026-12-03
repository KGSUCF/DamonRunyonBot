# Runyon story bot: write-up

A fine-tuned Qwen3-8B that writes new short stories in the voice of Damon Runyon from a one-line
premise, published so anyone can run it with one command:

```
ollama run hf.co/kstrouseUCF/runyon-qwen3-8b-gguf:Q5_K_M
```

**Bottom line.** The model has learned Runyon's *voice*: present-tense narration, no
contractions, mock-formal talk, Broadway nicknames, and no copying of his text. It has not
learned his *stories*: plots wander, side characters go nowhere, and the ironic twist at the end
is weak or missing. It beats the base model clearly but misses the project's rubric target
(2.4 against 3.5).

Model card: https://huggingface.co/kstrouseUCF/runyon-qwen3-8b-gguf ·
How to run it: [docs/running-locally.md](../docs/running-locally.md) ·
Sample stories: [samples/README.md](README.md) · Day-by-day log: [docs/status.md](../docs/status.md)

## 1. Goal and success criteria

Write complete stories of about 3,500 words (or the length the prompt asks for) in Runyon's
voice, and run them on a Windows PC without an NVIDIA GPU. Budget: $0 (Kaggle and Hugging Face
free tiers). Criteria, set before training:

| Criterion | Target |
|---|---|
| Contractions | none |
| Present-tense narration | within 0.10 of Runyon's share (0.996) |
| Copying | no run of 12+ words shared with the training stories |
| Rubric (bystander narrator, mock-formal politeness, ironic twist, believability; 1 to 5) | average 3.5 or more, and better than the base model |
| Length | within 20% of the request |

## 2. Data

- **Source:** 47 stories from a Damon Runyon omnibus. The text, the training data and the
  intermediate files stay private (local PC, private Kaggle datasets, private Hugging Face repos).
  Runyon's stories may still be under US copyright; none of his text is in this repository.
- **Examples (v1):** 302 chat examples, each with the same system prompt: the 47 whole stories
  (written from a one-line premise), 139 scenes, and 116 continuations. 289 for training, 13 for validation.
- **Held-out test set:** 6 new premises written for this project, each asking for about 3,500 words.

## 3. Training

- **Base:** Qwen3-8B with thinking off. Every training prompt ends with Qwen3's empty
  `<think></think>` block, and the loss covers only the story.
- **Method:** QLoRA with Unsloth: 4-bit base, LoRA rank 32, alpha 32 on all attention and MLP
  projections, learning rate 1.5e-4 (cosine), effective batch 8, 2 epochs, sequences up to 10,240 tokens.
- **Hardware:** Kaggle T4, about 1.5 hours per run.
- **v1:** validation loss 2.089 → 2.036; epoch 2 kept.
- **v2 (the one retrain):** each whole story twice, scenes, no continuations (226 training
  examples), aimed at the missing endings. Validation loss 2.146 → 2.081, measured on a different
  validation set, so not comparable with v1.

## 4. Evaluation

Each run generated the 6 test premises with the base model and the fine-tuned model(s) under
the same settings and seeds. Two kinds of scoring:

- **Automatic** (`eval/check_style.py`): contractions, present-tense share, modern slang, copied
  runs of 12+ words and 8-word overlap with the training stories, length, and (run 3) loops.
- **Rubric** (`eval/rubric.md`): four criteria, 1 to 5. Scored by Claude (the AI assistant used to
  build the project) on every story, with my own reads as a check: I re-scored two run 1 stories
  myself, and in run 3 I compared v1 and v2 **blind** (A/B in random order) before seeing
  any scores.

### Results across the three runs

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Decoding | temp 0.8, penalty 1.1 on all earlier tokens | temp 0.7, no penalty | temp 0.8, penalty 1.1 on the last 256 tokens, no repeated 16-token run |
| Fine-tuned rubric | v1 2.67 | v1 1.88 | **v1 2.38**, v2 2.13 |
| Base rubric | 1.50 | 1.25 | about 1.5 |
| What went wrong | names mutate ("Nobody-Doing Ned") | 11 of 12 stories loop verbatim to the token cap | no loops; names still drift at 1.1; no endings |

**Run 3, the released model (v1), automatic checks:**

| Check | v1 | Base Qwen3-8B |
|---|---|---|
| No contractions | 4/6 (one each in the other two) | 0/6 (42 to 123 each) |
| Present tense within 0.10 of 0.996 | 6/6 | 1/6 |
| No copied 12+ word run | 6/6 | 6/6 |
| No modern slang | 6/6 | 2/6 |
| Length within 20% | 2/6 (most run long) | 0/6 (most run short) |
| Loops | none | none |

**v1 or v2?** v2 was not better: rubric 2.13 against 2.38. One v2 story stopped after 247 words,
and one ran to the token cap off the premise. In the blind comparison I preferred v1 for two
premises, v2 for one, and neither for three. v1 was released. The copying check passed for both
models, even though v2 saw each story four times.

### Against the criteria

| Criterion | Result |
|---|---|
| No contractions | **Missed narrowly** (4 of 6 stories; the other two have one each) |
| Present tense | **Met** (6 of 6) |
| No copying | **Met** (6 of 6, both models) |
| Rubric 3.5 and better than base | **Better than base (2.38 against about 1.5), but missed 3.5** |
| Length ±20% | **Missed** (2 of 6; the model runs long) |

### Disclosures
- **Sampling settings were changed after seeing test outputs.** Run 1's whole-text repetition penalty
  garbled names; turning it off (run 2) caused loops; run 3 used a windowed penalty plus a block on
  repeated 16-token runs. The release lowers the penalty to 1.05 (section 5). All three runs used
  the same 6 premises, so they guided these choices and are no longer a fully unseen test.
- **The rubric was mostly scored by an AI assistant**, checked against my own reads and blind picks;
  where we differed, my score was used.
- **The released settings were not scored like runs 1 to 3.** Ollama has no repeated-phrase
  block, and the penalty is 1.05; it was checked in the local demo below.

## 5. Release and local demo

- **Published:** GGUF files (Q5_K_M 5.85 GB, Q8_0 8.71 GB) in a public Hugging Face repo, with
  Ollama's `system` and `params` files (the training system prompt; temperature 0.8, top_p 0.95,
  repeat penalty 1.05 over the last 256 tokens, 12,288 context, 9,000 new tokens) and a model card.
  The adapters and all data stay private.
- **Thinking off, fixed in the GGUF.** In the first local run, Ollama showed the model
  "thinking" before the story: it ignores a repo's template file and uses the Qwen3 template inside
  the GGUF, which thinks by default. Both GGUFs were patched so their template always ends the
  prompt with the empty think block, as in training (`scripts/think_off.py`; tested on a local copy
  first). After `ollama pull`, `ollama run` starts the story at once. The model card also gives
  `/set nothink` and `--think=false` as fallbacks.

**Local demo:** owner's PC, Ollama, Q5_K_M, test premise t1, the church organist and Nothing-Doing Ned.
- **Speed:** 12 tokens a second, running 100% on the Radeon 890M, so a 3,500-word story (about
  4,500 tokens) takes about 6 to 7 minutes.
- **Names held.** Character names stayed consistent from start to finish. At 1.1 in run 3,
  "Nothing-Doing Ned" had become "Nobody-", "Somebody-" and "Everybody-Doing Ned"; 1.05 fixed this.
- **It followed the premise**, which the same model did not do for this premise in the Kaggle runs.
- **The plot is weak, and there is still no signature Runyon twist at the end.**
- **Modern premises are ignored.** Given an anachronistic premise (a Broadway guy with crypto money
  who forgets his password), the model wrote a poker story with no mention of crypto: it falls
  back on its 1930s material.
- **It sometimes names "Damon Runyon" in the story** (here, and in run 3, where v1's t2 has a
  character greet the narrator as "Mr. Runyon" and v1's t5 calls him "Damon"). Runyon's narrator
  never names himself; the likely cause is that the system prompt names Runyon.
- **Re-checked with thinking off** (after the fix above), on two new premises: a banker who wants
  to give his money to an old lady, and the crypto-password premise. Names held in both. The
  banker story's ending was interesting but not a solid Runyon twist, and the crypto premise was
  again ignored. So the findings above stand with thinking off.

## 6. What I learned

1. **Voice is easy to teach; structure is not.** Within one training run, the model picked up
   Runyon's tense, politeness and vocabulary almost perfectly. Endings and twists did not improve
   with more weight on whole stories.
2. **Decoding matters as much as training.** The same adapter scored 2.67, 1.88 and 2.38 across
   three decoding setups. Runyon repeats full names constantly, which makes ordinary repetition
   penalties fight his style.
3. **Check what the runtime actually uses.** The settings files worked, but the template file was
   silently ignored; `ollama show` (`template source: gguf_chat_template`) found it.
4. **Copying stayed at zero** even with each story seen four times: at this data size and learning
   rate, the risk was lower than expected.

## 7. Next steps (after the course)

- **Teach endings directly:** examples that pair a story's setup with its ending and twist, or a
  two-step plan-then-write prompt.
- **More data:** more Runyon stories, so the model sees more plot shapes (privately, as now).
- **Re-score the released settings** (penalty 1.05, thinking off) on new premises, with a second
  human reader.
- **Keep Runyon's name out of the story:** train with a system prompt that describes the voice
  without naming him (it must then be used for generation too), or filter such examples.
- **Modern premises:** add a few examples that put modern things into 1930s idiom, if that is wanted.
- **Length control:** the model runs long; try length hints closer to the training lengths or
  stop at a word budget.
