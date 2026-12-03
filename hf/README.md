---
base_model: Qwen/Qwen3-8B
language:
- en
license: apache-2.0
tags:
- gguf
- ollama
- qwen3
- lora
- creative-writing
- damon-runyon
---

# Runyon Qwen3-8B (GGUF)

A story writer in the voice of **Damon Runyon**: Broadway in the 1930s, told in the present
tense by a bystander narrator, with guys and dolls, nicknames, mock-formal politeness and no
contractions. Give it a premise and a length, and it writes a complete story.

It is a class project: Qwen3-8B fine-tuned with QLoRA on Runyon's stories, converted to GGUF
for Ollama and LM Studio. It gets the voice; it does not yet get Runyon's plots (see
[Limitations](#limitations)). The code, notebooks and evaluation are on GitHub:
https://github.com/KGSUCF/DamonRunyonBot

## Run it with Ollama

```
ollama run hf.co/<hf-user>/runyon-qwen3-8b-gguf:Q5_K_M
```

Then type a prompt in this form (premise, then length):

```
Write a story in Runyon's voice. Premise: A horse player who has never won a bet in his life falls for a church singer who will not marry a gambler. Length: about 3,500 words.
```

**Thinking should be off.** The model was trained with thinking off (every prompt ends with an empty
`<think></think>` block). If Ollama shows it "Thinking..." before the story, turn thinking off:

- in the chat, type `/set nothink` before your prompt, or
- start it with the flag: `ollama run hf.co/<hf-user>/runyon-qwen3-8b-gguf:Q5_K_M --think=false`
- through the API, send `"think": false`.

**Type `/clear` between prompts.** Otherwise the previous story stays in the conversation and
steers the next one (and fills the context).

The repo's `system` and `params` files set the system prompt and the settings below automatically.

| Setting | Value |
|---|---|
| Temperature | 0.8 |
| Top P | 0.95 |
| Repeat penalty | 1.05, over the last 256 tokens |
| Context | 12,288 tokens |
| Max new tokens | 9,000 (a 3,500-word story is about 4,500 tokens) |

Speed: about 12 tokens a second on a laptop with a Radeon 890M, so a 3,500-word story takes
about 6 to 7 minutes; faster on a dedicated GPU.

**Files:** `Q5_K_M` (about 5.9 GB, recommended) and, where present, `Q8_0` (about 8.7 GB, slightly
better quality). Pick one with the tag after the colon.

**LM Studio:** download the GGUF, use the system prompt from the `system` file, turn thinking off
(or end your message with `/no_think`), and set the values in the table.

## How it was trained

- **Base model:** Qwen3-8B with thinking off.
- **Method:** QLoRA with Unsloth (4-bit base, LoRA rank 32, alpha 32, all attention and MLP
  projections), learning rate 1.5e-4, 2 epochs, sequences up to 10,240 tokens. One Kaggle T4,
  about 1.5 hours. The epoch with the lower validation loss (epoch 2, 2.036) was kept.
- **Data:** 47 Damon Runyon stories, made into 302 chat examples: each whole story from a
  one-line premise, plus scenes and continuations. The loss covers only the story text, not the prompt.
- A second version (whole stories repeated, no continuations) was trained and compared blind; it
  was not better, so this repo holds the first version.

## Evaluation

Six held-out premises, about 3,500 words each, scored by script and by a rubric read.

| Check (6 stories) | This model | Base Qwen3-8B |
|---|---|---|
| No contractions | 4/6 (one each in the other two) | 0/6 (42 to 123 each) |
| Present-tense narration, like Runyon (99.6%) | 6/6 | 1/6 |
| No passage of 12+ words copied from the training stories | 6/6 | 6/6 |
| No modern slang | 6/6 | 2/6 |
| Length within 20% of the request | 2/6 (most run long) | 0/6 (most run short) |
| **Rubric** (bystander, politeness, twist, believability; 1 to 5) | **2.4** | about 1.5 |

The project's target was a rubric average of 3.5; **this model misses it.** These results used a
repeat penalty of 1.1 plus a block on repeating any 16-token run. Ollama has no such block, so the
settings here (1.05) were chosen to keep names steadier and have not been scored the same way.

## Limitations

- **The voice is there; the plots are not.** Stories introduce characters and side plots and
  often drop them. The ironic twist is usually weak or missing, and some stories just stop.
- **Names can drift** in long stories (for example, "Nothing-Doing Ned" turns into "Nobody-Doing Ned").
- **It may wander from the premise** and runs long: often 5,000 to 7,000 words for a 3,500-word request.
- **Sometimes it opens mid-story** or ends after a few hundred words. Run the prompt again.
- **It can loop** (repeat a passage). If that happens, run it again, or raise the repeat penalty to 1.1.
- **Modern premises are ignored.** It falls back on 1930s material: a premise about crypto money
  became a poker story with no crypto in it.
- **It sometimes names "Damon Runyon" as a character** (for example, someone greets the narrator as
  "Mr. Runyon"), probably because the system prompt names him. Runyon's own narrator never names himself.
- It writes 1930s Broadway: expect period slang and the period's attitudes.

## Training text and copyright

The training text is **not included** here or on GitHub. Damon Runyon's stories may still be
under copyright in the United States, so they stay private. Generated stories were checked for
copied passages of 12 or more words; that check reduces the risk but cannot rule it out.
Please do not present the model's output as Runyon's work.

The base model, Qwen3-8B, is released by the Qwen team under the Apache 2.0 license.
