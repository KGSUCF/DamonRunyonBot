# Writing stories on your PC

The fine-tuned model runs on a Windows PC without an NVIDIA GPU. It uses llama.cpp's
**Vulkan** backend through **LM Studio**, so AMD integrated graphics (such as the Radeon
890M) can do the work. The model file stays private; nothing here uploads it anywhere.

## 1. Download the model file (once)

The GGUF files are in your **private** Hugging Face repo `<hf-user>/runyon-qwen3-8b-gguf`.

- **Recommended:** the `Q5_K_M` file (about 6 GB): good quality, faster.
- **Best quality:** the `Q8_0` file (about 9 GB), if you have the memory to spare (88 GB is plenty).

Download it while logged in to huggingface.co (repo → **Files and versions** → the file →
download), or from a terminal:

```powershell
.venv\Scripts\pip install huggingface_hub
.venv\Scripts\huggingface-cli download <hf-user>/runyon-qwen3-8b-gguf --include "*Q5_K_M*.gguf" --local-dir models --token <your HF token>
```

`models/` is git-ignored, so the file can't be committed by accident.

## 2. Set up LM Studio (once)

1. Install LM Studio from lmstudio.ai.
2. **Import the model:** My Models → **Import**, or `lms import models\<file>.gguf`.
3. **Use the Vulkan runtime:** Settings → **Runtime** → select the **Vulkan llama.cpp**
   runtime (not CPU-only).
4. In the model's settings, before loading:
   - **Context length:** 12288
   - **GPU offload:** maximum (all layers)

## 3. Story settings

Set these for the chat (or save them as a preset named "Runyon"):

| Setting | Value |
|---|---|
| System prompt | the exact text below |
| Temperature | 0.8 |
| Top P | 0.95 |
| Repeat penalty | 1.1, applied to recent tokens only (llama.cpp's default). If LM Studio shows a "repeat last N" or penalty-range setting, use 256. Turning the penalty off makes the model loop. |
| Max response length | 9000 tokens (more for a longer length hint) |
| Thinking | **off** (if LM Studio shows a thinking toggle for Qwen3, turn it off; otherwise end your message with `/no_think`) |

System prompt (copy exactly; it's the one the model was trained with):

```
You are a storyteller who writes in the voice of Damon Runyon. Narrate in the first person and the present tense, as a Broadway bystander who sees the action rather than drives it. Never use contractions. Use Broadway slang of the 1930s, guys and dolls with Runyon-style nicknames, mock-formal politeness in the dialogue, and end with an ironic twist.
```

## 4. Writing a story

Use the same pattern as in training: premise, then length.

```
Write a story in Runyon's voice. Premise: A horse player who has never won a bet in his life falls for a church singer who will not marry a gambler. Length: about 3,500 words.
```

- **Default length** is about 3,500 words. Change the number for a longer or shorter story;
  the model was trained on stories from about 3,500 to 6,800 words.
- **Premises** work best in plain English, with the setup and main characters. Let the model
  invent the twist.
- **Speed:** expect roughly 8–15 tokens a second on the 890M, so about 5–10 minutes for a
  3,500-word story. (The measured speed goes in `samples/writeup.md`.)

## 5. Checking a story

Save the story as a `.md` file in a folder, then score it against Runyon's tells:

```powershell
.venv\Scripts\python -m eval.check_style <folder> --corpus data\stories.jsonl --hint 3500
```

The score covers contractions, present-tense narration, modern slang, copied passages,
nicknames and length. Read for the rest (bystander narrator, mock-formal politeness, the twist)
with `eval/rubric.md`.
