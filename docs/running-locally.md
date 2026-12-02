# Writing stories on your PC

The model is in the **public** Hugging Face repo
[kstrouseUCF/runyon-qwen3-8b-gguf](https://huggingface.co/kstrouseUCF/runyon-qwen3-8b-gguf)
(the model card there describes it). There are two ways to run it on a Windows PC: **Ollama** (one command)
or **LM Studio** (a desktop app). Neither needs an NVIDIA GPU.

## Option A: Ollama

### 1. Install (once)
If Ollama isn't installed yet, install it from ollama.com (Windows installer). It runs in the background; check with:

```powershell
ollama --version
```

### 2. Run the model
```powershell
ollama run hf.co/kstrouseUCF/runyon-qwen3-8b-gguf:Q5_K_M
```

The first run downloads about 6 GB. After that it starts in seconds. Use `:Q8_0` instead of
`:Q5_K_M` for the larger, slightly better file, if the repo has it.

Everything else comes from the repo, so there is nothing to set by hand:
- the chat template, with thinking **off** (every prompt ends with an empty `<think></think>` block, as in training)
- the system prompt (the same one used in training)
- temperature 0.8, top_p 0.95, repeat penalty 1.05 over the last 256 tokens, a 12,288-token
  context, and up to 9,000 new tokens

### 3. Write a story
At the `>>>` prompt, type a premise and a length, in the training pattern:

```
Write a story in Runyon's voice. Premise: A horse player who has never won a bet in his life falls for a church singer who will not marry a gambler. Length: about 3,500 words.
```

- Type `/bye` to quit. Each new `ollama run` starts a fresh conversation; inside one session,
  type `/clear` before the next story, so the earlier story doesn't steer the new one.
- To save a story to a file in one step:
  ```powershell
  ollama run hf.co/kstrouseUCF/runyon-qwen3-8b-gguf:Q5_K_M "Write a story in Runyon's voice. Premise: ... Length: about 3,500 words." > story.md
  ```
- If a story starts repeating itself, stop it (Ctrl+C) and run again, or raise the penalty for
  that session with `/set parameter repeat_penalty 1.1`.

### 4. Is it using the GPU?
While a story is being written, run `ollama ps` in a second window. The `PROCESSOR` column shows
`100% GPU`, `100% CPU` or a split. Ollama's AMD support depends on the GPU and version. If it
shows CPU only on the Radeon 890M and is too slow, use LM Studio below, which runs on the 890M
through Vulkan.

## Option B: LM Studio

### 1. Download the model file (once)
On the Hugging Face repo page → **Files and versions**, download the `Q5_K_M` file (about 6 GB),
or the `Q8_0` file (about 9 GB) if present. No login is needed. Keep it in `models\` (git-ignored).

### 2. Set up LM Studio (once)
1. Install LM Studio from lmstudio.ai.
2. **Import the model:** My Models → **Import**, or `lms import models\<file>.gguf`.
3. **Use the Vulkan runtime:** Settings → **Runtime** → the **Vulkan llama.cpp** runtime (not CPU-only).
4. In the model's settings, before loading: **Context length** 12288, **GPU offload** maximum.

### 3. Story settings

| Setting | Value |
|---|---|
| System prompt | the exact text below |
| Temperature | 0.8 |
| Top P | 0.95 |
| Repeat penalty | 1.05, over recent tokens only (if LM Studio shows "repeat last N", use 256). Turning it off makes the model loop; 1.1 makes names drift. |
| Max response length | 9000 tokens |
| Thinking | **off** (use the thinking toggle for Qwen3 if shown; otherwise end your message with `/no_think`) |

System prompt (copy exactly; it's the one the model was trained with):

```
You are a storyteller who writes in the voice of Damon Runyon. Narrate in the first person and the present tense, as a Broadway bystander who sees the action rather than drives it. Never use contractions. Use Broadway slang of the 1930s, guys and dolls with Runyon-style nicknames, mock-formal politeness in the dialogue, and end with an ironic twist.
```

Then send a prompt in the same pattern as for Ollama.

## Tips
- **Default length** is about 3,500 words; change the number for longer or shorter stories.
  Expect the model to run long (often 5,000+ words).
- **Premises** work best in plain English, with the setup and main characters. Let the model
  invent the twist.
- **Speed:** a 3,500-word story is about 4,500 tokens. At 8 to 15 tokens a second, that is
  roughly 5 to 10 minutes. (The measured speed goes in `samples/writeup.md`.)

## Checking a story

Save the story as a `.md` file in a folder, then score it against Runyon's tells (this needs the
private source text in `data\`, so it only works on the project PC):

```powershell
.venv\Scripts\python -m eval.check_style <folder> --corpus data\stories.jsonl --hint 3500
```

The score covers contractions, present-tense narration, modern slang, copied passages,
nicknames and length. Read for the rest (bystander narrator, mock-formal politeness, the twist)
with `eval/rubric.md`.
