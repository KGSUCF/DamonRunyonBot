# Sample stories

Two unedited stories from the released model (the v1 adapter), written for held-out test
premises in Kaggle generation run 3. Each file starts with the prompt, the decoding settings and
the automatic check results.

| Story | Words | Contractions | Copied 12+ word runs | Rubric (1 to 5) |
|---|---|---|---|---|
| [Frosty McGurk](stories/frosty-mcgurk.md) | 5,378 | 0 | 0 | 2.50 |
| [Soft-Touch Sammy](stories/soft-touch-sammy.md) | 7,275 | 0 | 0 | 2.75 |

**What they show.** The voice works: present tense all the way through, no contractions,
"a guy by the name of", "speaks as follows", Broadway nicknames. The structure does not. Both
run long (the request was about 3,500 words), drift from the premise (no rival mobs in the Frosty
story), and end without a clear Runyon twist. The narrator also gets too involved: he owns a
restaurant in one and becomes a safecracker in the other. Across the six test stories the model
averages 2.4 on the rubric against a target of 3.5. Details are in `docs/status.md`.

To write your own: `ollama run hf.co/kstrouseUCF/runyon-qwen3-8b-gguf:Q5_K_M`. The model and how
to run it are described in the [model card](https://huggingface.co/kstrouseUCF/runyon-qwen3-8b-gguf) and [docs/running-locally.md](../docs/running-locally.md).
