# Runyon story bot: write-up

*Draft, 2026-12-03. The remaining sections are written once the local tests are finished.*

## Local demo (Ollama on the project PC)

**Setup.** `ollama run hf.co/kstrouseUCF/runyon-qwen3-8b-gguf:Q5_K_M` on a Windows PC with a
Radeon 890M, using the settings published with the model: temperature 0.8, top_p 0.95, repeat
penalty 1.05 over the last 256 tokens. Prompt: test premise t1 (a timid church organist from
Yonkers spends a dance-marathon prize on one evening along Broadway, shown the town by a gambler
called Nothing-Doing Ned), about 3,500 words.

**Result.**
- **Names held.** Character names stayed consistent from start to finish. In the Kaggle tests,
  a penalty of 1.1 had turned "Nothing-Doing Ned" into "Nobody-Doing Ned" and
  "Somebody-Doing Ned"; lowering it to 1.05 fixed this.
- **It followed the premise**, which the same model did not do for this premise in the Kaggle runs.
- **The plot is weak, and there is still no signature Runyon twist at the end.** This matches the
  evaluation: the model has learned Runyon's voice but not his story structure.

**Speed.** 12 tokens a second, running 100% on the Radeon 890M (`ollama ps`), so a
3,500-word story (about 4,500 tokens) takes about 6 to 7 minutes.

**Caveat.** In this first run, thinking was on: Ollama used the chat template stored inside the
GGUF file, not the one published alongside it, so the model reasoned before writing. The
model was trained with thinking off. The fix is to build the "thinking off" template into the GGUF files
themselves; the demo is re-run after that.
