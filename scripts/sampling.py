"""Decoding helpers for notebooks/generate_export.ipynb (copied there verbatim; a test checks).

Hugging Face's repetition_penalty counts every earlier token. Over a 5,000-token story that
punishes the names Runyon repeats (run 1: "Nothing-Doing Ned" became "Nobody-Doing Ned").
With no penalty at all, the model loops (run 2). These two processors follow llama.cpp,
which LM Studio uses: a penalty on recent tokens only, plus a ban on repeating any long exact run.
Both assume batch size 1, as in the notebook; build new ones for each story.
"""


def recent_ids(ids, window):
    """The distinct token ids among the last `window` tokens."""
    return sorted(set(ids[-window:])) if window > 0 else []


class NGramBlocker:
    """Bans any token that would complete an n-token run already in the text.

    Same rule as Hugging Face's no_repeat_ngram_size, but it adds only the newest
    n-gram at each step instead of rescanning the whole story.
    """

    def __init__(self, n):
        self.n = n
        self.next_tokens = {}  # (n-1)-token prefix -> tokens that followed it
        self.done = 0          # n-grams already indexed

    def banned(self, ids):
        n = self.n
        for i in range(self.done, len(ids) - n + 1):
            self.next_tokens.setdefault(tuple(ids[i:i + n - 1]), set()).add(ids[i + n - 1])
        self.done = max(self.done, len(ids) - n + 1)
        if len(ids) < n - 1:
            return set()
        return self.next_tokens.get(tuple(ids[len(ids) - n + 1:]), set())


class WindowedRepetitionPenalty:
    """Hugging Face's repetition penalty, applied only to tokens seen in the last `window` tokens."""

    def __init__(self, penalty, window):
        self.penalty, self.window = penalty, window

    def __call__(self, input_ids, scores):
        assert input_ids.shape[0] == 1, "batch size 1 only"
        idx = input_ids.new_tensor(recent_ids(input_ids[0].tolist(), self.window))
        s = scores[0, idx]
        scores[0, idx] = (s / self.penalty).where(s > 0, s * self.penalty)
        return scores


class NoRepeatLongNGram:
    """Blocks verbatim loops: no run of n tokens may appear twice."""

    def __init__(self, n):
        self.blocker = NGramBlocker(n)

    def __call__(self, input_ids, scores):
        assert input_ids.shape[0] == 1, "batch size 1 only"
        banned = self.blocker.banned(input_ids[0].tolist())
        if banned:
            row = scores[0].clone()
            row[sorted(banned)] = float("-inf")
            if (row > float("-inf")).any():  # if top-p ran first and kept only banned tokens, skip
                scores[0] = row
        return scores


def self_test():
    """Checks the two processors on real tensors. Needs torch; the notebook runs it first."""
    import torch
    ids = torch.tensor([[5, 6, 7, 5, 6]])
    scores = torch.tensor([[1.0, -1.0, 2.0, 0.5, 0.0, 2.0, -2.0, 4.0]])
    out = WindowedRepetitionPenalty(2.0, 3)(ids, scores.clone())   # window = tokens 7, 5, 6
    assert out.tolist() == [[1.0, -1.0, 2.0, 0.5, 0.0, 1.0, -4.0, 2.0]], out
    out = NoRepeatLongNGram(3)(ids, scores.clone())                 # (5, 6) was followed by 7
    assert out[0, 7].item() == float("-inf") and out[0, :7].tolist() == scores[0, :7].tolist(), out
    only7 = torch.full((1, 8), float("-inf"))
    only7[0, 7] = 1.0                                               # top-p kept only token 7
    assert NoRepeatLongNGram(3)(ids, only7.clone()).tolist() == only7.tolist()
    print("sampling self-test passed")
