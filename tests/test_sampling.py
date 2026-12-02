"""The torch wrappers run on Kaggle (sampling.self_test() runs there first); these test the logic."""
import random

from scripts.sampling import NGramBlocker, recent_ids


def brute_force_banned(ids, n):
    """Tokens that would complete an n-gram already present in ids (Hugging Face's no_repeat_ngram rule)."""
    if len(ids) < n - 1:
        return set()
    prefix = tuple(ids[len(ids) - n + 1:])
    return {ids[i + n - 1] for i in range(len(ids) - n + 1) if tuple(ids[i:i + n - 1]) == prefix}


def test_recent_ids_covers_only_the_window():
    assert recent_ids([1, 2, 3, 4, 2, 5], window=3) == [2, 4, 5]
    assert recent_ids([7, 7], window=256) == [7]
    assert recent_ids([1, 2, 3], window=0) == []


def test_blocker_bans_the_token_that_would_repeat_a_long_run():
    b = NGramBlocker(3)
    assert b.banned([5, 6, 7, 5]) == set()          # (7, 5) never seen before
    assert b.banned([5, 6, 7, 5, 6]) == {7}         # (5, 6) was followed by 7
    assert b.banned([5, 6, 7, 5, 6, 8]) == set()


def test_blocker_matches_brute_force_as_text_grows():
    rng = random.Random(1926)
    ids = [rng.randrange(6) for _ in range(30)]     # small vocabulary, so repeats are common
    b = NGramBlocker(4)
    for end in range(1, len(ids) + 1):              # called once per step, as in generate()
        assert b.banned(ids[:end]) == brute_force_banned(ids[:end], 4), end


def test_blocker_lets_names_repeat_but_not_long_loops():
    name = [11, 12, 13]                             # "Soft-Touch Sammy"
    says = [20, 21]
    text = name + says + [30, 31] + name + says     # the name and "says" again: fine
    assert NGramBlocker(16).banned(text) == set()
    loop = list(range(100, 109))                    # a 9-token sentence
    assert NGramBlocker(16).banned(loop + loop) == set()  # said twice: still allowed
    # the third time it is cut off after 6 tokens, when 16 tokens in a row would repeat
    assert NGramBlocker(16).banned(loop + loop + loop[:6]) == {loop[6]}
