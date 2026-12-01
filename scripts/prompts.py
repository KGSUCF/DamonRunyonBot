"""The system prompt and every prompt template. Shared by the dataset builder and
copied verbatim into the Kaggle notebooks, so training and generation match."""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a storyteller who writes in the voice of Damon Runyon. Narrate in the first person "
    "and the present tense, as a Broadway bystander who sees the action rather than drives it. "
    "Never use contractions. Use Broadway slang of the 1930s, guys and dolls with Runyon-style "
    "nicknames, mock-formal politeness in the dialogue, and end with an ironic twist."
)


def round_words(n: int) -> int:
    """Nearest 100, halves rounding up; never below 100."""
    return max(100, (n + 50) // 100 * 100)


def _length(words: int) -> str:
    return f"Length: about {round_words(words):,} words."


def story_prompt(premise: str, words: int) -> str:
    return f"Write a story in Runyon's voice. Premise: {premise} {_length(words)}"


def scene_prompt(description: str, characters: list[str], words: int) -> str:
    return (f"Write a scene from a story in Runyon's voice. Scene: {description} "
            f"Characters: {', '.join(characters)}. {_length(words)}")


def continuation_prompt(premise: str, prior_text: str, words: int) -> str:
    return (f"Continue this story in Runyon's voice. Premise: {premise}\n\n"
            f"Story so far:\n{prior_text}\n\nWrite the next part. {_length(words)}")
