import pytest

from scripts.think_off import NEW_THINK, OLD_THINK, thinking_off

# The end of Qwen3-8B's chat template, as stored in the exported GGUF.
QWEN3_TAIL = ("{%- if add_generation_prompt %}\n"
              "    {{- '<|im_start|>assistant\\n' }}\n" + OLD_THINK + "\n{%- endif %}")


def test_empty_think_block_is_always_added():
    new = thinking_off(QWEN3_TAIL)
    assert new == ("{%- if add_generation_prompt %}\n"
                   "    {{- '<|im_start|>assistant\\n' }}\n"
                   "    {{- '<think>\\n\\n</think>\\n\\n' }}\n{%- endif %}")
    assert "enable_thinking" not in new


def test_patching_twice_changes_nothing():
    once = thinking_off(QWEN3_TAIL)
    assert thinking_off(once) == once and NEW_THINK in once


def test_unknown_template_is_refused():
    with pytest.raises(AssertionError):
        thinking_off("{{ messages }}")
