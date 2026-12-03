"""Turn thinking off inside a GGUF's Qwen3 chat template.

Ollama renders the Jinja template stored in the GGUF and ignores a repo `template` file. Qwen3's
template adds the empty think block only when `enable_thinking` is false, so by default the model
thinks. The model was trained with that empty block always present, so the patched template
always adds it. Copied verbatim into the Kaggle notebook (a test checks they match).
"""
OLD_THINK = ("    {%- if enable_thinking is defined and enable_thinking is false %}\n"
             "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
             "    {%- endif %}")
NEW_THINK = "    {{- '<think>\\n\\n</think>\\n\\n' }}"


def thinking_off(template):
    """Return the template with the empty think block always added. Already patched: unchanged."""
    if "enable_thinking" not in template and NEW_THINK in template:
        return template
    assert template.count(OLD_THINK) == 1, "not the Qwen3 template this patch expects"
    new = template.replace(OLD_THINK, NEW_THINK)
    assert "enable_thinking" not in new
    return new
