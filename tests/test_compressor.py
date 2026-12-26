"""Tests for passage compression: spacing is trimmed, words are never changed."""
import pytest

from forge.layers.compressor import (
    compress,
)


# ===================================================================
# Level 0 -- no compression
# ===================================================================

class TestLevel0:
    """Level 0 should be pure passthrough."""

    def test_level_0_passthrough(self):
        text = "This is a test. It is important to note that nothing changes."
        assert compress(text, level=0) == text

    def test_level_0_empty_string(self):
        assert compress("", level=0) == ""

    def test_level_0_whitespace_only(self):
        assert compress("   ", level=0) == "   "

    def test_negative_level_passthrough(self):
        text = "basically, this should not change"
        assert compress(text, level=-1) == text


# ===================================================================
# The words are never changed
# ===================================================================

# Each of these was once reworded or cut, so the model quoted words that the
# source does not hold, or lost a condition such as "in the event that".
_AS_WRITTEN = [
    "Information that is processed by the system.",
    "CAs that issue certificates must be audited.",
    "In the event that a breach occurs, notify the agency.",
    "Access is denied due to the fact that the token expired.",
    "Keys are rotated in order to limit exposure.",
    "Portions must be clearly marked.",
    "The two methods are essentially equivalent.",
    "For example, artificial intelligence and machine learning systems.",
    "The value is approximately 15, greater than or equal to the minimum.",
    "It is important to note that this is basically, actually and obviously the rule.",
]


class TestWordsAreNeverChanged:
    @pytest.mark.parametrize("level", [1, 2])
    @pytest.mark.parametrize("text", _AS_WRITTEN)
    def test_the_text_comes_through_as_written(self, text, level):
        assert compress(text, level=level) == text

    @pytest.mark.parametrize("text", [
        "A first line\na second line with no full stop",
        "Notify the agency. Notify the agency.",
    ])
    def test_line_breaks_and_repeated_sentences_are_kept(self, text):
        assert compress(text, level=1) == text

    def test_blank_lines_holding_a_space_are_removed(self):
        assert compress("one\n \n \n \ntwo", level=1) == "one\n\ntwo"

    def test_extra_spacing_is_removed(self):
        text = "Line   one.\t\tLine two.\n\n\n\nLine three."
        assert compress(text, level=1) == "Line one. Line two.\n\nLine three."


# ===================================================================
# Code and URL protection
# ===================================================================

class TestCodeProtection:
    """Code blocks and inline code should never be compressed."""

    def test_spacing_in_inline_code_is_kept(self):
        assert compress("Run  `ls   -la`  now.", level=1) == "Run `ls   -la` now."

    def test_a_block_holding_a_backtick_is_kept(self):
        code = "```\nsep = '`'\nif x:\n    run()\n```"
        assert compress(code, level=1) == code

    # A later match can take in an earlier one; both must still come back.
    @pytest.mark.parametrize("text", [
        "Call https://api.example.gov/v1/`id` to read it.",
        "Type ` to open.\n```\nrm -rf /tmp/cache\n```\nThen type ` to close.",
    ])
    def test_nothing_is_replaced_by_a_placeholder(self, text):
        assert compress(text, level=1) == text

    @pytest.mark.parametrize("level", [1, 2])
    def test_indentation_in_a_code_block_is_kept(self, level):
        code = "```python\ndef f(x):\n    if x:\n        return 1\n```"
        assert compress(f"Use   this:\n{code}", level=level) == f"Use this:\n{code}"

    def test_code_block_preserved(self):
        text = "Basically, use this:\n```python\nimport torch\nbasically = True\n```"
        result = compress(text, level=1)
        assert "```python" in result
        assert "import torch" in result
        assert "basically = True" in result

    def test_inline_code_preserved(self):
        text = "Use `basically_flag = True` to enable it."
        result = compress(text, level=1)
        assert "`basically_flag = True`" in result

    def test_url_preserved(self):
        text = "Basically, visit https://pytorch.org/docs for info."
        result = compress(text, level=1)
        assert "https://pytorch.org/docs" in result

    def test_multiple_urls_preserved(self):
        text = "See https://a.com and https://b.com for details."
        result = compress(text, level=1)
        assert "https://a.com" in result
        assert "https://b.com" in result


# ===================================================================
# Confidence qualifier preservation
# ===================================================================

class TestConfidenceQualifiers:
    """Confidence qualifiers must be preserved."""

    def test_may_preserved(self):
        result = compress("This may cause issues with large batches.", level=1)
        assert "may" in result

    def test_likely_preserved(self):
        result = compress("This is likely the best approach.", level=1)
        assert "likely" in result

    def test_approximately_context_preserved(self):
        result = compress("The latency is approximately 10ms.", level=1)
        assert "approximately" in result

    def test_possibly_preserved(self):
        result = compress("This could possibly fail under load.", level=1)
        assert "possibly" in result


# ===================================================================
# Attribution preservation
# ===================================================================

class TestAttributionPreservation:
    """Expert attribution phrases must not be mangled."""

    def test_according_to_preserved(self):
        text = "According to Alice Smith the model is accurate."
        result = compress(text, level=1)
        assert "According to Alice Smith" in result

    def test_as_noted_by_preserved(self):
        text = "As noted by Bob Jones this approach works."
        result = compress(text, level=1)
        assert "as noted by Bob Jones" in result.lower() or "As noted by Bob Jones" in result


# ===================================================================
# Level 2 -- deduplication + aggressive trimming
# ===================================================================

# ===================================================================
# Compression ratio and statistics
# ===================================================================


def test_text_that_imitates_a_placeholder_is_not_expanded():
    # Each block names the one before it twice, so expanding them doubles each time.
    text = "`x`" + "".join(
        f" `\x00PROTECTED_{n}\x00\x00PROTECTED_{n}\x00`" for n in range(16))
    assert len(compress(text, level=1)) <= len(text)
