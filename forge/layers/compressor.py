"""AAAK passage compression for NeuralForge.

The model is asked to quote these passages, so level 1, which is what runs,
changes no words: no abbreviations and no dropping of phrases.

Levels:
    0 -- Unchanged
    1 -- Extra spaces and blank lines removed

Closed ``` blocks and inline code are left exactly as written.
"""
import re
import logging

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Protected patterns (never compressed)
# ------------------------------------------------------------------

# Code blocks: ```...``` or `...`
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`]+`")

# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def compress(text: str, level: int = 1) -> str:
    """Shorten text, changing no words at level 1.

    Parameters
    ----------
    text:
        The text to compress.
    level:
        Compression level (0=none, 1=spacing).

    Returns
    -------
    str
        The compressed text.
    """
    if level <= 0 or not text.strip():
        return text

    # Set code aside
    protected: dict[str, str] = {}
    # NUL marks a placeholder, so text that holds one could imitate it.
    result = _protect(text.replace("\x00", ""), protected)

    # Collapse runs of spaces and blank lines, while code is still set aside
    result = re.sub(r"[ \t]+", " ", result)
    result = re.sub(r"\n(?: ?\n){2,}", "\n\n", result)

    # Restore protected blocks
    return _restore(result.strip(), protected)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

_PLACEHOLDER_PREFIX = "\x00PROTECTED_"


def _protect(text: str, store: dict[str, str]) -> str:
    """Replace code blocks and inline code with placeholders."""
    counter = 0

    def _replace(match: re.Match) -> str:
        nonlocal counter
        key = f"{_PLACEHOLDER_PREFIX}{counter}\x00"
        store[key] = match.group(0)
        counter += 1
        return key

    text = _CODE_BLOCK_RE.sub(_replace, text)
    text = _INLINE_CODE_RE.sub(_replace, text)
    return text


def _restore(text: str, store: dict[str, str]) -> str:
    """Restore protected blocks from placeholders."""
    # Newest first: a later match can hold an earlier placeholder.
    for key, value in reversed(store.items()):
        text = text.replace(key, value)
    return text
