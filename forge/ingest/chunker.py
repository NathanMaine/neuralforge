"""Text chunker with configurable size and overlap."""
import logging
import re

logger = logging.getLogger(__name__)

# A control heading in a catalog: an all-capitals line such as "AC-11 DEVICE
# LOCK" with "Control:" or a withdrawal note under it. The second half matters:
# table rows and lines like "FY-24 BUDGET SUMMARY" look the same without it.
_CONTROL_HEADING = re.compile(
    r"^[ \t]*[A-Z]{2}-\d{1,2}[ \t]+[A-Z][^\n]*"
    r"(?=\n(?:[ \t]*\n){0,2}[ \t]*(?:Control:|\[Withdrawn))",
    re.MULTILINE,
)
_LONGEST_HEADING = 100
_SMALLEST_SECTION = 150  # anything shorter is not left to stand alone


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    """Split *text* into chunks of approximately *chunk_size* characters.

    Parameters
    ----------
    text:
        The input text to chunk.
    chunk_size:
        Target number of characters per chunk.
    overlap:
        Number of characters to overlap between consecutive chunks.
        Must be less than *chunk_size*.

    Returns
    -------
    list[str]
        List of non-empty text chunks.

    Raises
    ------
    ValueError
        If *chunk_size* < 1 or *overlap* >= *chunk_size* or *overlap* < 0.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")

    if not text or not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(text)
    step = chunk_size - overlap

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


def chunk_document(text: str) -> list[str]:
    """Cut a document as :func:`chunk_text` does, restarting at control headings.

    A catalog control is short and is looked up as a whole, so it should not
    begin in the middle of a passage about the control before it. Text with no
    such heading is cut exactly as :func:`chunk_text` cuts it.
    """
    starts = [
        match.start() for match in _CONTROL_HEADING.finditer(text or "")
        if len(line := match.group().strip()) <= _LONGEST_HEADING
        and not any(c.islower() for c in line)
    ]
    if not starts:
        return chunk_text(text)

    # A control too short to stand alone stays with the one before it.
    edges = sorted({0} | {
        start for start, end in zip(starts, starts[1:] + [len(text)])
        if len(text[start:end].strip()) >= _SMALLEST_SECTION
    })
    # So does a short preamble, with the first control.
    if len(edges) > 1 and len(text[:edges[1]].strip()) < _SMALLEST_SECTION:
        del edges[1]

    size, overlap = 500, 50
    chunks: list[str] = []
    for start, end in zip(edges, edges[1:] + [len(text)]):
        section = text[start:end].strip()
        # A last window holding only the overlap would repeat the one before.
        for at in range(0, max(len(section) - overlap, 1), size - overlap):
            # A short remainder is taken as a full last window, not a fragment:
            # one passed for any question that named the document.
            if at and len(section) - at < _SMALLEST_SECTION:
                at = len(section) - size
            chunk = section[at:at + size].strip()
            if chunk:
                chunks.append(chunk)
    return chunks
