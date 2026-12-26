"""Numbers that documents give their parts: AC-11, 3.5.3, IR.L3-3.6.1e, 252.204-7009.

To an embedding such a number means next to nothing, so the passage that defines it is
rarely among the nearest ones. A question that names one is also answered by looking it up.
"""
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Optional

_NUMBER = (
    r"(?:"
    r"[A-Z]{2}\.L[1-3]-[A-Z0-9]{1,2}(?:\.[A-Z0-9]{1,5}){2}"  # CMMC practice: IR.L3-3.6.1e
    r"|[A-Z]{2}-\d{1,2}"                                     # control: AC-11
    r"|\d{1,2}(?:\.\d{1,2}){2}e?"                            # requirement: 3.5.3, 03.05.03, 3.1.1e
    r"|\d{2,3}\.\d{3}-\d{2,4}"                               # clause: 252.204-7009
    r")"
)
# A clause may be followed by a paragraph. FAR 52.204-21(b)(1)(vii) is also the number of
# a CMMC Level 1 practice, MP.L1-b.1.vii.
_NAMED = re.compile(
    rf"(?<![\w.-])({_NUMBER})(?![\w-]|\.\w)(?:\(([a-z])\)\((\d)\)\(([ivx]{{1,5}})\))?", re.IGNORECASE
)
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
# Then a title or a sentence: "AC-11 DEVICE LOCK", "3.6.1E \u2013 SECURITY", "3.5.3. Use". A
# period with nothing after it on the line ends a sentence that mentions the number.
_TITLE_NEXT = r"(?:\.[ \t]+|[ \t]*[\u2013\u2014:-]\s*|\s*)(?=(?-i:[A-Z]))"
# With (1) it is a row for a control's enhancement: in a table, not in the control's own text.
_HEADING = re.compile(
    rf"\n[ \t]*((?i:{_NUMBER}))(\(\d+\))?(?![\w(\[]|[.-]\w){_TITLE_NEXT}"
)
_CONTENTS_PAGE = re.compile(r"\.{4,}|(?:\. ){4,}")

_MOST_NUMBERS = 3        # looked up for one question
_SHORTEST_DEFINITION = 130  # characters; a table row or a line of contents has less
_LONGEST_NUMBER = 40     # characters, with room for what shows that a title follows


def named_numbers(question: str) -> list[str]:
    """The numbers *question* names, in capitals, each once and the first few only."""
    numbers: dict[str, None] = {}
    for match in _NAMED.finditer(question.translate(_DASHES)):
        # Level 2 practices are SP 800-171 requirements, which other documents number plainly.
        numbers[match[1].upper().partition(".L2-")[2] or match[1].upper()] = None
        if match[2]:
            numbers[f"{match[2]}.{match[3]}.{match[4]}".upper()] = None
    return list(numbers)[:_MOST_NUMBERS]


def _zeros(number: str, width: int) -> str:
    return re.sub(r"(?<!\d)\d{1,2}(?!\d)", lambda m: f"{int(m[0]):0{width}d}", number)


def spellings(number: str) -> list[str]:
    """*number* without and with leading zeros: SP 800-171 Rev. 3 writes 3.5.3 as 03.05.03."""
    if re.fullmatch(r"[A-Z]{2}-\d+|[\d.]+", number):
        return list(dict.fromkeys([_zeros(number, 1), _zeros(number, 2)]))
    return [number]


def _words(number: str) -> list[str]:
    return [str(int(w)) if w.isdigit() else w.upper() for w in re.findall(r"\w+", number)]


@dataclass(frozen=True)
class Definition:
    """How a passage defines a number."""

    as_written: bool  # with the same leading zeros, or none
    ends_here: bool   # the next numbered heading is in the same passage
    practice: bool = field(default=False, compare=False)  # as in AC.L2-3.1.3: not a mere section
    length: int = field(default=0, compare=False)


def may_define(text: str, number: str) -> bool:
    """Whether *text* defines *number*, or would if enough text followed where it is cut off."""
    return definition(text, number, more="x" * _SHORTEST_DEFINITION) is not None


def definition(text: str, number: str, more: str = "") -> Optional[Definition]:
    """How *text* defines *number*, or ``None`` if it does not, or only mentions it.

    It does when a line starts with the number and a title or sentence, and enough text
    follows before the next numbered heading. *more* is the text after the passage: a
    heading can be its last line.
    """
    written = r"[^\w\n]{1,2}\n?".join(
        f"0?{word}" if word.isdigit() else re.escape(word) for word in _words(number)
    )
    start = re.compile(
        rf"(?:^|\n)[ \t]*([A-Z]{{2}}\.L[1-3]-)?({written})(?![\w(\[]|[.-]\w){_TITLE_NEXT}",
        re.IGNORECASE,
    )
    whole = f"{text}\n{more}"
    ends = _other_headings(whole, number)
    end: Optional[int] = 0
    best = None
    defined_to: Optional[int] = -1
    for match in start.finditer(text):
        while end is not None and end < match.end():
            end = next(ends, None)
        if end == defined_to:
            continue  # the number again, further down the same section
        if section_end(whole[match.end():match.end() + _LONGEST_NUMBER], number) == 0:
            continue  # a list of numbers
        contents = _CONTENTS_PAGE.search(whole, match.end(), len(whole) if end is None else end)
        section = whole[match.end():contents.start() if contents else end]
        length = len(" ".join(section.split()))
        if length >= _SHORTEST_DEFINITION:
            defined_to = end
            if best is None or length > best.length:
                same = re.findall(r"\w+", match[2].upper()) == re.findall(r"\w+", number.upper())
                ends_here = end is not None and end <= len(text)
                best = Definition(same, ends_here, bool(match[1]), length)
    return best


def _other_headings(text: str, number: str) -> Iterator[int]:
    """Where each heading with another number than *number* starts."""
    for match in _HEADING.finditer(f"\n{text}"):
        # A guide repeats the number at the top of each page of its section.
        if match[2] or _words(match[1])[-len(_words(number)):] != _words(number):
            yield match.start()


def section_end(text: str, number: str) -> Optional[int]:
    """Where the first heading with another number than *number* starts, if there is one."""
    return next(_other_headings(text, number), None)
