"""Publications that have a number and an edition: NIST SP 800-171 Rev. 2, FIPS 140-3, DoDI 5200.48.

SP 800-171A is not SP 800-171, and one edition is not another, so both are compared whole.
"""
import re
from collections.abc import Iterator
from typing import NamedTuple, Optional

from forge import config
from forge.ingest.document_loader import is_withdrawn

_GAP = r"[\s._-]*"  # file names use any of these for a space, or none at all
_PUBLICATION = re.compile(
    rf"""(?<![a-z0-9])(?:
        (?:(?:nist{_GAP})?(?:special{_GAP}publication(?:{_GAP}\(sp\))?|sp)
            |nist(?!{_GAP}(?:19|20)\d\d-(?:0[1-9]|1[0-2])(?!\d))){_GAP}  # and not a date
            (?P<sp>(?:\d{{3,4}}-\s?|800_)\d{{1,3}}[a-g]?)
        | (?:nist{_GAP})?fips(?:{_GAP}pub(?:lication|s)?)?{_GAP}(?P<fips>\d{{2,3}})
        | dod{_GAP}(?P<kind>instruction|manual|directive|[imd]){_GAP}(?P<dod>\d{{4}}\.\d{{1,2}})
    )
    (?:[\s._,-]*(?P<unit>vol(?:ume)?|part|pt|(?<=\d)v)[\s._]*(?P<which>\d{{1,2}}|i{{1,3}}|iv)
        (?=r\d|[\W_]|$))?
    (?:[\s._,(-]*(?:revision|rev|r)[\s._]*(?P<edition>\d{{1,2}})|-(?P<suffix>\d{{1,2}})(?!\d|\.\d))?
    (?![a-z0-9])""",
    re.IGNORECASE | re.VERBOSE,
)
_ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}

# NIST's own cover line, "NIST Special Publication 800", stands above the number.
_COVER_LINE = re.compile(r"^\s*NIST Special Publication 800\s+(?=NIST)")
# A publisher's own copy says what it is. NIST's withdrawal notice names the publication behind it.
# And since about 2013 its title page gives the address of the publication, then the date and the
# department. The address alone says nothing: it is on every page, and others quote it. A draft has
# ".ipd", ".2pd", ".iwd" or once "-draft" at the end of it. The DoD names the office that an
# issuance comes from.
_NOTICE_NUMBER = re.compile(r"Withdrawn Publication\s+Series/Number\s")
_TITLE_PAGE = re.compile(
    r".{0,2000}?This publication is available free of charge from:?\s*\S*10\.6028/(\S*-\s\S+|\S+)"
    r"\s(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r" (?:\d{1,2}, )?20\d\d\s(?:(?!This publication is).){0,120}?U\.\s?S\. Department of Commerce")
_ANOTHER_SERIES = re.compile(r"NIST\.(?!SP\.800|FIPS)")
_OF_A_DRAFT = re.compile(r"\.[if\d]?(?:w|pr?)d(?![a-z])|draft", re.IGNORECASE)
_ISSUANCE = re.compile(
    r"DoD (?:instruction|manual|directive)\b.{1,300}?\bOriginating Component:", re.IGNORECASE)
# NIST records what a publication replaced in its history, with the address of that one, and on
# the cover of a FIPS.
_HISTORY = re.compile(
    r"Approved by the NIST Editorial Review Board on \S+ Supersedes .{1,200}?\bhttps?://\S*10\.6028/(\S+)")
_FIPS_COVER = re.compile(
    r"Federal Information Processing Standards Publication \(Supersedes (FIPS[^()]{1,20})\)", re.IGNORECASE)
# How NIST marks a draft after its number: an initial public one, the final one, a working draft.
_STAGES = "ipd|fpd|iwd|iprd"
# After the number, a title begins with a capital.
_GOES_ON = re.compile(rf"[\s,]+(?!(?:{_STAGES})\b)[a-z]")

# As words, also in a file name, where "_" stands for a space: not "drafting".
DRAFT = re.compile(
    rf"(?<![a-z])(?:draft|{_STAGES}|for[\s_-]+public[\s_-]+comments?)(?![a-z])"
    r"|(?<![a-z0-9])\dpd(?![a-z0-9])", re.IGNORECASE)
COVER = 300  # characters in which a document says that it is a draft


class Publication(NamedTuple):
    number: str  # with its letter and volume, which make it another publication
    edition: Optional[int] = None

    def __str__(self) -> str:
        if self.edition is None:
            return self.number
        return f"{self.number}{'-' if self.number.startswith('FIPS') else ' Rev. '}{self.edition}"


# 32 CFR 170.14 and 170.16 to 170.18 name these two editions, and NIST has replaced both.
_STILL_REQUIRED = {
    Publication("NIST SP 800-171", 2): config.LEVEL_2,
    Publication("NIST SP 800-171A"): config.LEVEL_2,  # June 2018
}


def still_required(publication: Optional[Publication]) -> Optional[str]:
    """What still requires this edition although it was replaced, if anything does."""
    return _STILL_REQUIRED.get(publication) if publication else None


def plain_dashes(text: str) -> str:
    """*text*, as long as before, with "-" for every kind of hyphen and dash."""
    for dash in "\u00ad\u2010\u2011\u2012\u2013\u2014\u2212":  # many times faster than translate()
        text = text.replace(dash, "-")
    return text


def named(text: str) -> Iterator[tuple[Publication, int, int]]:
    """Every publication that *text* names, with where that starts and ends."""
    for match in _PUBLICATION.finditer(plain_dashes(text)):
        if match["sp"]:
            number = f"NIST SP {''.join(match['sp'].split()).replace('_', '-').upper()}"
        elif match["fips"]:
            number = f"FIPS {match['fips']}"
        else:
            number = f"DoD{match['kind'][0].upper()} {match['dod']}"
        if match["which"]:
            which = match["which"].lower()
            unit = "Part" if match["unit"].lower().startswith("p") else "Vol."
            number += f" {unit} {_ROMAN.get(which, which)}"
        edition = match["edition"] or match["suffix"]
        yield Publication(number, int(edition) if edition else None), match.start(), match.end()


def _named_first(text: str, sentence: bool = False) -> tuple[Optional[Publication], bool]:
    """The first publication that *text* names, and whether *text* starts with it.

    In a *sentence* it does not count as the start if the sentence goes on from there.
    """
    found, start, end = next(named(text), (None, 0, 0))
    return found, not text[:start].strip(" _\"'") and not (sentence and _GOES_ON.match(text, end))


def whole_number(text: str) -> Optional[Publication]:
    """The publication whose number is all that *text* says."""
    found, start, end = next(named(text), (None, 0, 0))
    return None if (text[:start] + text[end:]).strip(" .") else found


def _says_itself(opening: str) -> Optional[str]:
    """The words in which a publisher's own copy gives its number first, if it is one."""
    notice = _NOTICE_NUMBER.search(opening) if is_withdrawn(opening) else None
    if notice:
        return opening[notice.end():]
    page = _TITLE_PAGE.match(opening)
    if page and _ANOTHER_SERIES.match(page[1]):  # such as a handbook, which can be called like what it is about
        return page[1]
    if DRAFT.search(opening[:COVER]):
        return None
    if page and not _OF_A_DRAFT.search(page[1]):
        opens, starts = _named_first(_COVER_LINE.sub("", opening))
        if opens and starts and opens == _named_first(page[1])[0]:  # and is no document with a copy of that page
            return page[1]
    return opening if _ISSUANCE.match(opening) else None


def own_number(opening: str) -> Optional[Publication]:
    """The publication that a document says it is, in its publisher's own form.

    A document about a publication has its name, but not that form.
    """
    found, starts = _named_first(_says_itself(opening) or "")
    return found if starts else None


def predecessor(opening: str) -> Optional[Publication]:
    """The publication that this one replaced, if its publisher has recorded that in its own form."""
    record = _HISTORY.search(opening) or _FIPS_COVER.search(opening)
    return _named_first(record[1])[0] if record else None


def identity(title: str, source: str, opening: str = "") -> Optional[Publication]:
    """The publication that a document is: the one it says itself, or else by its title and file
    name, or else by its first words.

    Those also give the edition if the names leave that out. A document about a publication
    names it too, but further on or in a sentence.
    """
    if _says_itself(opening):
        return own_number(opening)
    opens, starts = _named_first(_COVER_LINE.sub("", opening), sentence=True)
    names = [_named_first(name) for name in (title, source)]
    if not any(found for found, _ in names):
        names = [(opens, starts)]
    own = [found for found, first in names if found and first]
    about = {found.number for found, first in names if found and not first}
    numbers = {publication.number for publication in own}
    editions = {publication.edition for publication in own} - {None}
    if len(numbers) != 1 or numbers & about or len(editions) > 1:
        return None
    number = numbers.pop()
    if not editions and opens and starts and opens.number == number:
        return opens
    return Publication(number, editions.pop() if editions else None)
