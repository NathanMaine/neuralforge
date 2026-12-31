"""PII scrubber -- detect and remove personally identifiable information.

Supports SSN, email, phone, credit card, and IP address patterns.
"""
import ipaddress
import re
import logging
from collections.abc import Callable
from typing import Optional

logger = logging.getLogger(__name__)

_END = r"(?![^\W_])"  # no letter or digit follows

PII_PATTERNS: dict[str, re.Pattern] = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    # The lookbehind lets a match start only at the head of a run of local-part
    # characters. Starting anywhere else is quadratic on long dotted text.
    # Repeated, so that addresses joined by "_" go together: after the first
    # one the lookbehind would not let the next one start.
    "email": re.compile(
        r"(?<![A-Za-z0-9._%+-])(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}" + _END + r")++"
    ),
    # DFARS clause numbers (252.204-7012) have the shape of a phone number.
    "phone": re.compile(
        r"\b(?:\+?1[-.\s]?)?\(?(?!252\.\d{3}-7\d{3}\b)"
        r"\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
    ),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    # Not section numbers (4.2.2.1: four single digits, so public resolvers
    # such as 8.8.8.8 stay too) and not the tail of a longer number (an OID).
    # A number after the quad is allowed: tools print address.port.
    "ip_address": re.compile(
        r"\b(?<!\d\.)(?!(?:\d\.){3}\d\b)"
        r"(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
    ),
}


# "_" is a word character, so \b above does not see where a number starts or
# ends in "W2_123-45-6789". These run afterwards and treat it as a separator.
# Running them second means nothing masked above can be left visible. Each
# tries its first character before looking behind, which keeps it quick.
_BESIDE_UNDERSCORE: dict[str, re.Pattern] = {
    "ssn": re.compile(r"\d(?<![^\W_]\d)\d{2}-\d{2}-\d{4}" + _END),
    "phone": re.compile(
        r"(?=[+(\d])(?:(?<![^\W_])(?=\d)|(?<=\w)(?=[+(]))"
        r"(?:\+?1[-.\s]?)?\(?(?!252\.\d{3}-7\d{3}" + _END + r")"
        r"\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}" + _END
    ),
    "credit_card": re.compile(
        r"\d(?<![^\W_]\d)\d{3}[-\s]?(?:\d{4}[-\s]?){2}\d{4}" + _END),
    "ip_address": re.compile(
        r"(?=\d)(?<![^\W_])(?<!\d\.)(?!(?:\d\.){3}\d" + _END + r")"
        r"(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)" + _END
    ),
}


def _ipv6(found: re.Match) -> Optional[str]:
    """One machine's address: a number, a group of three, and three groups or more.

    ``Add::add``, ``1::2`` and the slice ``x[::1000]`` parse too, and ``fe80::`` names a network.
    """
    address = found["hide"]
    if address.endswith(":") and not address.endswith("::"):  # the colon of the sentence
        address = address[:-1]
    try:
        ipaddress.IPv6Address(address)
    except ValueError:
        return None
    groups = [group for group in address.split(":") if group]
    if (address.endswith("::") or len(groups) + ("." in address) < 3
            or not any(len(group) >= 3 for group in groups) or not any(c.isdigit() for c in address)):
        return None
    return address


def _full_address(found: re.Match) -> Optional[str]:
    """Eight groups that are no plain list of numbers: one has a letter, or is all zeros as addresses write it."""
    groups = found["hide"].split(":")
    if not any(group in ("0", "0000") or any(c.isalpha() for c in group) for group in groups):
        return None
    return _ipv6(found)


def _international(found: re.Match) -> Optional[str]:
    """A number written with a "+", without what follows it, or None if it is something else."""
    number = found["hide"]
    gaps = "".join(_BETWEEN_DIGITS)

    def before(end: int) -> str:
        """The number up to the last gap before *end*, or nothing."""
        return number[:max(0, *(number.rfind(mark, 0, end) for mark in _BETWEEN_DIGITS))].rstrip(gaps)

    while sum(c.isdigit() for c in number) > 15:  # a year or a count stood behind it
        number = before(len(number))
    if number.count(".") == 1:  # one dot: a decimal stood behind it, or it is one
        number = before(number.index("."))
    return number if sum(c.isdigit() for c in number) >= 10 else None


def _passes_the_card_check(found: re.Match) -> bool:
    """Luhn's check, which every payment card number passes and one in ten others does."""
    digits = [int(c) for c in found["hide"] if c.isdigit()][::-1]
    return (sum(digits[::2]) + sum(sum(divmod(2 * d, 10)) for d in digits[1::2])) % 10 == 0


def _if(accepts: Callable[[re.Match], bool]) -> Callable[[re.Match], Optional[str]]:
    return lambda found: found["hide"] if accepts(found) else None


# A space (also the kinds that do not break a line), a dot, a slash, a hyphen or a dash
_BETWEEN_DIGITS = (" ", "\u00a0", "\u202f", ".", "/", "-", "\u2013")
_GAP = "[" + re.escape("".join(_BETWEEN_DIGITS)) + "]"

# Forms that their shape alone does not prove. Each may hide the start of the group "hide": as much
# of it as its function returns. Where a gap or a bracket has to come before the next digits, a run
# of digits can be read in one way only, so a long one takes no longer than a short one.
_CHECKED: tuple[tuple[str, re.Pattern, Callable[[re.Match], Optional[str]]], ...] = (
    # Nine digits are a social security number only where the text calls them one
    ("ssn", re.compile(
        r"(?i)(?<![a-z])(?:ssn|social security)(?:s(?![a-z]))?"
        r"(?:[ \t]{0,3}(?:number|no\.?|\(ssn\))){0,2}(?![a-z])(?:\s+is\b)?"
        r"""[\s:#=.,|"'()\[\]\-]{0,8}(?P<hide>\d{3} ?\d{2} ?\d{4})(?![\d\-])"""), _if(lambda found: True)),
    # It may follow "IP:" or a label, and a ":" that ends a sentence about it may follow. It does not
    # start after a group of four: that is the middle of a longer list, such as a key's fingerprint.
    ("ip_address", re.compile(
        r"(?<![^\W_])(?<![0-9A-Fa-f]{4}:)(?P<hide>[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){1,6}"
        r"(?::(?:\d{1,3}(?:\.\d{1,3}){3}|[0-9A-Fa-f]{0,4}))?)(?![^\W_])(?!:[0-9A-Fa-f:])(?!\.\d)"),
        _ipv6),
    # All eight groups written out, then ":port". The pattern above takes no address that a ":" and
    # digits follow, since that can be the middle of a longer list. A key of nine groups has the same
    # shape, so only the ranges that machines use: global (2000::/3), private and link local, and not
    # nine numbers in a row.
    ("ip_address", re.compile(
        r"(?<![^\W_])(?<![0-9A-Fa-f]{4}:)(?P<hide>(?:[23][0-9A-Fa-f]{3}|[Ff][CcDd][0-9A-Fa-f]{2}|[Ff][Ee][89AaBb][0-9A-Fa-f])"
        r"(?::[0-9A-Fa-f]{1,4}){7})"
        r"(?=:\d{1,5}(?![^\W_])(?!:[0-9A-Fa-f])(?!\.\d))"),
        _full_address),
    # "+1" numbers are US ones, which the phone pattern above takes. Either groups after a country
    # code, with or without the area code written into it, or 10 to 13 digits run together. Not a
    # date: "+2024-01-15" is an added line.
    ("phone", re.compile(
        r"(?<![\w+])(?P<hide>\+(?!(?:19|20)\d\d(?:[\-./]?\d\d){2}(?!\d))[2-9](?:\d{9,12}+(?!\w)|"
        r"\d{0,7}+\)?+(?:(?:" + _GAP + r"\(?+|\(|(?<=\)))\d{1,12}+\)?+){1,8}(?!\w)))"), _international),
    ("credit_card", re.compile(
        r"(?<![^\W_])(?<!\d\.)(?P<hide>3[47]\d{2}[\- ]?\d{6}[\- ]?\d{5})(?![^\W_])(?!\.\d)"),
        _if(_passes_the_card_check)),
)


def scrub_pii(text: str, replacement: str = "[REDACTED]") -> tuple[str, dict[str, int]]:
    """Remove PII from text.

    Parameters
    ----------
    text:
        Input text to scrub.
    replacement:
        String to replace PII matches with.

    Returns
    -------
    tuple[str, dict[str, int]]
        ``(scrubbed_text, counts)`` where *counts* maps each PII type
        to the number of occurrences removed.
    """
    found: list[tuple[int, int, str]] = []  # where each one starts and ends, and its kind

    # The patterns above, one after the other. What one has found is blanked out for the next,
    # which keeps the positions.
    left = text
    passes = list(PII_PATTERNS.items())
    if "_" in text:
        passes += _BESIDE_UNDERSCORE.items()
    for pii_type, pattern in passes:
        def blank(match: re.Match, pii_type=pii_type) -> str:
            found.append((*match.span(), pii_type))
            return "]" * len(match[0])

        left = pattern.sub(blank, left)  # one copy of the text, however many matches

    # The checked ones look at the text as it was, so what runs into another is taken whole
    for pii_type, pattern, hidden_part in _CHECKED:
        for match in pattern.finditer(text):
            part = hidden_part(match)
            if part:
                start = match.start("hide")
                found.append((start, start + len(part), pii_type))

    # Those that overlap are one, counted as the kind of the longest
    merged: list[list] = []
    for start, end, pii_type in sorted(found):
        if merged and start < merged[-1][1]:
            last = merged[-1]
            if end - start > last[2]:
                last[2:] = [end - start, pii_type]
            last[1] = max(last[1], end)
        else:
            merged.append([start, end, end - start, pii_type])

    counts: dict[str, int] = {}
    kept, after = [], 0
    for start, end, _, pii_type in merged:
        kept += [text[after:start], replacement]
        after = end
        counts[pii_type] = counts.get(pii_type, 0) + 1
    return "".join(kept) + text[after:], counts
