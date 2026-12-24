"""PII scrubber -- detect and remove personally identifiable information.

Supports SSN, email, phone, credit card, and IP address patterns.
"""
import re
import logging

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
    counts: dict[str, int] = {}
    scrubbed = text

    passes = list(PII_PATTERNS.items())
    if "_" in text:
        passes += _BESIDE_UNDERSCORE.items()
    for pii_type, pattern in passes:
        matches = pattern.findall(scrubbed)
        if matches:
            counts[pii_type] = counts.get(pii_type, 0) + len(matches)
            scrubbed = pattern.sub(replacement, scrubbed)

    return scrubbed, counts


def detect_pii(text: str) -> dict[str, list[str]]:
    """Detect PII without removing it.

    Parameters
    ----------
    text:
        Input text to scan.

    Returns
    -------
    dict[str, list[str]]
        Maps each PII type to a list of matched strings found.
        Only includes types with at least one match.
    """
    found: dict[str, list[str]] = {}

    masked = text
    for pii_type, pattern in PII_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            found[pii_type] = matches
        masked = pattern.sub("[REDACTED]", masked)
    for pii_type, pattern in _BESIDE_UNDERSCORE.items():
        matches = pattern.findall(masked)
        if matches:
            found.setdefault(pii_type, []).extend(matches)

    return found
