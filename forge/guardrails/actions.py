"""Custom guardrail actions for NeuralForge.

``rails.py`` registers the actions that the Colang flows call, and uses
``mask_history`` to mask the messages sent to the model.
"""
import json
import logging
import re
from itertools import islice, takewhile

from forge.ingest.pii_scrubber import scrub_pii

logger = logging.getLogger(__name__)

_OPENERS = {
    "A", "An", "The", "This", "That", "These", "Those", "It", "Our", "Your", "His",
    "Her", "Their", "Each", "Some", "Most", "However", "Also", "Context", "Source",
}

def log_rail_decision_sync(rail_name: str, decision: bool, reason: str) -> None:
    """Audit line for a rail decision. The query text is left out on purpose."""
    status = "ALLOWED" if decision else "BLOCKED"
    # Refusals log as warnings so they appear without extra logging setup.
    level = logging.INFO if decision else logging.WARNING
    logger.log(level, "[RAIL_AUDIT] rail=%s | status=%s | reason=%s", rail_name, status, reason)


# Values the model server matches on, and image data that masking would corrupt.
_UNMASKED = ("role", "type", "id", "tool_call_id", "image_url")


def mask_history(messages: list[dict]) -> list[dict]:
    """Copy *messages* with personal data masked outside operator instructions."""

    def mask(value, keep=()):
        if isinstance(value, dict):
            return {
                key: item if key in keep
                else mask_arguments(item) if key == "arguments" and isinstance(item, str)
                else mask(item, keep)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [mask(item, keep) for item in value]
        if isinstance(value, str):
            return scrub_pii(value)[0]
        if isinstance(value, (int, float)):
            masked = scrub_pii(str(value))[0]
            return value if masked == str(value) else masked
        return value

    def mask_arguments(text):
        """Mask a tool call's JSON arguments so that they stay valid JSON."""
        try:
            return json.dumps(mask(json.loads(text)), ensure_ascii=False)
        except (ValueError, RecursionError):
            return scrub_pii(text)[0]

    return [
        message if message.get("role") in ("system", "developer")
        else mask(message, _UNMASKED)
        for message in messages
    ]


async def mask_pii(text: str) -> str:
    """Input rail: replace personal data before the model sees it."""
    return scrub_pii(text)[0]


async def find_unknown_experts(text: str, passages: str = "") -> bool:
    """Output rail: does *text* credit someone our material does not mention?

    That is the names in the knowledge graph and *passages*, what the model was given.
    """
    from forge.api.main import get_graph_engine

    engine = get_graph_engine()
    if engine is None:
        return False
    known = [re.findall(r"\w+", node.name.lower()) for node in engine.get_all_experts()]
    known.append(re.findall(r"\w+", passages.lower()))
    return any(not _is_known(name, known) for name in _credited_names(text))


async def append_attribution_warning(text: str) -> str:
    """Output rail: keep the answer and say that a credit is unverified."""
    log_rail_decision_sync("output_attribution", False, "unknown expert credited")
    return (
        f"{text}\n\n[NeuralForge could not verify every expert credited above "
        "against its knowledge base.]"
    )


_HONORIFICS = {"Dr.", "Prof.", "Mr.", "Mrs.", "Ms.", "Mx."}
# Line ends, honorifics, initials, words (with inner apostrophes or hyphens),
# punctuation. A name does not run on from a heading into the next line.
_TOKENS = re.compile(r"\n|(?:Dr|Prof|Mr|Mrs|Ms|Mx)\.|\b[^\W\d_]\.|\w+(?:['\u2019\-]\w+)*|[^\w\s]")
_CLAIM_VERBS = {"suggests", "recommends", "states", "argues", "claims", "notes", "explains"}


def _capitalized(tokens) -> list[str]:
    """The leading run of capitalized tokens, without possessive endings."""
    return [
        token.removesuffix("'s").removesuffix("\u2019s")
        for token in takewhile(lambda token: token[0].isupper(), tokens)
    ]


def _is_acronym(word: str) -> bool:
    """NIST, RFC or DoDI: an organisation or standard, not part of a name."""
    return len(word) > 1 and (word.isupper() or word[-1].isupper()) and not word.endswith(".")


def _credited_names(text: str) -> list[str]:
    """Names the text attributes a claim to.

    The "<Name> argues" form needs two capitalized words, so that ordinary
    sentence openers are not mistaken for people.
    """
    tokens = _TOKENS.findall(text)
    credited = []
    for i, token in enumerate(tokens):
        if token.lower() == "according" and tokens[i + 1:i + 2] == ["to"]:
            words = _capitalized(islice(tokens, i + 2, None))
            if not (words and _is_acronym(words[0])):
                credited.append((words, 1))
        elif token in _CLAIM_VERBS:
            before = (tokens[j] for j in range(i - 1, -1, -1))
            credited.append((_capitalized(before)[::-1], 2))
    names = []
    for words, minimum in credited:
        while words and (
            words[0] in _OPENERS or words[0] in _HONORIFICS or _is_acronym(words[0])
        ):
            words = words[1:]
        # "As NIST states" or "Volume II states", unlike "according to John SMITH".
        if minimum == 2 and any(map(_is_acronym, words)):
            continue
        if len(words) >= minimum:
            names.append(" ".join(words))
    return names


def _is_known(name: str, known: list[list[str]]) -> bool:
    """True if *name* is a run of words from an expert's name."""
    words = re.findall(r"\w+", name.lower())
    return any(
        words == full[i:i + len(words)]
        for full in known
        for i in range(len(full) - len(words) + 1)
    )


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------
