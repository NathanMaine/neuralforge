"""What comes after the mark: hiding a document, bringing it back, or removing it.

Each step is worked out from the library as it is, with what a person should know first.
"""
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Optional

from forge import config
from forge.cleanup import library, suggestions
from forge.cleanup.library import Document, Lookup
from forge.cleanup.record import By, Decision, Proposal, Replacement, State
from forge.cleanup.suggestions import Answered, Suggestion
from forge.core.utils import LONG_AGO, moment

# How often one current document may name an edition. If it does so more often, that edition is
# probably still required: a CMMC guide names SP 800-171 Rev. 2 hundreds of times.
_OFTEN = 20


class Stored:
    """The library as it was read, with what is decided about each document."""

    def __init__(self, documents: list[Document]):
        self.by_name = {document.name: document for document in documents}
        self.decisions = {document.name: library.standing(document) for document in documents}

    def get(self, creator: str, source: str) -> Optional[Document]:
        return self.by_name.get((creator, source))

    def in_state(self, state: str) -> list[tuple[Document, Decision]]:
        return [(document, self.decisions[name]) for name, document in self.by_name.items()
                if self.decisions[name].state == state]

    def cited_by(self, document: Document) -> Optional[Counter[tuple[str, str]]]:
        """How often each current document names the edition that *document* is.

        None if it has no number that could be looked for.
        """
        publication = document.publication
        if publication is None:
            return None
        return +Counter({other.name: other.cites[publication]
                         for other, _ in self.in_state("current") if other is not document})


# ---------------------------------------------------------------------------
# What stands in for a document
# ---------------------------------------------------------------------------

def _stored(newer: Replacement, lookup: Lookup) -> Optional[Document]:
    return lookup(newer.creator, newer.source) if newer.creator and newer.source else None


def _chain(newer: Replacement, lookup: Lookup) -> list[tuple[Replacement, Optional[State]]]:
    """*newer* and what replaced that in turn, each with its state if it is stored."""
    found = []
    for one in library.replacements(newer, lookup):
        document = _stored(one, lookup)
        found.append((one, library.standing(document).state if document else None))
    return found


def _is_no_copy(document: Document, reason: Optional[str], newer: Replacement, lookup: Lookup) -> bool:
    """Whether *newer*, which held the same text, has another one now."""
    copy = _stored(newer, lookup)
    return reason == "stored twice" and copy is not None and copy.stored_text != document.stored_text


def _wrong_with(
    document: Document, reason: Optional[str], newer: Optional[Replacement], lookup: Lookup,
) -> str:
    """Why *newer*, or what replaced that in turn, cannot take the place of *document*, if it cannot."""
    if newer is None:
        return "What replaced it is not known."
    if _is_no_copy(document, reason, newer, lookup):
        return f"The other copy, {newer.title}, has another text now."
    last, state = _chain(newer, lookup)[-1]
    if state == "current":
        return ""
    is_what = (f"{library.SAID[state]} itself" if state else "is not in the library any more" if last.source
               else "is not linked to a document in the library")
    return f"{'The other copy' if reason == 'stored twice' else 'What replaced it'}, {last.title}, {is_what}."


def _hole(document: Document, decision: Decision, lookup: Lookup) -> str:
    """Why nothing in the library stands in for a hidden document any more, or an empty string.

    Also empty if nobody said that the library holds what replaced it.
    """
    newer = decision.replaced_by
    if newer is None or newer.creator is None or newer.source is None:
        return ""
    findable = {"current", "outdated"} & {state for _, state in _chain(newer, lookup)}
    if findable and not _is_no_copy(document, decision.reason, newer, lookup):
        return ""
    return _wrong_with(document, decision.reason, newer, lookup)


# ---------------------------------------------------------------------------
# The next step
# ---------------------------------------------------------------------------

def _next(document: Document, decision: Decision, propose: Proposal, notes: Iterable[str], **more) -> Suggestion:
    """A step for a document that was decided about, with what showed that it is outdated."""
    return Suggestion(**{
        "creator": document.creator, "source": document.source, "title": document.called,
        "fingerprint": document.fingerprint, "propose": propose, "reason": decision.reason,
        "replaced_by": decision.replaced_by, "found_by": decision.found_by,
        "evidence": decision.evidence, "evidence_from": decision.evidence_from,
        "notes": tuple(notes), **more})


def _against(document: Document, decision: Decision, stored: Stored) -> list[str]:
    """What speaks against taking an outdated document out of all answers."""
    newer = decision.replaced_by
    notes = ["The page has changed since that was decided, and nobody has judged its new text."
             if decision.fingerprint != document.fingerprint else "",
             _wrong_with(document, decision.reason, newer, stored.get),
             # Nobody noted that, or a person cleared the note, or nothing but its name says what it is.
             *document.requirements]
    if document.left_behind_required_for:
        notes.append(f"Passages of an earlier upload go with it, and {document.left_behind_required_for} "
                     f"still requires them.")
    newer_ones = {(one.creator, one.source)
                  for one in (library.replacements(newer, stored.get) if newer else ())}
    notes += [f"{stored.by_name[name].called} names it {times} times, so it may still be required."
              for name, times in (stored.cited_by(document) or Counter()).most_common()
              if times > _OFTEN and name not in newer_ones]
    return [note for note in notes if note]


def to_hide(stored: Stored, by_the_rules: list[Suggestion]) -> list[Suggestion]:
    """The outdated documents that nothing requires, with notes on what speaks against hiding them.

    Not the ones for which a person said no. *by_the_rules* can tell what replaced one that was
    marked without that. Whoever marks a document by hand may want it found with its label.
    """
    certain = {s.name: s for s in by_the_rules if s.certain}
    found = []
    for document, decision in stored.in_state("outdated"):
        known = certain.get(document.name)
        if known and suggestions.names_the_replacement(known, decision):
            decision = suggestions.carried_out(known, decision, "rule")
        notes = _against(document, decision, stored)
        if decision.decided_by == "person" and not decision.found_by:
            notes.append("It was marked by hand, so it is not hidden without asking.")
        found.append(_next(document, decision, "hidden", notes))
    return [s for s in found if suggestions.is_open(s, stored.decisions[s.name])]


def required(stored: Stored) -> dict[str, str]:
    """The outdated documents that stay because something requires them, and what that is."""
    found = [(document, decision.required_for)
             for document, decision in stored.in_state("outdated") if decision.required_for]
    titles = Counter(document.called for document, _ in found)
    return {document.called if titles[document.called] == 1
            else f"{document.called} ({document.source}, {document.creator})": required_for
            for document, required_for in found}


def _days_since(at: str) -> int:
    since = moment(at)
    if since == LONG_AGO:  # changed by hand to something that cannot be read
        return 0
    return (datetime.now(timezone.utc) - since).days


def after_hiding(stored: Stored) -> list[Suggestion]:
    """What a person can do about the hidden documents: bring them back, or remove them.

    Back if nothing stands in for one any more. Otherwise it can go once it has been hidden for
    ``CLEANUP_WAIT_DAYS``.
    """
    found = []
    for document, decision in stored.in_state("hidden"):
        hole = _hole(document, decision, stored.get)
        if hole and "back" not in decision.declined:
            found.append(_next(document, decision, "back", (), evidence=hole, evidence_from=""))
            continue
        count = len(document.passages) + len(document.left_behind)
        removal = _next(document, decision, "removed", (
            f"Hidden since {decision.hidden_since[:10]}. Removing it deletes its "
            f"{count} passage{'s' if count > 1 else ''} from the database and keeps a backup.",
            *_against(document, decision, stored)), left_behind=document.left_behind_fingerprint)
        if _days_since(decision.hidden_since) >= config.CLEANUP_WAIT_DAYS and suggestions.is_open(
                removal, decision):
            found.append(removal)
    return found


def accepted(suggestion: Suggestion, document: Document, decision: Decision, by: By, **changes) -> Decision:
    """``suggestions.accepted``, unless there is more against it by now than it says. Blocking."""
    after = suggestions.accepted(suggestion, decision, by, **changes)
    newer = after.replaced_by
    if suggestion.propose == "outdated":
        gone = newer is not None and newer.source is not None and _stored(newer, library.get) is None
        against = [_wrong_with(document, after.reason, newer, library.get)] if gone else []
    elif suggestion.propose == "hidden":
        against = [_wrong_with(document, after.reason, newer, library.get)]
    elif suggestion.propose == "removed":
        against = _against_removing(suggestion, document, decision)
    else:
        against = []
    for note in against:
        if note and note not in suggestion.notes:
            raise Answered(f"{note} The next run looks at this document again.")
    return after


def _against_removing(suggestion: Suggestion, document: Document, decision: Decision) -> list[str]:
    """What speaks against removing a hidden document now. Reads the whole library."""
    if document.left_behind_fingerprint != suggestion.left_behind:
        return ["Other passages of an earlier upload would go with it than when this was listed."]
    if _days_since(decision.hidden_since) < config.CLEANUP_WAIT_DAYS:
        return [f"It was hidden again since, and it stays hidden for {config.CLEANUP_WAIT_DAYS} days "
                f"before it can be removed."]
    return _against(document, decision, Stored(library.load()))
