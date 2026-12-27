"""What shows that a document is outdated: its own words, a newer document's, or the names.

Every finding has its evidence. It is certain only if nobody needs to look at it: the
document's own withdrawal notice, or the record of a trusted publisher in its later edition.
A sentence is never certain, whoever wrote it.
"""
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import PurePosixPath
from typing import Optional

from forge import config
from forge.cleanup import library, record
from forge.cleanup.library import Document
from forge.cleanup.publications import COVER, DRAFT, Publication, named, plain_dashes, predecessor
from forge.cleanup.record import Decision, Replacement
from forge.cleanup.suggestions import Suggestion, is_open, names_the_replacement
from forge.ingest.document_loader import is_withdrawn


def _around(text: str, start: int, end: int, margin: int = 40) -> str:
    """*text* from *start* to *end* and about *margin* characters on both sides, in whole words."""
    left = text.rfind(" ", 0, max(0, start - margin)) + 1
    right = text.find(" ", end + margin)
    return text[left:right if right >= 0 else len(text)]


@dataclass(frozen=True)
class _Library:
    documents: list[Document]
    decisions: dict[tuple[str, str], Decision]
    final: list[Document]  # the ones that are no drafts, the current ones first

    def current(self, document: Document) -> bool:
        return self.decisions[document.name].state == "current"

    def replacement(self, publication: Publication, older: Document) -> Replacement:
        newer = library.published(self.final, publication, older)
        return library.replacement(newer, older) if newer else Replacement(title=str(publication))

    @cached_property
    def by_name(self) -> dict[tuple, Document]:
        return {document.name: document for document in self.documents}

    def what_replaced(self, decision: Decision) -> list[Replacement]:
        """What replaced the document that *decision* is about, what replaced that in turn, and so on."""
        newer = decision.replaced_by
        return list(library.replacements(newer, lambda *name: self.by_name.get(name))) if newer else []

    def has_replaced(self, document: Document, decision: Decision) -> bool:
        """Whether *document*, or another copy of it, is what replaced the one that *decision* is about."""
        newer = (self.by_name.get((one.creator, one.source)) for one in self.what_replaced(decision))
        return any(one and one.stored_text == document.stored_text for one in newer)


def outdated(document: Document, found_by: str, evidence: str, evidence_from: Document, **more) -> Suggestion:
    found = {"reason": "replaced", "required_for": document.still_required_for, **more}
    if not found["required_for"] or found["required_for"] != document.still_required_for:
        found["notes"] = document.requirements
    return suggest(document, "outdated", found_by, evidence, evidence_from, **found)


def suggest(document: Document, propose, found_by: str, evidence: str, evidence_from: Document,
             **more) -> Suggestion:
    return Suggestion(
        creator=document.creator, source=document.source, title=document.called,
        fingerprint=document.fingerprint, propose=propose, found_by=found_by,
        evidence=evidence[:1000], evidence_from=evidence_from.called, **more)


# ---------------------------------------------------------------------------
# What documents say
# ---------------------------------------------------------------------------

_NOTE = re.compile(r"Withdrawal Note (.{1,500}?) Superseding Publication\(s\)")
_SAYS_WITHDRAWN = re.compile(r"([^.]{0,200}has been withdrawn[^.]{0,200})")
_SUCCESSOR = re.compile(
    r"(?:superseded by the following publication\(s\):|draft document is followed by: Status Final)"
    r" Series/Number (.{1,200})")


def _withdrawal_notice(stored: _Library) -> Iterator[Suggestion]:
    """NIST puts this in front of the document that it withdraws, with the number of the next one."""
    for document in stored.documents:
        text = document.opening
        if document.source_type != "document" or not is_withdrawn(text):
            continue
        successor = _SUCCESSOR.search(text)
        publication, _, _ = next(named(successor[1]) if successor else iter(()), (None, 0, 0))
        note = _NOTE.search(text) or _SAYS_WITHDRAWN.search(text)
        yield outdated(
            document, "withdrawal notice", note[1].strip() if note else "", document,
            reason="withdrawn", certain=True,
            replaced_by=stored.replacement(publication, document) if publication else None)


REPLACES = r"(?:supersedes|replaces|rescinds|cancels)"
_REPLACES = re.compile(rf"\b{REPLACES}(?: and {REPLACES})?[\s:(]*(?:the )?$", re.IGNORECASE)
# Before the verb, in the same sentence. In "Notice No. 4" it is not a negation.
_NOT_SO = re.compile(
    r"\b(?:no(?!\.?\s*\d)|not|nothing|neither|nor|none|never|cannot|without|if|unless|until|whether)\b"
    r"|n['\u2019]t\b", re.IGNORECASE)
# After the publication: the sentence is a question, or only a part of the publication is meant.
_NOT_ALL = re.compile(
    r"[^.;!?]{0,200}\?"
    r"|[\s,(]*(?:appendi(?:x|ces)|sections?|chapters?|tables?|annex(?:es)?|enclosures?)\s+(?:\d|[a-z]\b)",
    re.IGNORECASE)
# Not in "Rev. 5", "No. 4", "U.S. Government" or "e.g. a".
_SENTENCE_END = re.compile(
    r"[;!?]\s|(?<!\brev)(?<!\bno)(?<!\bvol)(?<!\bpt)(?<!\bsec)(?<!\b[a-z])\.\s", re.IGNORECASE)
_IN_BRACKETS = re.compile(r"\s*\([^()]{1,80}\)")
_UP_TO_THE_VERB = re.compile(
    r"[\s,.\d]*(?:Federal Information Processing Standards Publication |\([^()]{1,80}\))?[\s,(]*", re.IGNORECASE)


@dataclass(frozen=True)
class _Notice:
    """The words "supersedes NIST SP 800-171r2 (February 2020)", or the like."""

    older: Publication
    newer: Optional[Publication]  # if its number stands right before them
    words: str
    context: str


def _notices(text: str) -> Iterator[_Notice]:
    before, ended = None, 0  # the publication that is named before this one, and where that ends
    for publication, start, end in named(text):
        verb = _REPLACES.search(text[:start], max(0, start - 60))
        said = _SENTENCE_END.split(text[:verb.start()])[-1] if verb else ""
        if verb and not _NOT_SO.search(said) and not _NOT_ALL.match(text, end):
            bracket, stop = _IN_BRACKETS.match(text, end), _SENTENCE_END.search(text, end, end + 200)
            yield _Notice(
                older=publication,
                newer=before if _UP_TO_THE_VERB.fullmatch(text, ended, verb.start()) else None,
                words=text[verb.start():bracket.end() if bracket else end],
                context=_around(text, max(verb.start() - len(said), start - 200), stop.start() if stop else end))
        before, ended = publication, end


def _is_later(newer: Publication, older: Publication) -> bool:
    return newer.number == older.number and (newer.edition or 0) > (older.edition or 0)


def _replacement_notice(stored: _Library) -> Iterator[Suggestion]:
    """A later edition names the one it replaces.

    If that gives no edition, only a document without one is meant.
    """
    for newer in stored.final:
        own, replaced = newer.publication, predecessor(newer.opening)
        if own is None:
            continue
        for notice in _notices(newer.opening):
            if not _is_later(own, notice.older) or notice.newer not in (None, own):
                continue
            for document in stored.documents:
                if document.publication == notice.older:
                    yield outdated(
                        document, "replacement notice", notice.words, newer,
                        replaced_by=stored.replacement(own, document),
                        # A publisher speaks for its own documents. Each of the two says in that
                        # publisher's own form what it is, and the newer one what it replaced: a
                        # guide or a plan can be called like either, and a sentence can say more.
                        certain=(newer.own_number == own and document.own_number == notice.older == replaced
                                 and newer.creator == document.creator
                                 and newer.creator in config.CLEANUP_TRUSTED and stored.current(newer)))


def _notice_elsewhere(stored: _Library) -> Iterator[Suggestion]:
    """The same words in any document, such as a FAQ. A person has to read them."""
    for other in stored.final:
        for notice in _notices(other.opening):
            newer = notice.newer or other.publication  # or else the document itself
            if newer and newer.number == notice.older.number and not _is_later(newer, notice.older):
                continue  # which cannot be
            for document in stored.documents:
                if document.publication == notice.older:
                    yield outdated(
                        document, "replacement notice", notice.context, other,
                        replaced_by=(stored.replacement(notice.newer, document) if notice.newer
                                     else library.replacement(other, document)))


def _draft(stored: _Library) -> Iterator[Suggestion]:
    """A draft, or a document about one, whose final version is in the library."""
    for document in stored.documents:
        for text in (document.title, document.source, document.opening[:COVER]):
            for publication, start, end in named(text):
                said = _around(text, start, end)
                newer = next((d for d in stored.final if d.publication == publication
                              and d is not document and stored.current(d)), None)
                if newer and DRAFT.search(said):
                    yield outdated(document, "draft", said, document, reason="draft",
                                    replaced_by=library.replacement(newer, document))


# ---------------------------------------------------------------------------
# Editions, dates and versions
# ---------------------------------------------------------------------------

def _newer_edition(stored: _Library) -> Iterator[Suggestion]:
    newest: dict[str, tuple[int, Document]] = {}
    for document in stored.final:
        publication = document.publication
        if publication and publication.edition and stored.current(document):
            if publication.edition > newest.get(publication.number, (0,))[0]:
                newest[publication.number] = publication.edition, document
    for document in stored.documents:
        publication = document.publication
        if publication and publication.edition and publication.number in newest:
            edition, called_like_it = newest[publication.number]
            latest = Publication(publication.number, edition)
            newer = library.published(stored.final, latest, document) or called_like_it
            if publication.edition < edition:
                itself = newer.own_number == latest
                yield outdated(
                    document, "newer edition",
                    f"This is {publication}, and {latest} is in the library."
                    if itself and document.own_number == publication else
                    f"Going by their names, this is {publication}, and {newer.source} is {latest}.",
                    newer,
                    replaced_by=library.replacement(newer, document) if itself else Replacement(title=str(latest)))


_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_CLAUSE = r"\d{2,3}\.\d{3}-\d{2,4}(?!\d)"
_CLAUSE_FIRST = re.compile(rf"\W*(?:[a-z]+[\s_-]+)?({_CLAUSE})", re.IGNORECASE)
_CLAUSE_DATE = re.compile(
    rf"(?<![\d.-])({_CLAUSE}) (?:(?!{_CLAUSE}).){{1,300}}?As prescribed in .{{1,150}}? "
    rf"the following (?:clause|provision)s?: .{{1,300}}?\(({'|'.join(_MONTHS)})[a-z.]*,? (\d{{4}})\)",
    re.IGNORECASE)


def _clause_dates(document: Document) -> dict[str, tuple[int, int]]:
    """The contract clauses that *document* holds, each with the latest year and month it gives."""
    dates: dict[str, tuple[int, int]] = {}
    for number, month, year in _CLAUSE_DATE.findall(plain_dashes(document.text)):
        date = int(year), _MONTHS.index(month.lower()) + 1
        dates[number] = max(date, dates.get(number, date))
    return dates


def _written(date: tuple[int, int]) -> str:
    return f"{_MONTHS[date[1] - 1].upper()} {date[0]}"


def _clause_date(stored: _Library) -> Iterator[Suggestion]:
    """A file that is one contract clause, and a later text of that clause in another document."""
    dates = {document.name: _clause_dates(document) for document in stored.documents}
    for document in stored.documents:
        first = _CLAUSE_FIRST.match(plain_dashes(document.source))
        number = first[1] if first else ""
        date = dates[document.name].get(number)
        if date is None:
            continue
        later = [(dates[d.name][number], d) for d in stored.final
                 if stored.current(d) and dates[d.name].get(number, date) > date]
        if later:
            newest, newer = max(later, key=lambda found: found[0])
            yield outdated(
                document, "clause date",
                f"{number} is dated {_written(date)} here and {_written(newest)} in the newer document.",
                newer, replaced_by=library.replacement(newer, document))


_ENDING = re.compile(r"\.[a-z]{2,5}\d?$", re.IGNORECASE)
_VERSION = re.compile(
    r"(?<![a-z0-9])(?:v|ver|version|rev|revision)[\s._-]*(\d{1,4}(?:\.\d{1,4}){0,4})(?![a-z0-9])",
    re.IGNORECASE)
_DATE = re.compile(
    rf"\d{{4}}[-_.]\d{{2}}[-_.]\d{{2}}|(?<!\d)\d{{8}}(?!\d)|(?<![a-z])(?:{'|'.join(_MONTHS)})[a-z]*[\s._-]*\d{{4}}",
    re.IGNORECASE)
_SAYS_OLD = re.compile(
    r"(?<=[^a-z])(?:superseded|archived|deprecated|obsolete|withdrawn|legacy|outdated|expired|old)\W*$")
_OLD_FOLDERS = {"superseded", "archive", "archived", "deprecated", "obsolete", "old"}


@dataclass(frozen=True)
class _Name:
    """What a file name says, apart from its ending."""

    family: str
    version: tuple[int, ...]
    date: tuple[int, ...]  # year, month and perhaps the day
    draft: bool
    old: bool

    def dated_before(self, other: "_Name") -> bool:
        return self.date < other.date[:len(self.date)]


def _latest_date(name: str) -> tuple[int, ...]:
    """The latest date in a file name. Eight digits can be something else."""
    dates: list[tuple[int, ...]] = []
    for found in _DATE.findall(name):
        digits, month = re.sub(r"\D", "", found), found[:3].lower()
        parts = (int(digits), _MONTHS.index(month) + 1) if month in _MONTHS else (
            int(digits[:4]), int(digits[4:6]), int(digits[6:]))
        with suppress(ValueError):
            date(*(*parts, 1)[:3])
            dates.append(parts)
    return max(dates, default=())


def _read_name(source: str) -> _Name:
    path = PurePosixPath(source)
    name = _DATE.sub(" ", _ENDING.sub("", path.name)).replace("_", " ").lower()
    versions = _VERSION.findall(name)
    version = [int(part) for part in versions[-1].split(".")] if versions else []
    while len(version) > 1 and version[-1] == 0:  # v2.0 is v2
        version.pop()
    name = _VERSION.sub(" ", name).strip()
    old = _SAYS_OLD.search(name)
    family = DRAFT.sub(" ", name[:old.start()] if old else name)
    return _Name(
        family=" ".join(word for word in re.findall(r"[^\W_]+", family) if word != "final"),
        version=tuple(version), date=_latest_date(path.name), draft=bool(DRAFT.search(name)),
        old=bool(old) or any(folder.lower() in _OLD_FOLDERS for folder in path.parts[:-1]))


def _file_name(stored: _Library) -> Iterator[Suggestion]:
    """Files whose names differ only in a version, a date or a word such as "draft" or "legacy"."""
    families: dict[tuple[str, str], list[tuple[_Name, Document]]] = defaultdict(list)
    for document in stored.documents:
        name = _read_name(document.source)
        if document.source_type == "document" and name.family:
            families[document.creator, name.family].append((name, document))
    for members in families.values():
        final = [(name, d) for name, d in members if not (name.draft or name.old) and stored.current(d)]
        for name, document in members:
            alike = [(other.version, d) for other, d in final
                     if bool(other.version) == bool(name.version) and not other.dated_before(name)]
            version, newer = max(
                alike, key=lambda found: (found[0], found[1].stored_at), default=((), document))
            unfinished = name.draft or name.old
            if alike and (name.version < version or unfinished and name.version == version):
                yield outdated(
                    document, "file name", f"{newer.source} is a later version of {document.source}.",
                    newer, reason="draft" if name.draft else "replaced",
                    replaced_by=library.replacement(newer, document))
            elif name.old:
                yield outdated(document, "file name", f"The file is called {document.source}.", document,
                                reason="no longer applies")


# ---------------------------------------------------------------------------
# Copies, leftovers and earlier decisions
# ---------------------------------------------------------------------------

_MUCH = 0.5  # of the text, see record.share: an article that has so much of a judged one is asked about


def _stored_twice(stored: _Library) -> Iterator[Suggestion]:
    copies: dict[str, list[Document]] = defaultdict(list)
    for document in stored.documents:
        if stored.current(document):
            copies[document.stored_text].append(document)
    for same in copies.values():
        first, *others = sorted(
            same, key=lambda d: (stored.decisions[d.name].decided_by != "person", d.stored_at))
        for document in others:
            yield suggest(
                document, "hidden", "stored twice", "Both hold the same text.", first,
                reason="stored twice", replaced_by=library.replacement(first, document))


def _left_behind(stored: _Library) -> Iterator[Suggestion]:
    for document in stored.documents:
        count, required = len(document.left_behind), document.left_behind_required_for
        if count:
            yield suggest(
                document, "leftovers", "left behind",
                f"{count} passage{'s' if count > 1 else ''} of an earlier upload under the same name.",
                document, notes=(f"{required} still requires this earlier text.",) if required else (),
            ).model_copy(update={"fingerprint": document.left_behind_fingerprint})


def _earlier_decision(stored: _Library) -> Iterator[Suggestion]:
    """Another copy of this text was marked. Or the text of a marked document has changed since, which
    lifted the mark. Or a similar article was judged, and nobody has judged this one."""
    said = {"outdated": "marked as outdated", "hidden": "hidden", "removed": "removed"}
    about_the_text: dict[str, list[Decision]] = defaultdict(list)
    for one in record.load().values():
        if one.reason != "stored twice":  # which says nothing about it
            about_the_text[one.fingerprint].append(one)

    def speaks_against(document: Document, decision: Decision) -> bool:
        return (decision.state in said and decision.reason != "stored twice"
                and not stored.has_replaced(document, decision))

    def ask(document: Document, decision: Decision, before: str, after: str) -> Suggestion:
        # Nobody could accept one that has gone since.
        newer = next((one for one in stored.what_replaced(decision)
                      if one.source is None or (one.creator, one.source) in stored.by_name), None)
        return outdated(
            document, "earlier decision",
            f"{before} was {said[decision.state]} on {decision.decided_at[:10]}{after}",
            document, reason=decision.reason, replaced_by=newer, required_for=decision.required_for)

    for document in stored.documents:
        # The articles of one publisher are compared below, where an address counts and not only a text.
        copies = [d for d in about_the_text[document.fingerprint] if (d.creator, d.source) != document.name
                  and not (d.sketch and d.creator == document.creator and document.source_type == "blog")]
        if copies and speaks_against(document, copies[-1]):
            yield ask(document, copies[-1], f"Another copy of this text, {copies[-1].source},", ".")
        earlier = [d for d in record.about(*document.name) if d.fingerprint != document.fingerprint]
        if earlier and speaks_against(document, earlier[-1]):
            yield ask(document, earlier[-1], "An earlier text of this document", ".")
        elif document.source_type == "blog" and stored.current(document):
            much, decision = _judged(document, stored)
            if decision and decision.of_the_article:
                here = decision.source == document.source
                which = ("an earlier one at this address, which" if here
                         else "one whose address" if decision.page_only else "an article that")
                yield ask(document, decision, f"This text is about {much:.0%} the same as {which}",
                          "." if here else f": {decision.source}")


def _judged(document: Document, stored: _Library) -> tuple[float, Optional[Decision]]:
    """The decision about the article that this one has most in common with, and how much that is.

    One that was judged at this address with nearly this text counts as this very text. None if this
    one replaced that article, or is another copy of what did: a decision at any address can say so.
    That one of two copies was put away says nothing about the article.
    """
    def how_near(one: tuple[float, Decision]) -> float:
        much, decision = one
        return 1.0 if decision.source == document.source and much >= record.STILL_IT else much

    found = [(much, d) for much, d in library.alike(document, _MUCH) if d.reason != "stored twice"]
    much, decision = max(reversed(found), key=how_near, default=(0.0, None))  # the latest of equals
    if decision is None:
        return much, None
    same = [decision] if much == 1 else [d for _, d in found if d.fingerprint == decision.fingerprint]
    return (0.0, None) if any(stored.has_replaced(document, d) for d in same) else (much, decision)


_RULES = (  # the strongest evidence first
    _withdrawal_notice, _replacement_notice, _newer_edition, _notice_elsewhere, _clause_date, _draft,
    _file_name, _earlier_decision, _stored_twice, _left_behind,
)


def _in_a_circle(suggestions: Iterable[Suggestion], decisions: Iterable[Decision]) -> set[tuple]:
    """The documents that, by way of what replaced them, would replace themselves."""
    next_one: dict[tuple, Optional[Replacement]] = {
        (d.creator, d.source): d.replaced_by for d in decisions}
    next_one.update({s.name: s.replaced_by for s in suggestions if s.propose == "outdated"})
    found = set()
    for name in next_one:
        seen: set[tuple] = set()
        at = next_one[name]
        while at and (at.creator, at.source) not in seen:
            seen.add((at.creator, at.source))
            at = next_one.get((at.creator, at.source))
        if name in seen:
            found.add(name)
    return found


def find(documents: list[Document]) -> list[Suggestion]:
    """What the rules suggest: each step once for a document, with its strongest evidence.

    An outdated document is among them if nobody knew what replaced it. Blocking.

    Raises
    ------
    RecordUnavailable
        If the record cannot be read.
    """
    decisions = {document.name: library.standing(document) for document in documents}
    final = [d for d in documents if decisions[d.name].reason != "draft" and not d.is_draft]
    final.sort(key=lambda d: decisions[d.name].state != "current")
    stored = _Library(documents, decisions, final)

    best: dict[tuple, Suggestion] = {}
    for rule in _RULES:
        for suggestion in rule(stored):
            key, decision = (suggestion.name, suggestion.propose), decisions[suggestion.name]
            if suggestion.propose == "leftovers":
                if decision.state != "removed" and is_open(
                        suggestion, record.find(*suggestion.name, suggestion.fingerprint)):
                    best[key] = suggestion
                continue
            wanted = is_open(suggestion, decision) or (
                suggestion.propose == "outdated" and names_the_replacement(suggestion, decision))
            if wanted and (key not in best or suggestion.certain and not best[key].certain):
                best[key] = suggestion
    circle = _in_a_circle(best.values(), decisions.values())
    found = [
        s.model_copy(update={"certain": False, "notes": (
            *s.notes, "Going by what is written, this document and the one that replaced it replace each other.")})
        if s.propose == "outdated" and s.name in circle else s for s in best.values()]
    return sorted(found, key=lambda s: not s.certain)
