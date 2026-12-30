"""The stored documents, put together from their passages, and the marks those carry.

Only what was published takes part: uploads and articles. Conversations and captured chats
are records of what was said.
"""
import asyncio
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from typing import Optional, Union, get_args

from forge.cleanup import record
from forge.cleanup.publications import (
    COVER, DRAFT, Publication, identity, named, own_number, still_required, whole_number,
)
from forge.cleanup.record import Decision, Replacement, State, Step
from forge.core import qdrant_client
from forge.core.errors import BackendUnavailable
from forge.core.utils import moment, now_iso
from forge.ingest.document_loader import is_withdrawn, notice_sentence
from forge.ingest.upserter import changing, stored_name

PUBLISHED = ("document", "blog")
# What a passage carries of a decision.
_MARKS = ("withdrawn", "hidden", "reason", "replaced_by", "required_for")
# The marks of its own that a passage of an earlier upload had, while it carries the newer one's.
_OWN = "marks_before"
_OPENING = 6000  # characters: the cover, the notices and the start of the introduction
_MOST_OVERLAP = 100  # characters that a passage may repeat of the one before, see chunker


# How a sentence about a document goes on.
SAID = {"current": "counts as current", "outdated": "is marked as outdated",
        "hidden": "is hidden", "removed": "was removed"}


class NotStored(LookupError):
    """No published document has this creator and source."""


class TextChanged(RuntimeError):
    """The document's text is not the one that the decision is about."""


class InACircle(RuntimeError):
    """The document would have been replaced by itself."""


class IndexBehind(RuntimeError):
    """The decision is recorded, but the passages do not carry it yet."""


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    marks: dict
    own: Optional[dict] = None
    earlier: bool = False  # of an article's earlier text, there until the next scrape


@dataclass(frozen=True)
class Document:
    """One name, a creator and a source. Its text is the newest upload under that name."""

    creator: str
    source: str
    title: str
    source_type: str
    stored_at: str
    passages: tuple[Passage, ...]
    left_behind: tuple[Passage, ...] = ()  # of earlier uploads, never removed
    uploaded: str = ""  # the fingerprint of the whole upload, if that is known
    marks: dict = field(default_factory=dict)  # what the newest upload carries: a passage from before can have others

    @property
    def name(self) -> tuple[str, str]:
        return self.creator, self.source

    @cached_property
    def stored_text(self) -> str:
        """The fingerprint of the passages that are there."""
        return record.fingerprint([passage.text for passage in self.passages])

    @property
    def fingerprint(self) -> str:
        """Of the text that was uploaded, also if some passages could not be stored."""
        return self.uploaded or self.stored_text

    @cached_property
    def left_behind_fingerprint(self) -> str:
        """The same for the same passages of earlier uploads, and never that of a document."""
        return record.LEFT_BEHIND + record.fingerprint(sorted(passage.text for passage in self.left_behind))

    def own_marks(self, passage: Passage) -> dict:
        """What a passage of an earlier upload carries by itself, without this text's marks."""
        # The marks it has may be those of an upload between the two, and then they are its own.
        followed = passage.own if (passage.own or {}).get("text") == self.fingerprint else None
        return followed["marks"] if followed else passage.marks

    @property
    def left_behind_required_for(self) -> str:
        """What still requires passages of earlier uploads, if anything does."""
        return ", ".join(sorted({self.own_marks(p).get("required_for", "") for p in self.left_behind} - {""}))

    @cached_property
    def text(self) -> str:
        """The whole text on one line, without what neighbouring passages repeat."""
        pieces, last = [], ""
        for passage in self.passages:
            text = passage.text
            shared = next((n for n in range(min(_MOST_OVERLAP, len(text)), 9, -1)
                           if last.endswith(text[:n])), 0)
            pieces.append(text[shared:] if shared else f" {text}")
            last = text
        return " ".join("".join(pieces).split())

    @cached_property
    def opening(self) -> str:
        return self.text[:_OPENING]

    @cached_property
    def sketch(self) -> str:
        """What a decision keeps of an article's text. A file is known by its name."""
        return (record.sketch(passage.text for passage in self.passages if not passage.earlier)
                if self.source_type == "blog" else "")

    @cached_property
    def publication(self) -> Optional[Publication]:
        """The numbered publication this is. An article can only be about one."""
        if self.source_type != "document":
            return None
        return identity(self.title, self.source, self.opening)

    @cached_property
    def own_number(self) -> Optional[Publication]:
        """The publication that it says it is in its publisher's own form, whatever it is called."""
        return own_number(self.opening) if self.source_type == "document" else None

    @property
    def is_draft(self) -> bool:
        """Whether its names or its cover say so. A publication in its own form is none, whatever it is called."""
        return self.own_number is None and any(
            map(DRAFT.search, (self.title, self.source, self.opening[:COVER])))

    @property
    def still_required_for(self) -> Optional[str]:
        """What still requires this edition although it was replaced, if anything does.

        Only of the edition itself: a self-assessment or a plan can be called after it.
        """
        itself = self.own_number or any(map(whole_number, (self.title, self.source.rsplit(".", 1)[0])))
        return still_required(self.publication) if itself and not self.is_draft else None

    @property
    def requirements(self) -> tuple[str, ...]:
        """The same for each edition that it goes by, as sentences for whoever decides about it."""
        return tuple(f"{still_required(one)} still requires {one}."
                     for one in sorted(self.goes_by, key=str) if still_required(one))

    @cached_property
    def goes_by(self) -> set[Publication]:
        """What it is, and what its title and its file name mention: it can be that, or be about it."""
        found = {found for name in (self.title, self.source) for found, _, _ in named(name)}
        return found | {self.publication} if self.publication else found

    @cached_property
    def cites(self) -> Counter[Publication]:
        """How often its text names each publication."""
        return Counter(found for found, _, _ in named(self.text))

    @property
    def called(self) -> str:
        """Its title, after the number and edition if the title does not give them."""
        title = " ".join(self.title.split()) or self.source
        if self.publication and self.publication not in {found for found, _, _ in named(title)}:
            return f"{self.publication}, {title}"
        return title


def _marks_in(payload: dict) -> dict:
    return {key: payload[key] for key in _MARKS if key in payload}


def from_points(points: list[dict]) -> list[Document]:
    """The documents that these passages make, by creator and source.

    The text of a document is its newest upload. A passage that this could not store belongs
    to it too, if an earlier upload of the same text had stored it. So does whatever else is
    stored of an article: the next scrape replaces what the last one could not.
    """
    by_name: dict[tuple[str, str], list[tuple[datetime, int, str, dict]]] = defaultdict(list)
    for point in points:
        payload = point["payload"]
        by_name[payload["creator"], payload["source"]].append(
            (moment(payload["ingested_at"]), payload["chunk_index"], str(point["id"]), payload))
    found = []
    for (creator, source), stored in sorted(by_name.items(), key=lambda item: item[0]):
        stored.sort(key=lambda item: item[:3])
        newest, _, _, latest = stored[-1]
        uploaded = latest.get("fingerprint", "")
        passages: list[tuple[int, Passage]] = []
        left_behind: list[Passage] = []
        for stored_at, place, point_id, payload in stored:
            of_it = stored_at == newest or bool(uploaded) and payload.get("fingerprint") == uploaded
            passage = Passage(point_id, payload["text"], _marks_in(payload), payload.get(_OWN),
                              earlier=bool(uploaded) and not of_it)
            if of_it or latest["source_type"] == "blog":
                passages.append((place, passage))
            else:
                left_behind.append(passage)
        passages.sort(key=lambda item: item[0])
        found.append(Document(
            creator, source, latest["title"], latest["source_type"], latest["ingested_at"],
            tuple(passage for _, passage in passages), tuple(left_behind), uploaded, _marks_in(latest)))
    return found


def load() -> list[Document]:
    """Every published document, by creator and source. Blocking."""
    return from_points(qdrant_client.read_passages(PUBLISHED))


def get(creator: str, source: str) -> Optional[Document]:
    """One published document. Blocking."""
    found = from_points(qdrant_client.read_passages(PUBLISHED, creator, source))
    return found[0] if found else None


def standing(document: Document) -> Decision:
    """The decision that holds: the recorded one, or else what the passages carry.

    The recorded one about an article can be about an earlier text of the page. And removing a
    document takes everything under its name, so what was stored before that is what is left of it.
    """
    if document.source_type == "blog":
        decision = for_article(document)
    else:
        latest = record.about(*document.name)[-1:]
        decision = next((d for d in latest if d.state == "removed" and is_older(document.stored_at, d)),
                        None) or record.find(*document.name, document.fingerprint)
    if decision:
        return decision
    marks = document.marks
    outdated = bool(marks.get("withdrawn"))
    reason = marks.get("reason", "withdrawn") if outdated else None
    return Decision(
        creator=document.creator, source=document.source, title=document.title,
        fingerprint=document.fingerprint,
        history=(Step(state="hidden" if marks.get("hidden") else "outdated" if outdated else "current",
                      by="upload", at=document.stored_at),),
        reason=reason,
        replaced_by=Replacement(title=marks["replaced_by"]) if marks.get("replaced_by") else None,
        required_for=marks.get("required_for"),
        sketch=document.sketch if outdated else "",
    )


def went_by(document: Document, decision: Decision) -> dict:
    """What an upload's mark went by, to show in the list: an upload says so nowhere else.

    Not part of the decision. A run tells a mark that a person made by what it names as found by.
    """
    if (decision.decided_by != "upload" or decision.found_by or decision.reason != "withdrawn"
            or not is_withdrawn(document.opening)):
        return {}
    return {"found_by": "withdrawal notice", "evidence": notice_sentence(document.opening)[:1000],
            "evidence_from": document.called}


def is_older(stored_at: str, removal: Decision) -> bool:
    """Whether what was stored then was there before *removal*, which took it, and not stored since."""
    return moment(stored_at) <= moment(removal.decided_at)


def in_common(one: Union[Document, Decision], other: Union[Document, Decision]) -> float:
    """How much of the longer of two articles is in the other one, from 0 to 1.

    That of a decision is the text that was judged, never what the page of that article shows by now.
    """
    return 1.0 if one.fingerprint == other.fingerprint else record.share(one.sketch, other.sketch)


def _about_it(article: Union[Document, Decision], found: list[Decision]) -> Optional[Decision]:
    """The one of *found*, made at its address, that is about this article: about this very text, or
    else the last one about nearly this text."""
    return next((d for d in found if d.fingerprint == article.fingerprint), None) or next(
        (d for d in reversed(found) if in_common(article, d) >= record.STILL_IT), None)


def for_article(article: Union[Document, Decision]) -> Optional[Decision]:
    """The decision that was made at its address and holds for this article, if there is one.

    An address is one article, and a date or a counter on the page does not make it another one.
    So the latest decision holds whatever the page shows by now. One about the article that it
    shows comes first, unless the latest goes further: that hid the address, or removed it.
    """
    found = record.about(article.creator, article.source)
    itself = _about_it(article, found)
    if itself and itself.fingerprint != article.fingerprint and not itself.of_the_article:
        itself = None  # that one is current holds for no other text
    latest = found[-1] if found and found[-1].of_the_article else None
    how_far = get_args(State).index
    if itself and (itself.state == "current" or latest is None or how_far(itself.state) >= how_far(latest.state)):
        return itself
    return latest


def alike(article: Document, least: float) -> list[tuple[float, Decision]]:
    """The decisions about articles of the same publisher that have at least so much in common with
    this one, and how much that is, the latest last."""
    judged = [d for d in record.load().values() if d.creator == article.creator and d.sketch]
    found = [(in_common(article, decision), decision) for decision in judged]
    return [(much, decision) for much, decision in found if much >= least]


def replacement(newer: Document, older: Document) -> Replacement:
    """*newer* as what replaced *older*, under a name that tells the two apart.

    A numbered publication goes by its number: its title can come from inside the file, and the
    model reads this name on the passages of the older document. If only its name gives that
    number, it can be a summary, so the name of its file is added.
    """
    title, other = (str(document.publication or document.called) for document in (newer, older))
    if title == other or newer.own_number is None and whole_number(title):
        title = f"{title} ({newer.source})"
    return Replacement(title=title, creator=newer.creator, source=newer.source)


def published(documents: Iterable[Document], publication: Publication, older: Document) -> Optional[Document]:
    """*publication* itself, from whoever published *older*, if it is among *documents*.

    A summary can be named like it and open like it, and a title from inside a file can say
    anything. Of two copies it is a current one.
    """
    copies = (d for d in documents if d.own_number == publication
              and d.creator == older.creator and d.name != older.name)
    return min(copies, key=lambda copy: standing(copy).state != "current", default=None)


# ---------------------------------------------------------------------------
# Marks
# ---------------------------------------------------------------------------

Lookup = Callable[[str, str], Optional[Document]]


def replacements(replacement: Replacement, lookup: Lookup = get) -> Iterator[Replacement]:
    """*replacement*, what replaced that one, and so on. The last is the newest."""
    seen: set[tuple] = set()
    while (replacement.creator, replacement.source) not in seen:
        yield replacement
        seen.add((replacement.creator, replacement.source))
        if replacement.creator is None or replacement.source is None:
            return
        document = lookup(replacement.creator, replacement.source)
        decisions = ([standing(document)] if document
                     else record.about(replacement.creator, replacement.source))
        if not decisions or not decisions[-1].replaced_by:
            return
        replacement = decisions[-1].replaced_by


def marks_for(decision: Decision, lookup: Lookup = get) -> dict:
    """What every passage carries of *decision*. Blocking."""
    if decision.state not in ("outdated", "hidden"):
        return {}
    marks: dict = {"withdrawn": True}
    if decision.state == "hidden":
        marks["hidden"] = True
    if decision.reason and decision.reason != "withdrawn":  # which is what no reason means
        marks["reason"] = decision.reason
    if decision.replaced_by:
        marks["replaced_by"] = list(replacements(decision.replaced_by, lookup))[-1].title
    if decision.required_for:
        marks["required_for"] = decision.required_for
    return marks


def _changes(document: Document, marks: dict) -> list[dict]:
    """The updates that make every passage of *document* carry exactly *marks*.

    Passages of earlier uploads carry them too, and get their own back when they are lifted. An
    outdated document does not take away that one of them is still required.
    """
    groups: dict[str, tuple[dict, list[str]]] = {}

    def want(passage: Passage, wanted: dict, own: Optional[dict] = None) -> None:
        if (wanted, own) != (passage.marks, passage.own):
            fields = {**wanted, **({_OWN: own} if own is not None else {})}
            key = json.dumps(fields, sort_keys=True)
            groups.setdefault(key, (fields, []))[1].append(passage.id)

    for passage in document.passages:
        want(passage, marks)
    for passage in document.left_behind:
        own = document.own_marks(passage)
        if not marks or own.get("hidden") or own.get("required_for") and not marks.get("hidden"):
            want(passage, own)
        else:
            want(passage, marks, {"text": document.fingerprint, "marks": own})

    operations = []
    for fields, ids in groups.values():
        if fields:
            operations.append({"set_payload": {"payload": fields, "points": ids}})
        operations.append({"delete_payload": {
            "keys": [key for key in (*_MARKS, _OWN) if key not in fields], "points": ids}})
    return operations


def write_marks(document: Document, marks: dict) -> bool:
    """Make the passages carry *marks*; whether any had to change. Blocking."""
    operations = _changes(document, marks)
    if operations:
        qdrant_client.update_passages(operations)
    return bool(operations)


async def put_right(
    documents: list[Document], at_the_start: Mapping[record.Key, Decision], problems: list[str],
) -> int:
    """Make the index follow the record, and record the marks that only the index has.

    What was removed and is stored again all the same is hidden, and *problems* gets a line about
    it: nobody approved deleting these passages. What replaced a document is followed to where
    that is stored now.

    *documents* is the whole library as just read. *at_the_start* is the record from before
    unfinished removals were looked for, without those that wait for their backup. A removal that
    is not in it is left to a later run. Returns how many documents had other marks.
    """
    by_name = {document.name: document for document in documents}

    def behind(document: Document) -> bool:
        decision = standing(document)
        marks = marks_for(decision, lambda *name: by_name.get(name))
        return bool(decision.state == "removed" or _changes(document, marks)
                    or _unrecorded(decision) or _left_behind_again(document)
                    or _followed(document, decision, by_name) is not decision)

    def work(name: tuple[str, str]) -> bool:
        document = get(*name)  # as it is now
        if document is None:
            return False
        decision, left_behind = standing(document), _left_behind_again(document)
        if any(one and one.state == "removed" and at_the_start.get(one.key) != one
               for one in (decision, left_behind)):
            return False
        if decision.state == "removed":
            whole = document.stored_text == decision.fingerprint
            decision, _ = decide(document, lambda _, removal: removal.then("hidden", "rule"))
            record.put(decision)
            problems.append(f"{document.called} had been removed and is stored all the same, so it is "
                            f"hidden now. Under Documents it can be brought back."
                            + ("" if whole else " Some of its passages are missing."))
        elif _unrecorded(decision):
            if decision.state == "hidden":  # nobody knows since when, and it can be removed after a while
                step = decision.history[-1].model_copy(update={"at": now_iso()})
                decision = decision.model_copy(update={"history": (step,)})
            record.put(decision)
        if left_behind:
            record.put(left_behind.then("current", "rule"))
        followed = _followed(document, decision, by_name)
        if followed is not decision:
            record.amend(decision, replaced_by=followed.replaced_by)  # nobody has decided again
        return write_marks(document, marks_for(followed))

    count = 0
    for document in await asyncio.to_thread(lambda: [d for d in documents if behind(d)]):
        async with changing(*document.name):
            count += await asyncio.to_thread(work, document.name)
    return count


def _unrecorded(decision: Decision) -> bool:
    return decision.state != "current" and not record.find(*decision.key)


def _followed(document: Document, decision: Decision, by_name: dict[tuple, Document]) -> Decision:
    """*decision*, linked to what replaced the document where that is stored now.

    Only its number was known, or it has another name since. A link to a document that is
    there stays: whoever made it chose that one.
    """
    newer = decision.replaced_by
    if newer is None or (newer.creator, newer.source) in by_name:
        return decision
    title = newer.title
    if title == f"{document.publication} ({newer.source})" and document.is_draft and is_withdrawn(
            document.opening):
        title = str(document.publication)  # a draft that NIST withdrew has the number of its final version
    publication = whole_number(title)  # and not a guide to it, or what somebody wrote about it
    stored = published(by_name.values(), publication, document) if publication else None
    if stored is None:
        return decision
    found = replacement(stored, document)
    if _in_a_circle(document, found, lambda *name: by_name.get(name)):
        return decision
    return decision.model_copy(update={"replaced_by": found})


def _left_behind_again(document: Document) -> Optional[Decision]:
    """The decision that removed what earlier uploads have left behind, if it is there all the same."""
    decision = record.find(*document.name, document.left_behind_fingerprint)
    return decision if decision and decision.state == "removed" else None


def mark_the_rest(creator: str, source: str, marks: dict) -> None:
    """Give a document's passages that the newest upload did not store the marks of those it did. Blocking."""
    document = get(*stored_name(creator, source))
    if document:
        write_marks(document, marks)


def decide(
    document: Document, make: Callable[[Document, Decision], Decision],
) -> tuple[Decision, tuple[Decision, ...]]:
    """What *make* decides about the text that is there now, and the decisions that this takes the place of.

    That another text of a file was removed stays: this one can be what is left of it, or an
    earlier text that is back.

    An address can show another article by now than the one that was judged there. That one keeps
    its decision, for when it is back, and because other addresses can show it. And whoever goes
    on with that decision may only mean the address, unless this article was marked, hidden or
    removed there before. Whoever says that it is current has judged it.
    """
    before = standing(document)
    decision = make(document, before).model_copy(update={
        "title": document.title, "fingerprint": document.fingerprint, "sketch": document.sketch})
    if document.source_type != "blog":
        return decision, ()
    said = record.about(*document.name)
    # That it was kept is over once a person says something else. A rule does not overrule them.
    kept = [d for d in said if d.state == "current" and in_common(document, d) >= record.STILL_IT
            and decision.of_the_article and decision.decided_by == "person"]
    itself: Optional[Decision] = before
    if in_common(document, before) < record.STILL_IT:
        itself = _about_it(document, said)
        if itself and not itself.of_the_article:
            itself = None  # it was kept, so nothing else was said about the article
        decision = decision.model_copy(update={
            "page_only": decision.of_the_article and (itself is None or itself.page_only),
            "also_at": itself.also_at if itself and decision.of_the_article else ()})
    return decision, tuple(d for d in (itself, *kept) if d)


async def settle(
    creator: str, source: str, make: Callable[[Document, Decision], Decision],
    fingerprint: Optional[str] = None,
) -> tuple[Document, Decision]:
    """Decide about a stored document: in the record first, then in the index.

    *make* gets the document and the decision that holds, and returns the new one. With
    *fingerprint*, only if the document still has that text.

    Raises
    ------
    NotStored, TextChanged, InACircle, RecordUnavailable, BackendUnavailable
        Nothing was changed.
    IndexBehind
        The decision is recorded. The next run puts the index right.
    """
    async with changing(creator, source):
        return await asyncio.to_thread(settle_now, creator, source, make, fingerprint)


def settle_now(
    creator: str, source: str, make: Callable[[Document, Decision], Decision],
    fingerprint: Optional[str] = None,
) -> tuple[Document, Decision]:
    """``settle`` for a caller that holds ``changing`` already. Blocking."""
    document, _ = as_stored(creator, source, fingerprint)
    decision, before = decide(document, make)
    refuse_circle(document, decision)
    marks = marks_for(decision)
    record.put(decision, *before)
    try:
        write_marks(document, marks)
    except BackendUnavailable as exc:
        raise IndexBehind(
            "The decision is recorded, but search does not follow it yet: Qdrant could not "
            "be reached. The next clean-up run puts that right.") from exc
    return document, decision


def as_stored(
    creator: str, source: str, fingerprint: Optional[str] = None, vectors: bool = False,
) -> tuple[Document, list[dict]]:
    """A document and all passages under its name, as they are now. Blocking.

    Raises
    ------
    NotStored, TextChanged, BackendUnavailable
        The second if it has another text than *fingerprint*.
    """
    points = qdrant_client.read_passages(PUBLISHED, creator, source, vectors)
    if not points:
        raise NotStored("No published document is stored under this creator and source.")
    document, = from_points(points)
    if fingerprint not in (None, document.fingerprint):
        raise TextChanged("The text of this document has changed since. The next run looks at it again.")
    return document, points


def _in_a_circle(document: Document, newer: Replacement, lookup: Lookup = get) -> bool:
    """Whether *newer*, or what replaced that in turn, is the document itself."""
    return document.name in ((one.creator, one.source) for one in replacements(newer, lookup))


def refuse_circle(document: Document, decision: Decision) -> None:
    """Raise InACircle if *decision* would make the document replace itself. Blocking."""
    newer = decision.replaced_by
    if newer and _in_a_circle(document, newer):
        raise InACircle(f"{newer.title!r} cannot replace this document: it is this document, or was "
                        f"itself replaced by it.")
