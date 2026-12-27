"""What is decided about a text that is about to be stored, for everything that stores one.

A document that is loaded again gets its marks again, and one that was removed does not come back
by itself. A new decision about an upload is for the caller to record, once the text is stored.
"""
from collections.abc import Collection
from dataclasses import replace
from typing import Optional

from forge.cleanup import library, record, removal
from forge.cleanup.library import SAID, Document, Passage
from forge.cleanup.record import Decision, RecordUnavailable, Step
from forge.core.utils import now_iso
from forge.ingest.document_loader import is_withdrawn
from forge.ingest.upserter import point_ids, stored_name

# How many other addresses of an article are noted. A site can make a new one for every visitor.
_MOST_ADDRESSES = 100


class Removed(RuntimeError):
    """This text was removed from the library, so it is not stored again by itself."""


def for_upload(
    creator: str, source: str, title: str, chunks: list[str], missing: Collection[str] = (), *,
    withdrawn: Optional[bool] = None, restore: bool = False,
) -> tuple[Decision, Optional[str], bool]:
    """The decision that holds for an uploaded document, a note for whoever sent it, and whether
    the decision is new, so that it has to be recorded.

    What was decided about the same text stays, unless *restore* brings a hidden or removed one
    back. *withdrawn* is the uploader's own answer. Without one, the document counts as outdated
    if it says that it was withdrawn. *missing* are the ids of its passages that are not stored
    yet. Blocking.

    Raises
    ------
    Removed
        This text was removed, and *restore* is not set.
    RecordUnavailable
        The record cannot be read, so nobody knows what *restore* would bring back.
    """
    creator, source = stored_name(creator, source)
    document = Document(
        creator, source, stored_name(title, "")[0], "document", now_iso(),
        tuple(Passage("", chunk, {}) for chunk in chunks))
    outdated = is_withdrawn(document.opening) if withdrawn is None else withdrawn
    required_for = document.still_required_for if outdated else None
    fresh = Decision(
        creator=creator, source=source, title=document.title, fingerprint=document.fingerprint,
        history=(Step(state="outdated" if outdated else "current",
                      by="upload" if withdrawn is None else "person", at=document.stored_at),),
        reason="withdrawn" if outdated else None, required_for=required_for)
    try:
        earlier = record.about(creator, source)
        known = next((d for d in earlier if d.fingerprint == fresh.fingerprint), None)
        removed = removal.took(fresh, point_ids(chunks, creator, source), missing)
    except RecordUnavailable as exc:
        if restore:
            raise
        return fresh, f"{exc} So an earlier decision about this document may be missing here.", False

    if removed and not restore:
        by = f", replaced by {removed.replaced_by.title}" if removed.replaced_by else ""
        raise Removed(
            f"Nothing was stored: this text was removed from the library on "
            f"{removed.decided_at[:10]}{by}. Upload it with restore=true to bring it back.")
    before = removed or known
    if before is None:
        note = None
        if earlier and earlier[-1].state != "current":
            note = (f"The earlier text of this document {SAID[earlier[-1].state]}. This text is "
                    f"different, so that does not apply to it.")
        return fresh, note, withdrawn is not None
    comes_back = before.state == "removed" or restore and before.state == "hidden"
    if not comes_back and withdrawn in (None, before.state != "current"):
        return before, f"An earlier decision still applies: this document {SAID[before.state]}.", False

    about_it = {"reason": before.reason or "withdrawn", "required_for": before.required_for or required_for}
    # A removal also took the older texts under the name, and they are brought back like it.
    decision = before.model_copy(update={"title": fresh.title, "fingerprint": fresh.fingerprint}).then(
        fresh.state, "person", **(about_it if outdated else {}))
    return decision, (f"This text was {before.state} on {before.decided_at[:10]} and can be found again."
                      if comes_back else None), True


def for_article(
    creator: str, url: str, chunks: list[str], same: Optional[str], stored: bool,
) -> tuple[Optional[Decision], bool]:
    """The decision that holds for an article, if there is one, and whether the article is left
    out: it was removed, or the library has it at another address. Blocking.

    At the address where it was made, a decision holds whatever the page shows by now, and at any
    other for the article that was judged. *same* is another address where the library has this
    very text. *stored* says whether it has something for this address already.

    Raises
    ------
    BackendUnavailable, RecordUnavailable
        If the library or the record cannot be read, or an address cannot be noted.
    """
    creator, url = stored_name(creator, url)
    article = Document(
        creator, url, "", "blog", now_iso(), tuple(Passage("", chunk, {}) for chunk in chunks))
    # Asked first, so that a decision about that address which comes now is found by _judged_elsewhere.
    there = library.for_article(replace(article, source=stored_name(creator, same)[1])) if same else None
    own, found = library.for_article(article), _judged_elsewhere(article)
    if own and own.state == "removed":
        return own, True
    if found:
        document = library.get(creator, url) if stored else None
        if document is None:
            if found.state == "removed" or _is_there(found):
                if url not in found.also_at and len(found.also_at) < _MOST_ADDRESSES:
                    record.amend(found, also_at=(*found.also_at, url))
                return found, True
            if own is None or own.state == "outdated" != found.state:  # this address has the article now
                others = tuple(one for one in (*found.also_at, found.source) if one != url)
                moved = record.amend(found, source=url, also_at=others)
                if moved is None:  # somebody has decided about it since it was found
                    return for_article(creator, url, chunks, same, stored)
                return moved, False
        elif library.in_common(article, document) < record.STILL_IT:
            return found, True  # something else is stored here, and that was not judged with this
        else:
            own = own or library.standing(document)  # a copy of its own, which follows its page

    if same and (there is None or there.state == "current"):
        return None, True  # once is enough
    return own, False


def _judged_elsewhere(article: Document) -> Optional[Decision]:
    """The decision about this article that was made at another address, if none was made at this one.

    A site can serve one article at several addresses. This one shows it if it has the very text
    that was judged, or nearly that and has shown it before. What the article's own address shows
    now proves nothing: it can lead to a new article, which nobody has judged.
    """
    alike = [d for _, d in library.alike(article, record.STILL_IT) if not d.page_only]
    if any(decision.source == article.source for decision in alike):
        return None
    found = [d for d in alike if d.reason != "stored twice"
             and (d.fingerprint == article.fingerprint or article.source in d.also_at)]
    return found[-1] if found and found[-1].of_the_article else None


def _is_there(decision: Decision) -> bool:
    """Whether the library has something at the address of *decision* for which that holds.

    Not after the index was built again without it, nor once the address showed another article
    and somebody has decided about that.
    """
    document = library.get(decision.creator, decision.source)
    return document is not None and library.standing(document).key == decision.key
