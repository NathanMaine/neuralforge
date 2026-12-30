"""Clean-up API routes: the stored documents, and what is decided about them."""
import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from forge import config
from forge.cleanup import library, record, removal, run, steps, suggestions, trial
from forge.cleanup.library import Document
from forge.cleanup.record import LEFT_BEHIND, Decision, Reason, RecordUnavailable, Replacement
from forge.cleanup.suggestions import Suggestion
from forge.core.errors import BackendUnavailable
from forge.core.requirements import tidy
from forge.ingest.upserter import MAX_NAME_CHARS, MAX_SOURCE_CHARS

router = APIRouter(prefix="/api", tags=["cleanup"])

_Creator = Annotated[str, Field(min_length=1, max_length=MAX_NAME_CHARS)]
_Source = Annotated[str, Field(min_length=1, max_length=MAX_SOURCE_CHARS)]


class StoredDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    creator: _Creator
    source: _Source


# A document in the library, or the name of one that is not.
_ReplacedBy = Optional[Union[StoredDocument, Annotated[str, Field(max_length=MAX_NAME_CHARS)]]]


class DocumentChange(StoredDocument):
    """What a person decides about a stored document. A field that is left out stays as it is."""

    state: Optional[Literal["current", "outdated", "hidden"]] = None
    reason: Optional[Reason] = None
    replaced_by: _ReplacedBy = None
    required_for: Optional[Annotated[str, Field(max_length=100)]] = None
    # Which removed text comes back, if that is not simply the latest one under this name.
    backup: Optional[Annotated[str, Field(max_length=100)]] = None
    # When the copy was stored that the person looked at, and when the decision was made that it
    # had. Another copy is then left alone, and so is a newer decision.
    stored_at: Optional[Annotated[str, Field(max_length=100)]] = None
    decided_at: Optional[Annotated[str, Field(max_length=100)]] = None

    def given(self) -> set[str]:
        """The fields to change. Null empties the last two, and says nothing in the others."""
        said = {name for name in ("state", "reason") if getattr(self, name) is not None}
        return said | self.model_fields_set & {"replaced_by", "required_for"}


def _shown(decision: Decision, document: Optional[Document] = None) -> dict:
    """A document as the API shows it. Without *document*, one that was removed."""
    return {
        "creator": decision.creator,
        "source": decision.source,
        "title": document.title if document else decision.title,
        "source_type": document.source_type if document else None,
        "passages": len(document.passages) if document else 0,
        "left_behind": len(document.left_behind) if document else 0,
        "stored_at": document.stored_at if document else None,
        "state": decision.state,
        "reason": decision.reason,
        "replaced_by": decision.replaced_by.model_dump() if decision.replaced_by else None,
        "required_for": decision.required_for,
        "decided_by": decision.decided_by,
        "decided_at": decision.decided_at,
        "found_by": decision.found_by,
        "evidence": decision.evidence,
        "evidence_from": decision.evidence_from,
        "backup": decision.backup,
        "also_at": list(decision.also_at),
        **(library.went_by(document, decision) if document else {}),
    }


def _list() -> dict:
    documents = {document.name: document for document in library.load()}
    gone = [d for d in record.load().values() if d.state == "removed"]
    holds = {(d.creator, d.source): d for d in gone if not d.fingerprint.startswith(LEFT_BEHIND)}
    holds.update({name: library.standing(document) for name, document in documents.items()})
    found = [_shown(decision, documents.get(name)) for name, decision in sorted(holds.items())]
    return {
        "documents": found,
        "count": len(found),
        "removed_passages": [_shown(d) for d in gone if d.backup and holds.get((d.creator, d.source)) != d],
    }


@router.get("/documents")
async def list_documents():
    """Every uploaded document and followed article with its state, removed ones included.

    ``removed_passages`` is what else can come back from a backup: passages that an earlier upload
    had left behind, and earlier texts of a document that has another text now, or whose later
    text was removed as well.
    """
    try:
        return await asyncio.to_thread(_list)
    except (BackendUnavailable, RecordUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc))


def _replacement(document: Document, given: _ReplacedBy) -> Optional[Replacement]:
    """What a person says replaced *document*."""
    if not isinstance(given, StoredDocument):
        title = " ".join((given or "").split())
        return Replacement(title=title) if title else None
    stored = library.get(given.creator, given.source)
    if stored is None:
        raise HTTPException(status_code=400, detail=(
            f"{given.source!r} by {given.creator!r} is not in the library. "
            f"Give its name as text if it is kept elsewhere."))
    return library.replacement(stored, document)


def _reason(was: Optional[Reason], newer: Optional[Replacement]) -> Reason:
    """*was*, if that does not depend on whether something replaced the document."""
    if was and was not in ("replaced", "no longer applies"):
        return was
    return "replaced" if newer else "no longer applies"


def _decide(change: DocumentChange, document: Document, decision: Decision) -> Decision:
    if change.stored_at and (decision.state == "removed" or change.stored_at != document.stored_at):
        raise library.TextChanged("This document was uploaded again or removed since.")
    if change.decided_at and change.decided_at != decision.decided_at:
        raise HTTPException(status_code=409, detail=(
            f"Something else was decided about this document since: it {library.SAID[decision.state]}."))
    given = change.given()
    state = change.state or decision.state
    if state == "removed":
        raise HTTPException(status_code=409, detail=(
            "This document was removed. Give the state that it should have, to bring it back."))
    if state == "current":
        if given != {"state"}:
            raise HTTPException(status_code=400, detail=(
                "Only an outdated or hidden document has a reason, a replacement or something "
                "that still requires it. Give the state too."))
        return decision.then("current", "person")

    changes: dict = {}
    if "replaced_by" in given:
        changes["replaced_by"] = _replacement(document, change.replaced_by)
    if "required_for" in given:
        changes["required_for"] = tidy(change.required_for or "") or None
    elif decision.state == "current":
        changes["required_for"] = document.still_required_for
    if change.reason:
        changes["reason"] = change.reason
    elif decision.reason is None or "replaced_by" in given:
        changes["reason"] = _reason(decision.reason, changes.get("replaced_by"))
    return decision.then(state, "person", **changes)


@router.patch("/documents")
async def change_document(change: DocumentChange):
    """Mark a stored document as outdated, hide it, or bring it back.

    Search and chat follow at once. Nothing is embedded again, and ``current`` puts back
    exactly what was there. A document that was removed comes back from its backup.
    """
    if not change.given():
        raise HTTPException(status_code=400, detail=(
            "Nothing to change. Give state, reason, replaced_by or required_for."))
    with _refusals():
        document, decision = await removal.change(
            change.creator, change.source, lambda *now: _decide(change, *now), change.backup)
    return _shown(decision, document)


@contextmanager
def _refusals() -> Iterator[None]:
    """Turn what stops a decision into a reply that says what was changed."""
    try:
        yield
    except library.NotStored as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (library.TextChanged, library.InACircle, suggestions.Answered, removal.NotPossible) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (BackendUnavailable, RecordUnavailable, removal.BackupUnavailable,
            suggestions.ListUnavailable, trial.QuestionsUnreadable) as exc:
        raise HTTPException(status_code=503, detail=f"Nothing was changed. {exc}")
    except library.IndexBehind as exc:
        raise HTTPException(status_code=503, detail=str(exc))


# ---------------------------------------------------------------------------
# Runs and the approval list
# ---------------------------------------------------------------------------

@router.post("/cleanup/run", status_code=202)
async def start_run():
    """Start a run now. It goes on in the background, and ``GET /api/cleanup`` has the result."""
    try:
        run.start("person")
    except run.Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"running": True}


def _approval_list() -> dict:
    stored = suggestions.load()
    return {
        "suggestions": [{"id": s.id, **s.model_dump()} for s in suggestions.still_open(stored.suggestions)],
        "reports": [report.model_dump() for report in stored.reports],
    }


@router.get("/cleanup")
async def approval_list():
    """What waits for an answer, the reports of the last runs, the latest first, and the settings."""
    from forge.workers import scheduler  # the job that it starts imports this package

    running = run.running()  # before the list is read, so that it is complete once this is false
    try:
        found = await asyncio.to_thread(_approval_list)
    except (RecordUnavailable, suggestions.ListUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {
        "running": running,
        **found,
        "next_run": next((job["next_run"] for job in scheduler.get_jobs() if job["id"] == "cleanup_worker"),
                         None),
        "settings": {
            "day": config.CLEANUP_DAY,
            "auto": sorted(config.CLEANUP_AUTO),
            "wait_days": config.CLEANUP_WAIT_DAYS,
            "trusted": sorted(config.CLEANUP_TRUSTED),
            "questions": [Path(name).name for name in config.CLEANUP_QUESTIONS],
            "model_checks": config.CLEANUP_MODEL_CHECKS,
        },
    }


class Answer(BaseModel):
    """What a person says to a suggestion."""

    model_config = ConfigDict(extra="forbid")

    answer: Literal["accept", "keep"]
    replaced_by: _ReplacedBy = None  # what really replaced the document, if the suggestion is wrong


def _answered(said: Answer, suggestion: Suggestion, document: Document, decision: Decision) -> Decision:
    if said.answer == "keep":
        return suggestions.kept(suggestion, decision)
    changes: dict = {}
    if "replaced_by" in said.model_fields_set:
        newer = _replacement(document, said.replaced_by)
        changes = {"replaced_by": newer, "reason": _reason(suggestion.reason, newer)}
    return steps.accepted(suggestion, document, decision, "person", **changes)


@router.post("/cleanup/suggestions/{suggestion_id}")
async def answer_suggestion(suggestion_id: str, said: Answer):
    """Carry a suggestion out at once, or keep the document as it is and never ask that again.

    Before a document is hidden, the questions in ``CLEANUP_QUESTIONS`` are asked once more. If a
    known answer would get lost that the suggestion does not name, nothing is changed.
    """
    if said.answer == "keep" and "replaced_by" in said.model_fields_set:
        raise HTTPException(status_code=400, detail="A document that is kept has not been replaced.")
    try:
        stored = await asyncio.to_thread(suggestions.load)
    except suggestions.ListUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    suggestion = next((s for s in stored.suggestions if s.id == suggestion_id), None)
    if suggestion is None:
        raise HTTPException(status_code=404, detail="This is not on the approval list any more.")
    if "replaced_by" in said.model_fields_set and suggestion.propose != "outdated":
        raise HTTPException(status_code=400, detail=(
            "Only a document that is about to be marked can be given what replaced it here. "
            "PATCH /api/documents corrects it for one that is marked already."))

    accept = said.answer == "accept"

    def make(document: Document, decision: Decision) -> Decision:
        return _answered(said, suggestion, document, decision)

    with _refusals():
        if suggestion.propose == "leftovers":
            return _shown(await removal.answer_left_behind(suggestion, accept))
        if suggestion.propose == "removed" and accept:
            return _shown(await removal.remove(*suggestion.name, make, suggestion.fingerprint))
        if suggestion.propose == "hidden" and accept:
            document, decision = await trial.hide(suggestion, make)
        else:
            document, decision = await library.settle(*suggestion.name, make, suggestion.fingerprint)
    return _shown(decision, document)
