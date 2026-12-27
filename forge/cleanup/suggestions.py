"""The approval list: what a run proposes to a person, what it did, and the answers.

The list is made again by every run. What was answered is in the record of decisions, so an
answered suggestion is recognised there and not kept track of here.
"""
import hashlib
from collections.abc import Iterable
from pathlib import Path
from threading import Lock
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forge.cleanup import library, record
from forge.cleanup.record import By, Decision, Proposal, Reason, Replacement, State, Text
from forge.core.utils import write_json

_REPORTS_KEPT = 10

_writing = Lock()  # so that what a run lists is not overwritten with a change to the list before it


class ListUnavailable(RuntimeError):
    """The approval list cannot be read."""


class Answered(RuntimeError):
    """Somebody has decided about this since."""


class _Entry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Suggestion(_Entry):
    """One step for one document, with what speaks for it."""

    creator: Text
    source: Text
    title: Text  # what a person would call it
    fingerprint: Text  # of the text it is about
    left_behind: Text = ""  # that of the passages of earlier uploads that go too, for a removal
    propose: Proposal
    reason: Optional[Reason] = None
    replaced_by: Optional[Replacement] = None
    required_for: Optional[Text] = None
    found_by: Text  # a rule, or "model"
    evidence: Text = ""
    evidence_from: Text = ""
    certain: bool = False  # needs nobody to look at it
    notes: tuple[Text, ...] = ()  # what a person should know before answering
    # The current documents that name this edition most often. None: it has no number to look for.
    cited_by: Optional[dict[Text, int]] = None

    @property
    def name(self) -> tuple[str, str]:
        return self.creator, self.source

    @property
    def id(self) -> str:
        """The same in every run, as long as everything that a person is shown is the same."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]


class Report(_Entry):
    """What one run did. Documents are named as a person would call them."""

    by: Literal["person", "schedule"]
    started_at: Text
    finished_at: Text
    documents: int = 0
    put_right: int = 0  # documents whose marks were not what the record says when it started
    asked: int = 0  # pairs of documents that the model compared
    marked: tuple[Text, ...] = ()
    hidden: tuple[Text, ...] = ()
    # The outdated documents that stay because something requires them, and what that is.
    required: dict[Text, Text] = Field(default_factory=dict)
    listed: int = 0
    problems: tuple[Text, ...] = ()  # what could not be done or checked


class ApprovalList(_Entry):
    suggestions: tuple[Suggestion, ...] = ()
    reports: tuple[Report, ...] = ()  # the latest first


def _path() -> Path:
    return record.FOLDER / "approval_list.json"


def load() -> ApprovalList:
    """What the last run left. Empty before the first one."""
    try:
        return ApprovalList.model_validate_json(_path().read_bytes())
    except FileNotFoundError:
        return ApprovalList()
    except (OSError, ValidationError) as exc:
        raise ListUnavailable(
            "The approval list, cleanup/approval_list.json in the data folder, could not be read. "
            "A run makes a new one.") from exc


def save(suggestions: list[Suggestion], report: Report, earlier: ApprovalList) -> None:
    reports = (report, *earlier.reports)[:_REPORTS_KEPT]
    found = ApprovalList(suggestions=tuple(suggestions), reports=reports)
    with _writing:
        write_json(_path(), found.model_dump(mode="json"))


def reword(suggestion: Suggestion, notes: Iterable[str]) -> None:
    """Give a suggestion other *notes*, if it is still on the list. Blocking.

    Raises
    ------
    ListUnavailable
        If the list cannot be read or written.
    """
    with _writing:
        stored = load()
        now = suggestion.model_copy(update={"notes": tuple(notes)})
        found = stored.model_copy(update={
            "suggestions": tuple(now if one == suggestion else one for one in stored.suggestions)})
        try:
            write_json(_path(), found.model_dump(mode="json"))
        except OSError as exc:
            raise ListUnavailable(
                "The approval list, cleanup/approval_list.json in the data folder, could not be written.") from exc


def _starts_from(suggestion: Suggestion) -> State:
    """The state that a document, or what its earlier uploads left behind, is in before this step."""
    if suggestion.propose in ("outdated", "leftovers"):
        return "current"
    if suggestion.propose == "hidden":
        return "current" if suggestion.found_by == "stored twice" else "outdated"
    return "hidden"


def is_open(suggestion: Suggestion, decision: Optional[Decision]) -> bool:
    """Whether it still has to be answered, given the *decision* that holds, if there is one."""
    if decision is None:
        return True
    if suggestion.propose in decision.declined:
        return False
    if decision.required_for and suggestion.propose in ("hidden", "removed"):
        return False
    return decision.state == _starts_from(suggestion) and (
        decision.state != "current" or decision.decided_by != "person")


def still_open(found: Iterable[Suggestion]) -> list[Suggestion]:
    """The ones of *found* that were not settled since. Blocking.

    Raises
    ------
    RecordUnavailable
        If the record cannot be read, also when *found* is empty.
    """
    decisions = record.load()

    def holds(suggestion: Suggestion) -> Optional[Decision]:
        own = decisions.get((*suggestion.name, suggestion.fingerprint))
        return library.for_article(own) if own and own.sketch else own
    return [s for s in found if is_open(s, holds(s))]


def _check(suggestion: Suggestion, decision: Decision) -> None:
    if not is_open(suggestion, decision):
        raise Answered("This was decided in the meantime.")


def accepted(suggestion: Suggestion, decision: Decision, by: By, **changes) -> Decision:
    """*decision* after the step that is suggested, with what speaks for it."""
    _check(suggestion, decision)
    return carried_out(suggestion, decision, by, **changes)


def names_the_replacement(suggestion: Suggestion, decision: Decision) -> bool:
    """Whether it tells what replaced a document that was marked without anybody knowing that."""
    return (suggestion.replaced_by is not None and decision.replaced_by is None
            and decision.state == "outdated" and decision.decided_by != "person")


def carried_out(suggestion: Suggestion, decision: Decision, by: By, **changes) -> Decision:
    if suggestion.propose == "back":
        return decision.then(decision.before_hiding, by)
    state: State = "removed" if suggestion.propose == "leftovers" else suggestion.propose
    if _starts_from(suggestion) != "current" and not names_the_replacement(suggestion, decision):
        return decision.then(state, by)  # what was decided about it stays as it is
    said = {name: getattr(suggestion, name) for name in (
        "reason", "replaced_by", "required_for", "found_by", "evidence", "evidence_from")}
    return decision.then(state, by, **{**{name: value for name, value in said.items() if value}, **changes})


def kept(suggestion: Suggestion, decision: Decision) -> Decision:
    """*decision* after a person said no, so that this is not asked again."""
    _check(suggestion, decision)
    if suggestion.propose == "outdated":
        return decision.then("current", "person")
    return decision.model_copy(update={"declined": (*decision.declined, suggestion.propose)})
