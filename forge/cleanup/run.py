"""One run of the clean-up: it finds, does what needs no approval, and lists the rest."""
import asyncio
import logging
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Literal, Optional, get_args

from forge import config
from forge.cleanup import library, model_check, record, removal, rules, steps, suggestions, trial
from forge.cleanup.library import Document, Lookup
from forge.cleanup.record import Decision, Key, Proposal, RecordUnavailable
from forge.cleanup.steps import Stored
from forge.cleanup.suggestions import Answered, ApprovalList, ListUnavailable, Report, Suggestion
from forge.core.errors import BackendUnavailable
from forge.core.utils import now_iso

logger = logging.getLogger(__name__)

_MOST_CHANGES = 10  # without asking, or a tenth of the library if that is more
_CITING = 5         # documents that a suggestion names

Starter = Literal["person", "schedule"]


class Busy(RuntimeError):
    """A run is going on already."""


@dataclass
class _Done:
    """What a run has done so far, so that its report has that even if it stops halfway."""

    documents: int = 0
    put_right: int = 0
    asked: int = 0
    marked: list[str] = field(default_factory=list)
    hidden: list[str] = field(default_factory=list)
    required: dict[str, str] = field(default_factory=dict)
    listed: int = 0
    problems: list[str] = field(default_factory=list)


_task: Optional[asyncio.Task] = None


def running() -> bool:
    return _task is not None and not _task.done()


def start(by: Starter) -> asyncio.Task:
    """Start a run in the background.

    Raises
    ------
    Busy
        If one is going on.
    """
    global _task
    if running():
        raise Busy("A clean-up run is already going on.")
    _task = asyncio.create_task(_run(by))
    return _task


async def stop() -> None:
    """End a run that is going on. Its report has what it did until then."""
    if _task is not None and not _task.done():
        _task.cancel()
        await asyncio.wait([_task])


async def _run(by: Starter) -> None:
    started_at, done = now_iso(), _Done()
    try:
        earlier = await asyncio.to_thread(suggestions.load)
    except ListUnavailable as exc:
        earlier = ApprovalList()
        done.problems.append(str(exc))
    found = list(earlier.suggestions)
    try:
        found = await _clean_up(done)
    except asyncio.CancelledError:
        done.problems.append("The run stopped, because the server was shut down.")
        _save(found, by, started_at, done, earlier)  # at once: nothing waits for a thread any more
        raise
    except (BackendUnavailable, RecordUnavailable) as exc:
        done.problems.append(f"The run stopped: {exc}")
    except Exception:
        logger.exception("The clean-up run stopped")
        done.problems.append("The run stopped because of an error in the program. The log has the details.")
    saving = asyncio.create_task(asyncio.to_thread(_save, found, by, started_at, done, earlier))
    try:
        await asyncio.shield(saving)
    finally:
        await asyncio.wait([saving])  # also if the server stops now


def _save(found: list[Suggestion], by: Starter, started_at: str, done: _Done, earlier: ApprovalList) -> None:
    report = Report(by=by, started_at=started_at, finished_at=now_iso(), **vars(done))
    try:
        suggestions.save(found, report, earlier)
    except OSError:
        logger.exception("The approval list could not be saved")
    logger.info("Clean-up run: %d documents, %d marked, %d hidden, %d on the approval list, %d problems",
                done.documents, len(done.marked), len(done.hidden), done.listed, len(done.problems))


async def _clean_up(done: _Done) -> list[Suggestion]:
    """The new approval list."""
    at_the_start = await asyncio.to_thread(record.load)
    documents = await asyncio.to_thread(library.load)
    finished, waiting, problems = await removal.finish(documents)
    at_the_start = {key: decision for key, decision in at_the_start.items() if key not in waiting}
    done.problems += problems
    if finished:
        documents = await asyncio.to_thread(library.load)
    done.documents = len(documents)
    done.put_right = finished + await library.put_right(documents, at_the_start, done.problems)

    found = await asyncio.to_thread(rules.find, documents)
    marked: set[tuple[str, str]] = set()
    if "mark" in config.CLEANUP_AUTO:
        found, marked = await _mark(found, at_the_start, done)

    unsettled = await asyncio.to_thread(_unsettled, documents, found)
    more, done.asked, problems = await model_check.check(unsettled)
    done.problems += problems

    stored = await asyncio.to_thread(Stored, documents)
    done.required = steps.required(stored)
    more += await _hide(await asyncio.to_thread(steps.to_hide, stored, found), stored.get, marked, done)
    more += await asyncio.to_thread(steps.after_hiding, stored)

    found = await asyncio.to_thread(_to_list, found + more, stored)
    done.listed = len(found)
    return found


async def _mark(
    found: list[Suggestion], at_the_start: Mapping[Key, Decision], done: _Done,
) -> tuple[list[Suggestion], set[tuple[str, str]]]:
    """Mark what is certain, unless that would be too much at once.

    Returns *found*, with a note on each that it did not mark for that reason, and the names of
    the documents that it marked.
    """
    certain = [s for s in found if s.certain and s.propose == "outdated"]
    new = await asyncio.to_thread(suggestions.still_open, certain)  # the others only get a replacement
    note = _too_many({s.name for s in new}, done)
    if note:
        return [_with_note(s, note) if s in new else s for s in found], set()

    marked = set()
    for suggestion in certain:
        if await _carried_out(suggestion, _by_rule, done) and suggestion in new:
            marked.add(suggestion.name)
            done.marked.append(suggestion.title)
    if certain:  # what replaced another document may be marked now, and that one's label names it
        await library.put_right(await asyncio.to_thread(library.load), at_the_start, done.problems)
    return found, marked


async def _hide(
    found: list[Suggestion], lookup: Lookup, marked: set[tuple[str, str]], done: _Done,
) -> list[Suggestion]:
    """Hide the documents that nothing speaks against, if that may run by itself.

    *marked* are those that this run has marked: one that it hides as well is one change.
    Returns what a person has to decide.
    """
    if not found:
        return []
    check = trial.Check(lookup, done.problems)
    async with trial.one_at_a_time():
        await check.start()
        if "hide" in config.CLEANUP_AUTO:
            found = await _hide_what_can_go(check, found, marked, done)
    return [await check.with_notes(s) for s in found]


async def _hide_what_can_go(
    check: trial.Check, found: list[Suggestion], marked: set[tuple[str, str]], done: _Done,
) -> list[Suggestion]:
    """Hide those of *found* that need nobody, unless that would be too much at once. Returns the others."""
    goes = await check.that_can_go([s for s in found if not s.notes])
    note = _too_many(marked | {s.name for s in goes}, done)
    if note:
        return [_with_note(s, note) if s in goes else s for s in found]

    left = list(found)
    for suggestion in goes:
        left.remove(suggestion)
        if not await _carried_out(suggestion, _hiding, done):
            break  # those after it were tried without this one
        done.hidden.append(suggestion.title)
    if goes:
        await check.look()
    return left


def _too_many(changed: Collection, done: _Done) -> str:
    """Why this run may not change so many documents by itself, or an empty string."""
    most = max(_MOST_CHANGES, done.documents // 10)
    return "" if len(changed) <= most else (
        f"Not done without asking: this run would have changed {len(changed)} documents, "
        f"and more than {most} at once can be a mistake.")


def _with_note(suggestion: Suggestion, note: str) -> Suggestion:
    return suggestion.model_copy(update={"notes": (*suggestion.notes, note)})


async def _carried_out(
    suggestion: Suggestion, make: Callable[[Suggestion], Callable[[Document, Decision], Decision]],
    done: _Done,
) -> bool:
    """Do what is suggested, unless the document was changed or decided about since."""
    try:
        await library.settle(*suggestion.name, make(suggestion), suggestion.fingerprint)
    except (library.NotStored, library.TextChanged, library.InACircle, Answered):
        return False  # the next run looks at it again
    except library.IndexBehind as exc:
        done.problems.append(f"{suggestion.title}: {exc}")
    return True


def _by_rule(suggestion: Suggestion) -> Callable[[Document, Decision], Decision]:
    def decide(document: Document, decision: Decision) -> Decision:
        if suggestions.names_the_replacement(suggestion, decision):
            return suggestions.carried_out(suggestion, decision, "rule")
        return steps.accepted(suggestion, document, decision, "rule")
    return decide


def _hiding(suggestion: Suggestion) -> Callable[[Document, Decision], Decision]:
    return lambda document, decision: steps.accepted(suggestion, document, decision, "rule")


def _unsettled(documents: list[Document], found: list[Suggestion]) -> list[Document]:
    """The current documents that no rule proposes to mark or hide."""
    settled = {s.name for s in found if s.propose != "leftovers"}
    return [d for d in documents if d.name not in settled and library.standing(d).state == "current"]


def _to_list(found: list[Suggestion], stored: Stored) -> list[Suggestion]:
    """What a person still has to answer, each with the documents that cite the one it is about."""
    removing = {s.name for s in found if s.propose == "removed"}  # with what is left behind
    listed = []
    for suggestion in suggestions.still_open(found):
        if suggestion.propose == "leftovers" and suggestion.name in removing:
            continue
        times = stored.cited_by(stored.by_name[suggestion.name])
        if times is not None:
            citing: Counter[str] = Counter()
            for name, count in times.items():
                citing[stored.by_name[name].called] += count
            suggestion = suggestion.model_copy(update={"cited_by": dict(citing.most_common(_CITING))})
        listed.append(suggestion)
    return sorted(listed, key=lambda s: get_args(Proposal).index(s.propose))
