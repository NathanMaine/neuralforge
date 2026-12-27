"""The check before a document is hidden: does chat still find every known answer without it?

It looks at the passages that chat would give the model, not at what the model says: that
differs from run to run, and the passages do not.

Documents compete for the places among those passages. So what is lost without one of them
depends on which others are there, and what is said about it holds as things are at that moment.
"""
import asyncio
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from weakref import WeakValueDictionary

from forge import config
from forge.cleanup import library, suggestions
from forge.cleanup.library import Document, Lookup
from forge.cleanup.record import Decision
from forge.cleanup.suggestions import Answered, Suggestion
from forge.core import qdrant_client
from forge.core.errors import BackendUnavailable
from forge.eval import golden

_NAMED = 3  # questions that one note or problem names

# What the check can say about a document.
_NOTHING_LOST = "No known answer is lost without it."
_UNTESTED = "No question tests it: neither it nor what replaced it gives a part of a known answer."
_NO_QUESTIONS = "Nobody checked whether answers need it: CLEANUP_QUESTIONS is not set."
_STOPPED = "It could not be checked whether answers need it."
_LOSS, _MORE_LOST = 'The question "', "would lose something too."
_QUOTE_MARK = re.compile(r"^> ?", re.MULTILINE)  # which the engine puts before every quoted line


class QuestionsUnreadable(RuntimeError):
    """A question set cannot be used."""


def load_questions() -> list[golden.Question]:
    """The questions of every set in ``CLEANUP_QUESTIONS``. Blocking.

    Raises
    ------
    QuestionsUnreadable
        If a file is not there, or a line in it is no question.
    """
    try:
        return [question for path in config.CLEANUP_QUESTIONS for question in golden.load_set(path)]
    except (OSError, ValueError) as exc:
        raise QuestionsUnreadable(f"CLEANUP_QUESTIONS cannot be used: {exc}") from exc


@dataclass(frozen=True)
class Given:
    """What chat gives the model with one question, as far as the known answer goes."""

    facts: frozenset[str]    # the expected ones that are in the passages
    sources: frozenset[str]  # the expected files that passages are from
    documents: frozenset[tuple[str, str]]  # whose passages hold a part of the answer
    looked_at: frozenset[tuple[str, str]]  # which search found, whether chat uses them or not


async def ask(question: golden.Question, without: Iterable[tuple[str, str]] = ()) -> Given:
    """What chat gives the model with *question*, as if the documents *without* were hidden.

    Raises
    ------
    BackendUnavailable
        If the passages cannot be looked up.
    """
    from forge.api.routes.proxy import chat_context  # the API imports this package

    with qdrant_client.leaving_out(without) as looked_at:
        context = await chat_context(question.question)
    evidence = _plain(context.evidence())
    facts = frozenset(fact for fact in question.expected_facts if golden.has(evidence, fact))
    sources = frozenset(p["source"] for p in context.passages) & set(question.expected_sources)
    return Given(facts, sources, looked_at=frozenset(looked_at), documents=frozenset(
        (p["expert"], p["source"])
        for p, text in zip(context.passages, map(_plain, context.passage_texts()))
        if p["source"] in sources or any(golden.has(text, fact) for fact in facts)))


async def _without(
    name: tuple[str, str], questions: list[golden.Question], now: list[Given],
    gone: Sequence[tuple[str, str]] = (),
) -> list[Given]:
    """What chat gives if that document goes as well. *now* is what it gives without *gone*.

    Only the questions for which search finds it are asked. For the others nothing changes.
    """
    return [await ask(question, [*gone, name]) if name in given.looked_at else given
            for question, given in zip(questions, now)]


def _plain(text: str) -> str:
    """What chat gives the model, as a known answer is compared with it."""
    return golden.norm(_QUOTE_MARK.sub("", text))


_hiding: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


def one_at_a_time() -> asyncio.Lock:
    """The lock for whoever tries a document and then hides it: each counts on what the others leave.

    One lock, but made again when nobody has it, because a lock belongs to one event loop.
    """
    return _hiding.setdefault("hiding", asyncio.Lock())


class Check:
    """Tries documents that could be hidden.

    What could not be checked goes to *problems*. *lookup* finds a stored document by its
    creator and source.
    """

    def __init__(self, lookup: Lookup, problems: list[str]):
        self._lookup, self._problems = lookup, problems
        self._questions: list[golden.Question] = []
        self._now: list[Given] = []  # what chat gives as things are
        self._unchecked = _NO_QUESTIONS

    async def start(self) -> None:
        """Ask all questions, and note the answers that chat does not find even now."""
        try:
            self._questions = await asyncio.to_thread(load_questions)
        except QuestionsUnreadable as exc:
            self._stopped(exc)
        await self.look()
        self._problems += _missing_already(self._questions, self._now)

    async def look(self) -> None:
        """Ask all questions as things are by now."""
        try:
            self._now = [await ask(question) for question in self._questions]
        except BackendUnavailable as exc:
            self._stopped(exc)

    def _stopped(self, exc: Exception) -> None:
        self._problems.append(f"The check before hiding stopped: {exc}")
        self._unchecked, self._questions, self._now = _STOPPED, [], []

    async def that_can_go(self, found: list[Suggestion]) -> list[Suggestion]:
        """Those of *found* that can all go, in this order: questions test them, and none loses anything.

        They are tried in turn, each as if those before it had gone, and what a question tests
        already comes first. If two hold the same fact, only one of them goes.
        """
        goes: list[Suggestion] = []
        now = self._now
        for suggestion in sorted(found, key=lambda one: not _tests(one, self._lookup, now)):
            if not _tests(suggestion, self._lookup, now):
                continue
            try:
                then = await _without(suggestion.name, self._questions, now, [one.name for one in goes])
            except BackendUnavailable as exc:
                self._stopped(exc)
                return []
            if not _lost(self._questions, now, then):
                goes.append(suggestion)
                now = then
        return goes

    async def with_notes(self, suggestion: Suggestion) -> Suggestion:
        """The same with a note on what is lost if this document goes, and only this one."""
        tests, lost = _tests(suggestion, self._lookup, self._now), []
        try:
            then = await _without(suggestion.name, self._questions, self._now)
            lost = _lost(self._questions, self._now, then)
        except BackendUnavailable as exc:
            self._stopped(exc)
        if not self._now:
            said = [self._unchecked]
        elif lost:
            said = lost
        elif tests:
            said = [f"{_NOTHING_LOST} Questions that test it: {tests} of {len(self._questions)}."]
        else:
            said = [_UNTESTED]
        return suggestion.model_copy(update={"notes": (*suggestion.notes, *said)})


async def hide(
    suggestion: Suggestion, make: Callable[[Document, Decision], Decision],
) -> tuple[Document, Decision]:
    """``library.settle`` for a suggestion to hide, unless that costs something else than it says.

    What was marked, hidden, brought back or uploaded since the run can have changed which
    answers need this document, so the questions are asked again. A loss that the suggestion
    does not name is written into it, and whoever accepts it then knows.

    Raises
    ------
    Answered, QuestionsUnreadable, BackendUnavailable, ListUnavailable, and what ``settle`` raises
        Nothing was changed.
    """
    async with one_at_a_time():
        questions = await asyncio.to_thread(load_questions)
        now = [await ask(question) for question in questions]
        lost = _lost(questions, now, await _without(suggestion.name, questions, now))
        unnamed = [loss for loss in lost if loss not in suggestion.notes]

        def make_it(document: Document, decision: Decision) -> Decision:
            after = make(document, decision)  # what else speaks against it comes first
            if unnamed:
                suggestions.reword(suggestion, [n for n in suggestion.notes if not _from_the_check(n)] + lost)
                raise Answered(
                    f"Nothing was changed: what would get lost is not what this suggestion said. "
                    f"{' '.join(unnamed)} It says so now, and can be accepted again.")
            return after

        return await library.settle(*suggestion.name, make_it, suggestion.fingerprint)


def _from_the_check(note: str) -> bool:
    return note.startswith((_NOTHING_LOST, _UNTESTED, _NO_QUESTIONS, _STOPPED, _LOSS)) or note.endswith(_MORE_LOST)


def _missing_already(questions: list[golden.Question], before: list[Given]) -> list[str]:
    """A line on the known answers that chat does not find as it is: nobody would see those get lost."""
    missing = [f'"{question.question}"' for question, given in zip(questions, before)
               if set(question.expected_facts) - given.facts or question.expected_sources and not given.sources]
    return [f"{len(missing)} of {len(questions)} questions: chat does not find the whole known answer even "
            f"now, so the check before hiding cannot tell whether it gets lost. The first: "
            f"{', '.join(missing[:_NAMED])}."] if missing else []


def _tests(suggestion: Suggestion, lookup: Lookup, now: list[Given]) -> int:
    """How many known answers come, in part, from this document or from what replaced it."""
    newer = suggestion.replaced_by
    names = {suggestion.name, *(
        (one.creator, one.source) for one in (library.replacements(newer, lookup) if newer else ()))}
    return sum(not names.isdisjoint(given.documents) for given in now)


def _lost(questions: list[golden.Question], before: list[Given], now: list[Given]) -> list[str]:
    """What each question would lose, for the notes. One of the expected files is enough."""
    lost = []
    for question, was, left in zip(questions, before, now):
        said = []
        if was.sources and not left.sources:
            said.append(f"would no longer find {' or '.join(sorted(was.sources))}")
        if was.facts - left.facts:
            said.append(f"would lose: {', '.join(sorted(was.facts - left.facts))}")
        if said:
            lost.append(f'{_LOSS}{question.question}" {" and ".join(said)}.')
    more = len(lost) - _NAMED
    return lost[:_NAMED] + (
        [f"{more} more question{'s' if more > 1 else ''} {_MORE_LOST}"] if more > 0 else [])
