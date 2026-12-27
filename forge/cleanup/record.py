"""What has been decided about each document.

The record is a file of its own and it is the truth. The search index holds only a copy of
what search needs (library.py). So decisions outlive an index that is built again, and every
loader asks here before it stores a document.
"""
import hashlib
import json
import threading
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forge.config import DATA_DIR
from forge.core.utils import now_iso, write_json

FOLDER = Path(DATA_DIR) / "cleanup"

State = Literal["current", "outdated", "hidden", "removed"]
By = Literal["upload", "rule", "person"]
Reason = Literal["withdrawn", "replaced", "draft", "stored twice", "no longer applies"]
# What can be proposed, in the order of the approval list: the state it had before it was hidden,
# another state, or removing what earlier uploads left behind.
Proposal = Literal["back", "outdated", "hidden", "removed", "leftovers"]
# A limit also makes pydantic refuse half characters, which could be written but not read again.
Text = Annotated[str, Field(max_length=4000)]

# Begins the fingerprint of what earlier uploads left behind, which is decided about by itself.
LEFT_BEHIND = "left behind "

# An article is still the one that was judged if so much of the two texts is the same, see ``share``.
STILL_IT = 0.8
_RUN = 12  # characters, not counting white space, because some languages have none between words
_KEPT = 256  # runs: enough to be about 0.05 off
_HASH = 8  # characters

Key = tuple[str, str, str]  # creator, source, fingerprint

_lock = threading.Lock()


class RecordUnavailable(RuntimeError):
    """The record cannot be read or saved, so nothing may be decided."""


class _Entry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Replacement(_Entry):
    """What replaced a document. Only a stored one has a creator and a source."""

    title: Text
    creator: Optional[Text] = None
    source: Optional[Text] = None


class Step(_Entry):
    state: State
    by: By
    at: Text


class Decision(_Entry):
    """What was decided about one text of one document.

    An article is another matter, see ``library.for_article``. Only a decision about one has a sketch.
    """

    creator: Text
    source: Text
    title: Text = ""
    fingerprint: Text
    history: tuple[Step, ...] = Field(min_length=1)  # the last step holds
    reason: Optional[Reason] = None
    replaced_by: Optional[Replacement] = None
    required_for: Optional[Text] = None
    found_by: Text = ""  # the rule that found it, or "model"
    evidence: Text = ""
    evidence_from: Text = ""
    declined: tuple[Proposal, ...] = ()  # what a person said no to
    backup: Optional[Text] = None
    sketch: Text = ""  # of the text that was judged, see ``sketch``
    also_at: tuple[Text, ...] = ()  # the other addresses where the same article has been seen
    # The address showed another article than the one that was judged, so this holds for the
    # address, and nobody knows whether that article was meant too. See ``library.decide``.
    page_only: bool = False

    @property
    def key(self) -> Key:
        return self.creator, self.source, self.fingerprint

    @property
    def state(self) -> State:
        return self.history[-1].state

    @property
    def decided_by(self) -> By:
        return self.history[-1].by

    @property
    def decided_at(self) -> str:
        return self.history[-1].at

    @property
    def hidden_since(self) -> str:
        """When it was hidden, however often that was changed since."""
        since = self.decided_at
        for step in reversed(self.history):
            if step.state != "hidden":
                break
            since = step.at
        return since

    @property
    def before_hiding(self) -> State:
        """The state it had when search still found it."""
        return next((step.state for step in reversed(self.history) if step.state in ("current", "outdated")),
                    "current" if self.reason == "stored twice" else "outdated")

    @property
    def of_the_article(self) -> bool:
        """Whether it holds for an article whatever its text is by now.

        Only that it is current or stored twice is about one text at one address.
        """
        return self.state != "current" and self.reason != "stored twice"

    def then(self, state: State, by: By, **changes) -> "Decision":
        """This decision after one more step.

        Only a removed document has a backup, and nothing that was said about an outdated one
        holds for a current one. What a person brings back is not hidden again.
        """
        fields: dict = {**dict(self), "backup": None}
        if state == "current":
            fields.update(reason=None, replaced_by=None, required_for=None,
                          found_by="", evidence="", evidence_from="", also_at=(), page_only=False)
        if by == "person" and self.state in ("hidden", "removed") and state in ("current", "outdated"):
            fields["declined"] = tuple(dict.fromkeys((*self.declined, "hidden")))
        step = Step(state=state, by=by, at=now_iso())
        return Decision(**{**fields, **changes, "history": (*self.history, step)})


class _File(_Entry):
    decisions: tuple[Decision, ...]


# The file as last read, by its path, inode, time and size.
_cache: Optional[tuple[tuple, "Mapping[Key, Decision] | RecordUnavailable"]] = None


def fingerprint(chunks: list[str]) -> str:
    """The same for the same passages in the same order, whatever the document is called."""
    # As they are stored, see upserter.
    chunks = [chunk.encode("utf-8", errors="replace").decode("utf-8") for chunk in chunks]
    return hashlib.sha256(json.dumps(chunks).encode()).hexdigest()


def sketch(chunks: Iterable[str]) -> str:
    """What tells how much this text has in common with another one. The text itself cannot be read from it.

    The smallest hashes of its runs of characters, so that of a long text it is a fair sample.
    Where the text was cut into passages does not matter.
    """
    runs: set[str] = set()
    for chunk in chunks:
        text = "".join(chunk.split())
        runs.update(text[at:at + _RUN] for at in range(max(1, len(text) - _RUN + 1)))
    hashes = {hashlib.blake2b(run.encode("utf-8", errors="replace"), digest_size=_HASH // 2).hexdigest()
              for run in runs}
    return "".join(sorted(hashes)[:_KEPT])


@lru_cache(maxsize=1024)  # a run compares every article with each that was judged
def _hashes(sketch: str) -> frozenset[str]:
    return frozenset(sketch[at:at + _HASH] for at in range(0, len(sketch), _HASH))


def share(one: str, other: str) -> float:
    """How much of the longer of two texts is in the other one, from 0 to 1, going by their sketches.

    So a page with many articles is not the same as one of them.
    """
    mine, theirs = _hashes(one), _hashes(other)
    return len(mine & theirs) / max(len(mine), len(theirs), 1)


def _path() -> Path:
    return FOLDER / "decisions.json"


def _unavailable(why: str, what_to_do: str = "Repair it or put a copy back.") -> RecordUnavailable:
    return RecordUnavailable(
        f"The record of clean-up decisions, cleanup/decisions.json in the data folder, {why}. "
        f"{what_to_do} Until then nothing is marked or removed.")


def _read(path: Path) -> "Mapping[Key, Decision] | RecordUnavailable":
    try:
        found = _File.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        first = exc.errors()[0]
        reason = " ".join([*(str(part) for part in first["loc"]), first["msg"]])
        return _unavailable(f"cannot be read: {reason}")
    return MappingProxyType({d.key: d for d in found.decisions})


def load() -> Mapping[Key, Decision]:
    """Every decision, the latest last. Empty when nothing has been decided yet.

    Raises
    ------
    RecordUnavailable
        If the file cannot be read, or is missing although documents have been removed. What is
        there is left as it is.
    """
    global _cache
    path = _path()
    try:
        found = path.stat()
        stamp = (str(path), found.st_ino, found.st_mtime_ns, found.st_size)
        cached = _cache
        if cached is None or cached[0] != stamp:
            cached = _cache = (stamp, _read(path))
    except FileNotFoundError:
        if any((FOLDER / "backups").glob("*.jsonl.gz")):
            raise _unavailable(
                "is missing, although cleanup/backups holds documents that were removed",
                "Put a copy back, or move those backups away to start a new record.") from None
        return {}
    except OSError as exc:  # which can pass, so it is not kept
        raise _unavailable(f"cannot be read: {exc.strerror or type(exc).__name__}") from exc
    if isinstance(cached[1], RecordUnavailable):
        raise RecordUnavailable(str(cached[1]))
    return cached[1]


def find(creator: str, source: str, fingerprint: str) -> Optional[Decision]:
    """The decision about this text of the document, if there is one."""
    return load().get((creator, source, fingerprint))


def about(creator: str, source: str) -> list[Decision]:
    """The decisions about every text the document has had, the latest last."""
    return [d for d in load().values() if (d.creator, d.source) == (creator, source)
            and not d.fingerprint.startswith(LEFT_BEHIND)]


def _save(decisions: Iterable[Decision]) -> None:
    global _cache
    try:
        write_json(_path(), {"decisions": [d.model_dump(mode="json") for d in decisions]})
    except OSError as exc:
        raise RecordUnavailable(
            f"The decision could not be saved: {exc.strerror or type(exc).__name__}.") from exc
    _cache = None


def put(decision: Decision, *instead_of: Decision) -> None:
    """Save *decision* in place of an earlier one about the same text, and of *instead_of*.

    Raises
    ------
    RecordUnavailable
        If the file cannot be read or written. It is left as it is.
    """
    replaced = {d.key for d in (decision, *instead_of)}
    with _lock:
        _save([*(d for key, d in load().items() if key not in replaced), decision])


def amend(decision: Decision, **fields) -> Optional[Decision]:
    """Change *fields* of a decision that stays the same, and return it.

    It keeps its place, unless it moves to another address: there it is the latest one. None if
    somebody has decided again since *decision* was read: then nothing is saved. Raises the same
    as ``put``.
    """
    changed = Decision(**{**dict(decision), **fields})
    with _lock:
        decisions = list(load().values())
        if decision not in decisions:
            return None
        place = decisions.index(decision)
        del decisions[place]
        decisions.insert(place if changed.source == decision.source else len(decisions), changed)
        _save(decisions)
    return changed


def start() -> None:
    """Make the file if there is none, because backups without one mean that it was lost.

    Raises the same as ``put``.
    """
    with _lock:
        if not load() and not _path().exists():
            _save([])


def requirements() -> set[str]:
    """What still requires some outdated document.

    Empty while the record cannot be read: search goes on without it.
    """
    try:
        decisions = load()
    except RecordUnavailable:
        return set()
    return {d.required_for for d in decisions.values() if d.required_for and d.state == "outdated"}
