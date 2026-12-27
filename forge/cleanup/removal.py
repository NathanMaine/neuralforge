"""Removing a document for good, with a backup, and bringing it back.

A removal has three steps, each finished before the next: the backup is written and read again,
the removal is recorded, and the passages are deleted. The next run finishes one that stopped
halfway.
"""
import asyncio
import gzip
import hashlib
import json
import logging
import math
import os
import zlib
from collections.abc import Callable, Collection, Iterable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict

from forge.cleanup import library, record, suggestions
from forge.cleanup.library import Document, NotStored, TextChanged
from forge.cleanup.record import LEFT_BEHIND, Decision, Key, RecordUnavailable, Step
from forge.cleanup.suggestions import Suggestion
from forge.core import embeddings, qdrant_client
from forge.core.errors import BackendUnavailable
from forge.core.utils import moment, now_iso, put_in_place
from forge.ingest.upserter import changing, with_label

logger = logging.getLogger(__name__)

_SAME_MODEL = 0.999  # the least that two embeddings of one text by the same model are alike

# Gets a document and the decision that holds, and returns the new one.
Make = Callable[[Document, Decision], Decision]


class BackupUnavailable(RuntimeError):
    """The backup cannot be written or read, so nothing is removed or brought back."""


class _OnlyInTheBackup(BackupUnavailable):
    """Some of a removed text is deleted already, so the removal has to wait for its backup."""


class NotPossible(RuntimeError):
    """The text cannot be brought back this way."""


# ---------------------------------------------------------------------------
# Backups
# ---------------------------------------------------------------------------

class _Point(BaseModel):
    """A stored passage: a line of a backup, after the first."""

    model_config = ConfigDict(extra="forbid")

    id: str
    vector: list[float]
    payload: dict[str, Any]


def _path(name: str) -> Path:
    return record.FOLDER / "backups" / name


def _sha256(lines: Iterable[bytes]) -> str:
    found = hashlib.sha256()
    for line in lines:
        found.update(line)
    return found.hexdigest()


def _write(entry: Decision, points: list[dict]) -> str:
    """Save *points*, the passages that *entry* removes, and return the name of the file.

    Raises
    ------
    BackupUnavailable
        If it cannot be written, or does not read back the same.
    """
    about = [entry.creator, entry.source, entry.fingerprint]
    name = (f"{now_iso().replace(':', '')}-"
            f"{hashlib.sha256(json.dumps(about).encode()).hexdigest()[:12]}.jsonl.gz")
    lines = [json.dumps(point).encode() + b"\n" for point in points]
    first = {"creator": entry.creator, "source": entry.source, "title": entry.title,
             "fingerprint": entry.fingerprint, "removed_at": entry.decided_at, "passages": len(points),
             "sha256": _sha256(lines)}  # of the lines after this one
    path = _path(name)
    temporary = path.with_name(f"{name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "wb") as file:
            with gzip.GzipFile(fileobj=file, mode="wb") as packed:
                packed.writelines([json.dumps(first).encode() + b"\n", *lines])
            file.flush()
            os.fsync(file.fileno())
        put_in_place(temporary, path)
    except OSError as exc:
        raise BackupUnavailable(
            f"The backup could not be written: {exc.strerror or type(exc).__name__}.") from exc
    finally:
        with suppress(OSError):
            temporary.unlink()
    try:
        if _read(name) != points:
            raise BackupUnavailable("The backup does not read back as it was written.")
    except BackupUnavailable:
        path.unlink(missing_ok=True)
        raise
    return name


def _read(name: str) -> list[dict]:
    """The passages in a backup.

    Raises
    ------
    BackupUnavailable
        If it is not there or is damaged.
    """
    try:
        with gzip.open(_path(name)) as file:
            first, *lines = file
        if json.loads(first)["sha256"] != _sha256(lines):
            raise ValueError("this is not what was written")
        points = [_Point.model_validate_json(line).model_dump() for line in lines]
    except (OSError, EOFError, zlib.error, ValueError, LookupError, TypeError) as exc:
        raise _unreadable(name, getattr(exc, "strerror", None)) from exc
    return points


def _unreadable(name: Optional[str], why: Optional[str] = None) -> BackupUnavailable:
    return BackupUnavailable(
        f"The backup {name}, in cleanup/backups in the data folder, cannot be read: "
        f"{why or 'it is damaged'}.")


def _backup_of(entry: Decision) -> tuple[Document, list[dict]]:
    """The text that *entry* removed, as a document and as the passages in its backup.

    Raises
    ------
    BackupUnavailable
        Also if the backup holds another text.
    """
    points = _read(entry.backup or "")
    try:
        document, = library.from_points(points)
    except (ValueError, LookupError, TypeError) as exc:
        raise _unreadable(entry.backup) from exc
    if _is_left_behind(entry):  # then all of it was, also the part that was stored last
        document = replace(document, passages=(), left_behind=document.left_behind + document.passages)
    if (document.name, _fingerprint(document, entry)) != ((entry.creator, entry.source), entry.fingerprint):
        raise _unreadable(entry.backup)
    return document, points


def took(text: Decision, passages: Collection[str], missing: Collection[str]) -> Optional[Decision]:
    """The latest removal that took the text *text* is about, if nothing else was decided about it since.

    *passages* are the ids of all its passages, and *missing* those that are not stored. Without
    its backup nobody knows what else a removal took. Blocking.
    """
    for entry in reversed(list(record.load().values())):
        if entry.key == text.key:
            return entry if entry.state == "removed" else None
        if (entry.creator, entry.source, entry.state) != (text.creator, text.source, "removed") or not entry.backup:
            continue
        with suppress(BackupUnavailable):
            points = _read(entry.backup)
            ids, texts = ({point["id"] for point in points},
                          {point["payload"].get("fingerprint") for point in points})
            # It can be a part of a newer text. And passages that an earlier version of this
            # program stored do not say whose they are.
            if text.fingerprint in texts or ids.issuperset(passages) or (
                    None in texts and missing and ids.issuperset(missing)):
                return entry
    return None


def _is_left_behind(entry: Decision) -> bool:
    return entry.fingerprint.startswith(LEFT_BEHIND)


def _fingerprint(document: Document, entry: Decision) -> str:
    """Of the part of *document* that *entry* is about."""
    return document.left_behind_fingerprint if _is_left_behind(entry) else document.fingerprint


# ---------------------------------------------------------------------------
# Removing
# ---------------------------------------------------------------------------

def _take_out(entry: Decision, before: Iterable[Decision], points: Iterable[dict]) -> Decision:
    """Remove *points* as *entry* says, which takes the place of *before*. Blocking.

    Returns it with the name of the backup.
    """
    points = [{key: point[key] for key in ("id", "vector", "payload")} for point in points]
    record.start()
    backup = _write(entry, points)
    entry = entry.model_copy(update={"backup": backup})
    try:
        record.put(entry, *before)
    except RecordUnavailable:  # nothing goes, so there is nothing to keep a copy of
        _path(backup).unlink()
        raise
    try:
        qdrant_client.delete_points([point["id"] for point in points])
    except BackendUnavailable as exc:
        raise library.IndexBehind(
            "The removal is recorded and the backup is kept, but not all passages are deleted yet: "
            "Qdrant could not be reached. The next clean-up run finishes it.") from exc
    logger.info("Removed %d passages of %s by %s. Backup: %s",
                len(points), entry.source, entry.creator, backup)
    return entry


async def remove(creator: str, source: str, make: Make, fingerprint: str) -> Decision:
    """Remove a document with everything that is stored under its name.

    Raises
    ------
    NotStored, TextChanged, BackupUnavailable, RecordUnavailable, BackendUnavailable
        Nothing was changed.
    IndexBehind
        The removal is recorded. The next run finishes it.
    """
    def work() -> Decision:
        document, points = library.as_stored(creator, source, fingerprint, vectors=True)
        return _take_out(*library.decide(document, make), points)

    async with changing(creator, source):
        return await asyncio.to_thread(work)


async def answer_left_behind(suggestion: Suggestion, remove_it: bool) -> Decision:
    """Remove what earlier uploads of a document left behind, or never ask about it again.

    Raises the same as ``remove``, and ``Answered``.
    """
    def work() -> Decision:
        document, points = library.as_stored(*suggestion.name, vectors=True)
        if document.left_behind_fingerprint != suggestion.fingerprint:
            raise TextChanged("Something else is left behind by now. The next run looks at it again.")
        entry = record.find(*suggestion.name, suggestion.fingerprint) or Decision(
            creator=document.creator, source=document.source, title=document.title,
            fingerprint=suggestion.fingerprint,
            history=(Step(state="current", by="upload", at=document.stored_at),))
        if not remove_it:
            entry = suggestions.kept(suggestion, entry)
            record.put(entry)
            return entry
        left_behind = {passage.id for passage in document.left_behind}
        return _take_out(suggestions.accepted(suggestion, entry, "person"), (),
                         (point for point in points if point["id"] in left_behind))

    async with changing(*suggestion.name):
        return await asyncio.to_thread(work)


async def finish(documents: list[Document]) -> tuple[int, set[Key], list[str]]:
    """Finish the removals that stopped halfway.

    Deletes only passages that are in the backup, from the same upload: nobody approved deleting
    a text that was stored again, nor what somebody has decided about since. *documents* is the
    library as just read. Returns how many removals it finished, those that wait for their backup,
    and what it could not do.
    """
    stored = {document.name for document in documents}
    count, waiting, problems = 0, set(), []
    for entry in (await asyncio.to_thread(record.load)).values():
        if entry.state != "removed" or not entry.backup or (entry.creator, entry.source) not in stored:
            continue
        async with changing(entry.creator, entry.source):
            try:
                count += await asyncio.to_thread(_finish, entry)
            except BackupUnavailable as exc:
                problems.append(f"The removal of {entry.title or entry.source} was not finished. {exc}")
                if isinstance(exc, _OnlyInTheBackup):
                    waiting.add(entry.key)
    return count, waiting, problems


def _finish(entry: Decision) -> bool:
    """Delete what is left of a removed text; whether there was anything."""
    points = qdrant_client.read_passages(library.PUBLISHED, entry.creator, entry.source)
    latest = [d for d in record.load().values() if (d.creator, d.source) == (entry.creator, entry.source)][-1:]
    if not points or latest != [entry]:
        return False
    try:
        removed = {_upload_of(point) for point in _read(entry.backup or "")}
    except BackupUnavailable as exc:
        if not any(_took(entry, point) for point in points):
            return False  # it is finished, and then somebody may have deleted the file
        document, = library.from_points(points)
        if _is_a_part(document, entry, exc):
            library.write_marks(document, library.marks_for(entry.then("hidden", "rule")))
            raise _OnlyInTheBackup(f"{exc} What is left of it stays hidden until that is possible.") from exc
        raise
    left = [point["id"] for point in points if _upload_of(point) in removed]
    qdrant_client.delete_points(left)
    return bool(left)


def _took(entry: Decision, point: dict) -> bool:
    """Whether a passage that is stored was there when *entry* removed what it is about, and was a part of that."""
    stored_at = point["payload"]["ingested_at"]
    if _is_left_behind(entry):  # by the upload that it starts with, which stays
        return moment(stored_at) < moment(entry.history[0].at)
    return library.is_older(stored_at, entry)


def _is_a_part(document: Document, entry: Decision, exc: BackupUnavailable) -> bool:
    """Whether some of the text that *entry* removed is only in its backup, which is there but cannot be read."""
    return (not _is_left_behind(entry) and library.is_older(document.stored_at, entry)
            and document.stored_text != entry.fingerprint
            and not isinstance(exc.__cause__, FileNotFoundError))


def _upload_of(point: dict) -> tuple[str, str]:
    """A passage of one upload: the same text has the same id in every upload."""
    return point["id"], point["payload"]["ingested_at"]


# ---------------------------------------------------------------------------
# Bringing back
# ---------------------------------------------------------------------------

async def change(
    creator: str, source: str, make: Make, backup: Optional[str] = None,
) -> tuple[Document, Decision]:
    """Decide about a document as ``library.settle`` does, also about one that was removed.

    A removed text comes back from its backup. Without *backup* that is the latest one, if
    nothing else is stored under the name.

    Raises
    ------
    NotStored, NotPossible, InACircle, BackupUnavailable, RecordUnavailable, BackendUnavailable
        Nothing was changed.
    IndexBehind
        The index is not what the record says. The next run puts it right.
    """
    async with changing(creator, source):
        found = await asyncio.to_thread(_to_bring_back, creator, source, make, backup)
        if found is None:
            return await asyncio.to_thread(library.settle_now, creator, source, make)
        entry, points, decision = found
        points = await _with_vectors_of_today(points)
        return await asyncio.to_thread(_bring_back, entry, points, decision)


def _bring_back(entry: Decision, points: list[dict], decision: Decision) -> tuple[Document, Decision]:
    """Store *points* again as *decision* says, or leave everything as it was."""
    try:
        if qdrant_client.upsert_points(points) < len(points):
            raise BackendUnavailable("vector database")
        found = (_settle_left_behind(entry) if _is_left_behind(entry) else
                 library.settle_now(entry.creator, entry.source, lambda *_: decision, entry.fingerprint))
    except (BackendUnavailable, RecordUnavailable, library.InACircle):
        try:
            qdrant_client.delete_points([point["id"] for point in points])
        except BackendUnavailable as exc:
            raise library.IndexBehind(
                "This is still removed, but some of its passages are stored again and could not be "
                "deleted: Qdrant could not be reached. The next clean-up run deletes them.") from exc
        raise
    logger.info("Brought back %d passages of %s by %s from %s",
                len(points), entry.source, entry.creator, entry.backup)
    return found


def _to_bring_back(
    creator: str, source: str, make: Make, backup: Optional[str],
) -> Optional[tuple[Decision, list[dict], Decision]]:
    """The removal that a change is about, its passages and the new decision, once nothing speaks against it.

    None if the change is about the text that is stored.
    """
    stored = qdrant_client.read_passages(library.PUBLISHED, creator, source)
    entries = [d for d in record.load().values() if (d.creator, d.source) == (creator, source)]
    removed = [entry for entry in entries if entry.state == "removed"
               and (not _is_left_behind(entry) if backup is None else entry.backup == backup)]
    if not removed:
        if backup is None:
            return None
        raise NotStored("No removed text of this document has that backup. Somebody may have brought it back "
                        "since.")
    entry = removed[-1]
    if not entry.backup:
        if stored:
            return None
        raise NotStored("This document was removed, and the record names no backup of it. "
                        "Upload the file again with restore=true.")
    try:
        document, points = _backup_of(entry)
    except BackupUnavailable as exc:
        if stored and backup is None and not _is_a_part(library.from_points(stored)[0], entry, exc):
            return None
        raise

    # An older text that went with this one and was decided about by itself since stays as it is.
    since = {d.fingerprint for d in entries[entries.index(entry) + 1:]}
    whole, points = points, [p for p in points if p["payload"].get("fingerprint") not in since]
    ids = {point["id"] for point in stored}
    if _is_left_behind(entry):
        if not stored:
            raise NotPossible("These passages are what an earlier upload left behind, and the document "
                              "itself is not in the library. Bring that back first.")
        if not points and not ids.issuperset(point["id"] for point in whole):
            raise NotPossible("Somebody has decided about this text by itself since, so it does not "
                              "come back from this backup.")
        points = [point for point in points if point["id"] not in ids]
    elif not {_upload_of(point) for point in stored} <= {_upload_of(point) for point in points}:
        now, = library.from_points(stored)
        if backup is None or now.fingerprint == entry.fingerprint:
            return None
        raise NotPossible("Another text is stored under this name now. Delete that first, or upload "
                          "this one again with restore=true.")

    decision = make(document, entry)  # so that a mistake is refused before anything is stored
    if _is_left_behind(entry) and decision.state != "current":
        raise NotPossible("What an earlier upload left behind follows its document, so the only state "
                          "to give is current.")
    library.refuse_circle(document, decision)
    return entry, points, decision


async def _with_vectors_of_today(points: list[dict]) -> list[dict]:
    """*points* as they are if the embedding model is still the same, or else with new vectors.

    The name that was embedded with each passage is not stored. It was that of the file, a title
    that somebody typed, or none for an article.
    """
    if not points:
        return points
    first = points[0]["payload"]
    file_name = Path(first["source"]).stem if first["source_type"] == "document" else ""
    names = [name.replace("_", " ") for name in (file_name, first["title"], "")]
    again = await _embed([with_label([first["text"]], name)[0] for name in names])
    if any(_alike(vector, points[0]["vector"]) >= _SAME_MODEL for vector in again):
        return points
    vectors = await _embed(with_label([point["payload"]["text"] for point in points], names[0]))
    return [{**point, "vector": vector} for point, vector in zip(points, vectors)]


async def _embed(texts: list[str]) -> list[list[float]]:
    vectors = [vector for vector in await embeddings.get_embeddings_batch(texts) if vector is not None]
    if len(vectors) < len(texts):
        raise BackendUnavailable("embedding service")
    return vectors


def _alike(a: list[float], b: list[float]) -> float:
    """The cosine of the angle between two vectors, and 0 for two of different sizes."""
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b) or 1.0)


def _settle_left_behind(entry: Decision) -> tuple[Document, Decision]:
    """Let these passages follow the document they belong to, and record that they are back."""
    document, _ = library.as_stored(entry.creator, entry.source)
    decision = library.standing(document)
    library.write_marks(document, library.marks_for(decision))
    record.put(entry.then("current", "person"))
    return document, decision
