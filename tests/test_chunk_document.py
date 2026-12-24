"""A control in a catalog is kept together instead of starting mid-passage."""
import time
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge.api.routes.ingest import router
from forge.ingest.chunker import chunk_document, chunk_text

_BEFORE = "Concurrent sessions are limited for each account and type. " * 7
_AC11 = (
    "AC-11 DEVICE LOCK\n"
    "Control:\n"
    "a. Prevent further access to the system by initiating a device lock after "
    "[Assignment: organization-defined time period] of inactivity; and\n"
    "b. Retain the device lock until the user reestablishes access using "
    "established identification and authentication procedures.\n"
)


def test_a_control_heading_starts_a_passage_that_holds_the_whole_control():
    passages = chunk_document(_BEFORE + "\n" + _AC11)

    control = [p for p in passages if p.startswith("AC-11 DEVICE LOCK")]
    assert len(control) == 1
    assert "initiating a device lock" in control[0]
    assert "Retain the device lock until" in control[0]


def test_nothing_is_lost_around_the_heading():
    text = _BEFORE + "\n" + _AC11

    joined = " ".join(chunk_document(text))

    assert set(text.split()) <= set(joined.split())


def test_text_without_control_headings_is_cut_as_before():
    text = (
        "3.1.10 Session lock\nUse session lock with pattern hiding displays.\n"
        "§ 170.21 Plan of Action\n"
        "AC-11 Device Lock is discussed in the next chapter of this guide.\n"
    ) * 20

    assert chunk_document(text) == chunk_text(text)


def test_contents_entries_and_wrapped_references_are_not_headings():
    text = (
        "AC-11 DEVICE LOCK ................ 35\n"
        "AC-12 AND AU-6.\n"
        "AC-13 SUPERVISION, \n"
        "Plain words that follow a list of controls. \n"
    ) * 12

    assert chunk_document(text) == chunk_text(text)


def test_a_withdrawn_control_does_not_become_a_fragment_of_its_own():
    withdrawn = (
        "AC-13 SUPERVISION AND REVIEW \u2014 ACCESS CONTROL\n"
        "[Withdrawn: Incorporated into AC-2 and AU-6.]\n"
    )

    passages = chunk_document(_BEFORE + "\n" + withdrawn + _AC11)

    assert all(len(p) >= 150 for p in passages)


def test_a_section_just_under_one_passage_is_not_followed_by_its_own_tail():
    section = "AC-14 PERMITTED ACTIONS\n" + "Identify each action. " * 21
    assert 450 < len(section.strip()) <= 500

    passages = chunk_document(_AC11 + section)

    assert sum("Identify each action" in p for p in passages) == 1


def test_empty_text_gives_no_passages():
    assert chunk_document("") == []
    assert chunk_document(" \n\t ") == []


def test_a_hostile_file_is_cut_quickly():
    text = (
        "AC-1 " + "A" * 70 + " " * 200_000 + "x\n"
        + " " * 200_000 + "\n"
        + "AC-2 A A\n" * 100_000
        + "AC-3 " + " " * 500_000 + "\n"
    )

    began = time.perf_counter()
    chunk_document(text)

    assert time.perf_counter() - began < 5


def test_document_upload_keeps_a_control_together():
    app = FastAPI()
    app.include_router(router)
    ingest = AsyncMock(return_value=1)

    with patch("forge.api.routes.ingest.ingest_chunks", ingest):
        TestClient(app).post(
            "/api/ingest/documents",
            files={"file": ("catalog.txt", (_BEFORE + "\n" + _AC11).encode())},
        )

    passages = ingest.call_args.kwargs["chunks"]
    assert any(p.startswith("AC-11 DEVICE LOCK") for p in passages)
