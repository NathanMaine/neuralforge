"""A control in a catalog is kept together instead of starting mid-passage."""
import time
from unittest.mock import AsyncMock, patch

import pytest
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


def test_capitalised_lines_without_a_control_under_them_are_not_headings():
    text = (
        "FY-24 BUDGET SUMMARY\nFunds are planned for the coming year. \n"
        "AC-2(6) DYNAMIC PRIVILEGE MANAGEMENT\nx x\n"
    ) * 20

    assert chunk_document(text) == chunk_text(text)


def test_every_word_of_a_long_control_is_kept_and_passages_overlap():
    body = " ".join(f"word{n:04d}" for n in range(400))
    text = _BEFORE + "\nAC-2 ACCOUNT MANAGEMENT\nControl:\n" + body

    passages = [p for p in chunk_document(text) if "word" in p]

    assert set(body.split()) <= set(" ".join(passages).split())
    assert all(len(p) < 650 for p in passages)
    for first, second in zip(passages, passages[1:]):
        assert first[-30:] in second


def test_a_long_control_does_not_end_in_a_fragment():
    text = "AC-2 ACCOUNT MANAGEMENT\nControl:\n" + "Review each account. " * 23 + "Last."
    assert 500 < len(text) < 600

    passages = chunk_document(_BEFORE + "\n" + text)

    assert all(len(p) >= 150 for p in passages)
    assert passages[-1].endswith("Last.")


def test_a_short_withdrawn_control_does_not_cut_the_next_one_in_half():
    withdrawn = "AC-13 SUPERVISION\n[Withdrawn: Incorporated into AC-2.]\n"
    following = ("AC-14 PERMITTED ACTIONS\nControl:\n"
                 + "Identify user actions that need no sign in. " * 8 + "End of AC-14.")

    passages = chunk_document(_BEFORE + "\n" + _AC11 + withdrawn + following)

    control = [p for p in passages if p.startswith("AC-14 PERMITTED ACTIONS")]
    assert len(control) == 1
    assert control[0].endswith("End of AC-14.")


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
    section = "AC-14 PERMITTED ACTIONS\nControl:\n" + "Identify each action. " * 21
    assert 450 < len(section.strip()) <= 500

    passages = chunk_document(_AC11 + section)

    assert sum("Identify each action" in p for p in passages) == 1


def test_empty_text_gives_no_passages():
    assert chunk_document("") == []
    assert chunk_document(" \n\t ") == []


def test_a_hostile_file_is_cut_quickly():
    text = (
        "AC-1 A" + " " * 200_000 + "x\n"
        + "AC-2 A A\nControl:\n" * 100_000
        + "AC-3 A A\n" + " \n" * 200_000
        + "AC-4 " + " " * 500_000 + "\n"
    )

    began = time.perf_counter()
    chunk_document(text)

    assert time.perf_counter() - began < 5


def test_a_long_line_of_spaces_does_not_stall_the_cut():
    text = "AC-1 A" + " " * 10_000_000 + "x\n"

    began = time.perf_counter()
    chunk_document(text)

    assert time.perf_counter() - began < 1.5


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


_HEADING = "AC-2 ACCOUNT MANAGEMENT\nControl:\n"


def test_no_two_passages_of_a_control_repeat_most_of_each_other():
    for length in range(450, 1800, 1):
        body = "".join(f"w{n:04d} " for n in range(length // 6 + 1))
        control = (_HEADING + body)[:length].rstrip()

        passages = [p for p in chunk_document(_BEFORE + "\n" + control) if "w0" in p]

        assert sum(map(len, passages)) <= len(control) + 50 * (len(passages) - 1), length
        assert all(150 <= len(p) < 650 for p in passages), length
        assert control.endswith(passages[-1][-20:]), length


def test_a_title_wrapped_over_two_lines_is_still_a_heading():
    wrapped = ("AC-14 PERMITTED ACTIONS WITHOUT IDENTIFICATION OR \n"
               "AUTHENTICATION \nControl:\n" + "Identify each action. " * 8)

    passages = chunk_document(_BEFORE + "\n" + wrapped)

    assert any(p.startswith("AC-14 PERMITTED ACTIONS WITHOUT") for p in passages)


def test_the_line_before_a_heading_does_not_become_part_of_it():
    listed = "AC-10 CONCURRENT SESSION CONTROL\n"

    passages = chunk_document(_BEFORE + "\n" + listed + _AC11)

    assert any(p.startswith("AC-11 DEVICE LOCK") for p in passages)


def test_a_short_preamble_stays_with_the_first_control():
    passages = chunk_document("ACME CATALOG\nA short note.\n\n" + _AC11)

    assert len(passages) == 1


def test_a_withdrawn_control_is_a_heading():
    withdrawn = ("AC-13 SUPERVISION AND REVIEW\n[Withdrawn: Incorporated into AC-2.]\n"
                 + "Related text follows here. " * 8)

    passages = chunk_document(_BEFORE + "\n" + withdrawn)

    assert any(p.startswith("AC-13 SUPERVISION") for p in passages)


def test_blank_lines_may_separate_a_heading_from_its_control():
    spaced = _AC11.replace("AC-11 DEVICE LOCK\n", "AC-11 DEVICE LOCK\n \n\n")

    passages = chunk_document(_BEFORE + "\n" + spaced)

    assert any(p.startswith("AC-11 DEVICE LOCK") for p in passages)


@pytest.mark.parametrize("title, is_heading", [
    ("Device Lock", False),
    ("DEVICE LOCK " + "AND MORE " * 8, True),
    ("DEVICE LOCK " + "AND MORE " * 12, False),
])
def test_only_a_short_all_capitals_line_is_a_heading(title, is_heading):
    text = _BEFORE + "\n" + _AC11.replace("DEVICE LOCK", title)

    assert (chunk_document(text) != chunk_text(text)) is is_heading
