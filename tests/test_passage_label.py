"""A passage is found by questions that name its document.

A passage cut from the middle of a long standard does not say which standard it
is from, so the document's name is embedded ahead of it. Only the vector
carries the name: the stored text, and so the point id, are unchanged.
"""
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge.api.routes.ingest import router
from forge.ingest.upserter import MAX_LABEL_CHARS, ingest_chunks


async def _ingest(label=None, chunks=("first passage", "second passage")):
    """Run ingest_chunks and return (texts embedded, points stored)."""
    embed = AsyncMock(side_effect=lambda texts: [[0.1] * 768 for _ in texts])
    extra = {} if label is None else {"label": label}
    with patch("forge.ingest.upserter.embeddings.get_embeddings_batch", embed), \
         patch("forge.ingest.upserter.qdrant_client.upsert_points",
               side_effect=len) as upsert:
        await ingest_chunks(list(chunks), "NIST", "Controls", "doc.pdf", **extra)
    return embed.call_args.args[0], upsert.call_args.args[0]


@pytest.mark.asyncio
async def test_label_is_embedded_ahead_of_each_passage_but_not_stored():
    embedded, points = await _ingest("NIST SP 800-53 Rev5")

    assert embedded == ["NIST SP 800-53 Rev5\nfirst passage",
                        "NIST SP 800-53 Rev5\nsecond passage"]
    assert [p["payload"]["text"] for p in points] == ["first passage", "second passage"]


@pytest.mark.asyncio
async def test_uploading_again_with_a_label_overwrites_the_same_points():
    _, without = await _ingest()
    _, with_label = await _ingest("NIST SP 800-53 Rev5")

    assert [p["id"] for p in with_label] == [p["id"] for p in without]


@pytest.mark.asyncio
async def test_label_is_one_short_line():
    embedded, _ = await _ingest("  Annual\n\nreport\t" + "x" * 500, chunks=("body",))

    label, body = embedded[0].split("\n")
    assert body == "body"
    assert label.startswith("Annual report x")
    assert len(label) == MAX_LABEL_CHARS


@pytest.mark.asyncio
async def test_label_with_a_half_character_can_still_be_embedded():
    embedded, _ = await _ingest("bad\udcffname", chunks=("body",))

    embedded[0].encode("utf-8")


@pytest.mark.asyncio
async def test_blank_label_adds_nothing():
    embedded, _ = await _ingest("  \n ", chunks=("body",))

    assert embedded == ["body"]


def _upload(filename, content=b"Lock the screen after inactivity.", **form):
    app = FastAPI()
    app.include_router(router)
    ingest = AsyncMock(return_value=1)
    with patch("forge.api.routes.ingest.ingest_chunks", ingest):
        response = TestClient(app).post(
            "/api/ingest/documents",
            files={"file": (filename, content)},
            data=form,
        )
    assert response.status_code == 200, response.text
    return ingest.call_args.kwargs


def test_upload_is_labelled_with_its_file_name():
    assert _upload("NIST_SP_800-53_Rev5.txt")["label"] == "NIST SP 800-53 Rev5"


def test_upload_is_labelled_with_the_title_the_user_typed():
    assert _upload("scan0001.txt", title="Access policy")["label"] == "Access policy"


def test_title_found_inside_a_file_is_not_the_label():
    page = b"<html><title>PowerPoint Presentation</title><body>Lock it.</body></html>"

    sent = _upload("CMMC_Scoping.html", page)

    assert sent["label"] == "CMMC Scoping"
    assert sent["title"] == "PowerPoint Presentation"


@pytest.mark.parametrize("name", ["notes from jane.doe@example.com.txt",
                                  "jane_doe@example.com.txt"])
def test_personal_details_are_removed_from_the_label(name):
    label = _upload(name)["label"]

    assert "example.com" not in label
    assert "jane" not in label


@pytest.mark.parametrize("name, label", [
    ("NIST_SP_800-171_2020.txt", "NIST SP 800-171 2020"),
    ("DFARS_252_204_7012.txt", "DFARS 252 204 7012"),
])
def test_document_numbers_in_a_file_name_are_not_mistaken_for_phone_numbers(name, label):
    assert _upload(name)["label"] == label


def test_a_blank_typed_title_falls_back_to_the_file_name():
    assert _upload("access_policy.txt", title="   ")["label"] == "access policy"


@pytest.mark.parametrize("name, secret", [
    ("W2_123-45-6789.txt", "123-45-6789"),
    ("jane.doe@example.com_scan.txt", "jane"),
    ("jane_doe@example.com_scan.txt", "jane"),
    ("card_4111111111111111.txt", "4111111111111111"),
    ("host_203.0.113.9.txt", "203.0.113.9"),
    ("bob@acme.example_jane@example.org.txt", "jane"),
    ("bob@acme.example_jane@example.org.txt", "bob"),
    ("a@example.com_b@example.org_carol@example.net.txt", "carol"),
])
def test_personal_details_joined_by_underscores_are_masked_everywhere(name, secret):
    sent = _upload(name)

    for field in ("label", "title", "source"):
        assert secret not in sent[field], field
