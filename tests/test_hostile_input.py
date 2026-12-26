"""Input from outside must not exhaust memory or stall the server.

Uploads, fetched web pages and model replies are all untrusted. A pattern that
takes quadratic time holds the interpreter lock, so it stalls every request
even when it runs in a worker thread.
"""
import json
import struct
import time
import tracemalloc
import zipfile
import zlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from forge.core import nim_client
from forge.ingest import blog_scraper, conversation_miner, document_loader, pdf_worker
from forge.ingest.upserter import ingest_chunks

_MB = 1024 * 1024


def _docx(path: Path, part: str, data: bytes | str,
          compression: int = zipfile.ZIP_DEFLATED) -> str:
    with zipfile.ZipFile(path, "w", compression) as archive:
        archive.writestr(part, data)
    return str(path)


def _seconds(action) -> float:
    started = time.perf_counter()
    action()
    return time.perf_counter() - started


def test_a_docx_that_understates_its_size_is_not_unpacked_in_full(tmp_path, monkeypatch):
    real = b"A" * (50 * _MB)
    path = Path(_docx(tmp_path / "lie.docx", "word/document.xml", real))
    raw = path.read_bytes()
    # Both zip headers now claim 100 bytes, with the checksum to match.
    for true, false in ((len(real), 100), (zlib.crc32(real), zlib.crc32(real[:100]))):
        assert raw.count(struct.pack("<I", true)) == 2
        raw = raw.replace(struct.pack("<I", true), struct.pack("<I", false))
    path.write_bytes(raw)
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1)

    tracemalloc.start()
    try:
        document_loader.load_document(str(path))
    except ValueError:
        pass
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    assert peak < 10 * _MB


def test_a_docx_with_an_unbounded_compression_method_is_refused(tmp_path):
    path = _docx(tmp_path / "b.docx", "word/document.xml",
                 "<w:p><w:r><w:t>hi</w:t></w:r></w:p>", zipfile.ZIP_BZIP2)

    with pytest.raises(ValueError, match="compression"):
        document_loader.load_document(path)


@pytest.mark.parametrize("part, tag, repeats", [
    ("docProps/core.xml", "<dc:title>", 20_000),
    ("word/document.xml", "<w:t>", 20_000),
    ("word/document.xml", "<w:tab ", 60_000),
])
def test_unclosed_tags_in_a_docx_do_not_stall_the_parser(tmp_path, part, tag, repeats):
    path = _docx(tmp_path / "slow.docx", part, tag * repeats)

    assert _seconds(lambda: document_loader.load_document(path)) < 2


def test_unclosed_title_tags_in_html_do_not_stall_the_parser(tmp_path):
    path = tmp_path / "slow.html"
    path.write_text("<title>" * 20_000)

    assert _seconds(lambda: document_loader.load_document(str(path))) < 2


@pytest.mark.parametrize("discover, page", [
    (blog_scraper._discover_sitemap, "<loc>" * 12_000),
    (blog_scraper._discover_rss, "<link>" * 12_000),
    (blog_scraper._discover_rss, "<link " * 40_000),
])
def test_unclosed_tags_on_a_scraped_site_do_not_stall_discovery(discover, page):
    reply = MagicMock(ok=True, text=page, is_redirect=False)
    with patch("forge.ingest.blog_scraper.safe_get", return_value=reply):
        assert _seconds(lambda: discover("https://blog.example.com")) < 2


def test_unclosed_title_tags_on_a_scraped_page_do_not_stall_extraction():
    reply = MagicMock(ok=True, text="<title>" * 20_000, is_redirect=False)
    with patch("forge.ingest.blog_scraper.safe_get", return_value=reply), \
         patch("trafilatura.extract", return_value="Body text. " * 50), \
         patch("trafilatura.extract_metadata", return_value=None):
        assert _seconds(lambda: blog_scraper.extract_article(
            "https://blog.example.com/a")) < 2


def test_a_model_reply_with_a_long_blank_run_is_parsed_quickly():
    reply = "```" + "\n" * 1_500 + "x"  # text after it, so strip() keeps them

    assert _seconds(lambda: nim_client._extract_json(reply)) < 1


def test_fenced_json_with_text_around_it_still_parses():
    reply = 'Here it is:\n```json\n\n{"a": 1}\n\n```\nDone.'

    assert nim_client._extract_json(reply) == {"a": 1}


def test_a_csv_that_multiplies_its_header_past_the_limit_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "wide.csv"
    path.write_text("h" * 20_000 + "\n" + "1\n" * 200)
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1)

    with pytest.raises(document_loader.DocumentTooLarge):
        document_loader.load_document(str(path))


def test_extracted_text_over_the_limit_is_refused_for_every_loader(tmp_path, monkeypatch):
    path = tmp_path / "small.txt"
    path.write_text("x")
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1)
    monkeypatch.setitem(document_loader.LOADERS, ".txt",
                        lambda _: {"text": "x" * (2 * _MB), "title": "t", "metadata": {}})

    with pytest.raises(document_loader.DocumentTooLarge):
        document_loader.load_document(str(path))


@pytest.mark.asyncio
async def test_a_very_long_title_is_not_copied_into_every_chunk():
    with patch("forge.ingest.upserter.embeddings.get_embeddings_batch",
               new_callable=AsyncMock, return_value=[[0.1], [0.2]]), \
         patch("forge.ingest.upserter.qdrant_client.upsert_points", return_value=2) as upsert, \
         patch("forge.ingest.upserter._register_expert"):
        await ingest_chunks(chunks=["a", "b"], creator="alice",
                            title="T" * 100_000, source="s")

    assert [len(point["payload"]["title"]) for point in upsert.call_args[0][0]] == [300, 300]


@pytest.mark.parametrize("text", ["\n" * 20_000 + "x", " \n" * 12_000 + "x"])
def test_blank_lines_do_not_stall_conversation_format_detection(text):
    assert _seconds(lambda: conversation_miner.detect_format(text)) < 1


def test_an_indented_speaker_is_still_recognised():
    assert conversation_miner.detect_format("\n\n   Human: hello\n Assistant: hi") == "claude"
    assert conversation_miner.detect_format("\n\t User : hello\n\tGPT : hi") == "chatgpt"


@pytest.mark.asyncio
async def test_creator_and_source_names_are_not_copied_unbounded_into_every_chunk():
    with patch("forge.ingest.upserter.embeddings.get_embeddings_batch",
               new_callable=AsyncMock, return_value=[[0.1]]), \
         patch("forge.ingest.upserter.qdrant_client.upsert_points", return_value=1) as upsert, \
         patch("forge.ingest.upserter._register_expert") as register:
        await ingest_chunks(chunks=["a"], creator="c" * 100_000,
                            title="t", source="s" * 100_000)

    payload = upsert.call_args[0][0][0]["payload"]
    assert (len(payload["creator"]), len(payload["source"])) == (300, 2000)
    assert register.call_args[0][0] == payload["creator"]


@pytest.mark.asyncio
async def test_half_an_emoji_does_not_stop_a_chunk_being_stored():
    # A client that cuts an emoji in two sends text that cannot be encoded.
    stored = []
    with patch("forge.ingest.upserter.embeddings.get_embeddings_batch",
               new_callable=AsyncMock, return_value=[[0.1]]) as embed, \
         patch("forge.ingest.upserter.qdrant_client.upsert_points",
               side_effect=lambda points: stored.extend(points) or len(points)), \
         patch("forge.ingest.upserter._register_expert"):
        await ingest_chunks(chunks=["body \ud83d"], creator="c\udc00",
                            title="t\ud83d", source="s\udfff")

    json.dumps([embed.call_args[0][0], stored], ensure_ascii=False).encode("utf-8")
    assert stored[0]["payload"]["text"] == "body ?"


def test_a_pdf_over_the_limit_is_refused_without_reading_every_page(tmp_path, monkeypatch):
    # Pages can share one content stream, so a tiny file holds endless text.
    path = tmp_path / "shared.pdf"
    path.write_bytes(b"%PDF")
    page = MagicMock(annotations=None)
    page.extract_text.return_value = "x" * (600 * 1024)
    reader = MagicMock(is_encrypted=False, metadata=None, pages=[page] * 100)
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1)

    with patch("pypdf.PdfReader", return_value=reader):
        with pytest.raises(document_loader.DocumentTooLarge):
            pdf_worker.extract_pdf(str(path))

    assert page.extract_text.call_count <= 3


def test_pages_sharing_a_huge_annotation_list_do_not_run_for_ever(tmp_path):
    path = tmp_path / "annotations.pdf"
    path.write_bytes(b"%PDF")
    link = MagicMock()
    link.get_object.return_value = {"/Subtype": "/Link"}
    page = MagicMock(annotations=[link] * 60_000)
    page.extract_text.return_value = ""
    reader = MagicMock(is_encrypted=False, metadata=None, pages=[page] * 1_000)

    with patch("pypdf.PdfReader", return_value=reader):
        with pytest.raises(document_loader.UnsupportedDocument, match="annotations"):
            pdf_worker.extract_pdf(str(path))

    assert page.extract_text.call_count == 2


def test_a_csv_of_blank_lines_is_not_held_in_memory_as_rows(tmp_path, monkeypatch):
    path = tmp_path / "blank.csv"
    path.write_text("h\n" + "\n" * 900_000)
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1)

    tracemalloc.start()
    try:
        document_loader.load_document(str(path))
    except document_loader.DocumentTooLarge:
        pass
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    assert peak < 30 * _MB
