"""A PDF is read in a process of its own, which can be stopped.

A file of a few kilobytes can keep a PDF parser busy for hours, and a thread
cannot be interrupted.
"""
import asyncio
import json
import signal
import subprocess
import sys
import time
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from forge import config
from forge.ingest import document_loader, pdf_worker
from forge.ingest.document_loader import (
    DocumentTooLarge, ReaderUnavailable, UnsupportedDocument, load_pdf,
)
from tests.test_document_loader import _field, _pdf, _pdf_object


def _slow_pdf(path, objects=40_000) -> str:
    """A small file that takes pypdf most of a minute."""
    import pypdf
    from pypdf.generic import DecodedStreamObject

    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"}
    page[_pdf_object("/Resources")] = _pdf_object({"/Font": {"/F1": font}})
    stream = DecodedStreamObject()
    text_object = b"BT /F1 12 Tf 72 720 Td (" + b"x" * 1_000 + b") Tj ET\n"
    stream.set_data(text_object * objects)
    page.replace_contents(stream.flate_encode())
    writer.write(path)
    return str(path)


def _reference(value):
    reference = MagicMock()
    reference.get_object.return_value = value
    return reference


def _reader(page, **attributes):
    values = {"is_encrypted": False, "metadata": None, "trailer": {}, "pages": [page]}
    return MagicMock(**{**values, **attributes})


def _page(text="", annotations=None):
    page = MagicMock(annotations=annotations)
    page.extract_text.return_value = text
    return page


def _extract(reader):
    from forge.ingest.pdf_worker import extract_pdf

    with patch("pypdf.PdfReader", return_value=reader):
        return extract_pdf("any.pdf")


def test_a_file_that_would_parse_for_minutes_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr("forge.config.PDF_TIMEOUT_SECONDS", 2, raising=False)
    path = _slow_pdf(tmp_path / "slow.pdf")

    started = time.perf_counter()
    with pytest.raises(UnsupportedDocument, match="too long"):
        load_pdf(path)

    assert time.perf_counter() - started < 15


@pytest.mark.skipif(sys.platform != "linux", reason="macOS does not enforce RLIMIT_AS")
def test_the_reader_process_has_a_memory_limit(tmp_path, monkeypatch):
    # Without the limit this file reads for minutes and is refused on time. On
    # Linux the reader starts near 110 MB of address space; the limit is 160.
    path = _slow_pdf(tmp_path / "large.pdf")
    monkeypatch.setattr("forge.config.PDF_MAX_MEMORY_MB", 160, raising=False)

    with pytest.raises(UnsupportedDocument, match="too complex"):
        load_pdf(path)


def test_a_reader_process_that_dies_is_reported(tmp_path, monkeypatch):
    path = _pdf(tmp_path / "a.pdf")
    died = subprocess.CompletedProcess([], returncode=-9, stdout=b"\n")  # it had started
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: died)

    with pytest.raises(UnsupportedDocument, match="too complex"):
        load_pdf(path)


def test_annotation_text_stops_at_the_limit(monkeypatch):
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1)
    note = _reference({"/Subtype": "/FreeText", "/Contents": "x" * 100_000})

    with pytest.raises(DocumentTooLarge):
        _extract(_reader(_page(annotations=[note] * 1_000)))

    assert note.get_object.call_count <= 12


def test_a_broken_annotation_does_not_cost_the_document():
    from pypdf.generic import NullObject

    annotations = [
        _reference(NullObject()),
        _reference({"/Subtype": "/Widget", "/Parent": NullObject()}),
        _reference({"/Subtype": "/FreeText", "/F": NullObject(), "/Contents": "KEPT"}),
    ]

    assert _extract(_reader(_page("Body", annotations)))["text"] == "Body\nKEPT"


def test_unreadable_document_properties_do_not_cost_the_document():
    reader = _reader(_page("Body"), trailer={"/Info": "not a dictionary"})
    type(reader).metadata = PropertyMock(side_effect=TypeError("bad /Info"))

    assert _extract(reader)["text"] == "Body"


def test_a_drop_down_is_read_as_the_label_on_screen(tmp_path):
    choices = [["2", "Not Implemented"], ["1", "Implemented"]]
    path = _pdf(tmp_path / "form.pdf",
                annotations=[_field("2", kind="/Ch", **{"/Opt": choices})])

    assert "Not Implemented" in load_pdf(path)["text"]


def test_document_properties_are_shortened(tmp_path):
    path = _pdf(tmp_path / "long.pdf", title="T" * 100_000)

    result = load_pdf(path)

    assert len(result["title"]) == 2000
    assert len(result["metadata"]["title"]) == 2000


def test_properties_of_an_encrypted_file_are_read(tmp_path):
    path = _pdf(tmp_path / "restricted.pdf", title="Restricted", password="")

    assert load_pdf(path)["title"] == "Restricted"


def test_reading_works_from_another_folder(tmp_path, monkeypatch):
    path = _pdf(tmp_path / "a.pdf")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)

    assert document_loader.load_pdf(path)["text"] == "Body text"


def test_the_path_is_returned_as_it_was_given(tmp_path, monkeypatch):
    _pdf(tmp_path / "relative.pdf", "text")
    monkeypatch.chdir(tmp_path)

    assert load_pdf("relative.pdf")["metadata"]["filepath"] == "relative.pdf"


def _worker(*arguments):
    return subprocess.run(
        [sys.executable, "-m", "forge.ingest.pdf_worker", *arguments],
        capture_output=True, timeout=40)


def test_a_reader_that_cannot_start_is_not_blamed_on_the_file(tmp_path, monkeypatch):
    path = _pdf(tmp_path / "a.pdf")
    broken = tmp_path / "broken" / "pypdf"
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text("raise ImportError('broken install')\n")
    monkeypatch.setenv("PYTHONPATH", str(broken.parent))

    with pytest.raises(ReaderUnavailable, match="could not start"):
        load_pdf(path)


def test_the_reader_stops_itself_if_nothing_else_does(tmp_path):
    path = _slow_pdf(tmp_path / "slow.pdf")

    done = _worker(path, "100", "4096", "1")

    assert done.returncode == -signal.SIGALRM


def test_the_reader_sends_text_as_utf8_not_escapes(tmp_path, monkeypatch):
    note = {"/Subtype": "/FreeText", "/Contents": "\u6f22\u5b57 \U0001f9e0"}
    path = _pdf(tmp_path / "cjk.pdf", annotations=[note])
    real, seen = subprocess.run, []

    def spy(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(subprocess, "run", spy)

    assert "\u6f22\u5b57 \U0001f9e0" in load_pdf(path)["text"]
    assert "\u6f22\u5b57 \U0001f9e0".encode() in seen[0].stdout


def test_half_characters_survive_the_trip(monkeypatch, capfdbinary):
    monkeypatch.setattr(pdf_worker, "extract_pdf", lambda path: {"text": "a\ud800b"})
    monkeypatch.setattr(pdf_worker, "_limit", lambda megabytes, seconds: None)
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", config.MAX_UPLOAD_MB)

    pdf_worker.main(["x.pdf", "100", "4096", "30"])

    assert json.loads(capfdbinary.readouterr().out)["text"] == "a\ud800b"


@pytest.mark.parametrize("options", [
    [["CODE1", 5]],      # the label is not text
    [["CODE1", " "]],    # the label is blank
    [[{}, "label"]],     # the code cannot be looked up
    [[["a"], "label"]],
])
def test_odd_drop_down_options_keep_the_stored_value(options):
    field = _reference(_field("CODE1", "/Ch", **{"/Opt": options}))

    assert "CODE1" in _extract(_reader(_page(annotations=[field])))["text"]


def test_a_hidden_flag_written_as_a_decimal_is_honoured():
    note = _reference({"/Subtype": "/FreeText", "/Contents": "hidden note", "/F": 2.0})

    assert "hidden note" not in _extract(_reader(_page(annotations=[note])))["text"]


def test_too_much_text_is_reported_as_too_large(tmp_path, monkeypatch):
    note = {"/Subtype": "/FreeText", "/Contents": "x" * 1_100_000}
    path = _pdf(tmp_path / "big.pdf", annotations=[note])
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1)

    with pytest.raises(DocumentTooLarge):
        load_pdf(path)


def test_running_out_of_memory_is_reported_as_too_complex():
    page = _page()
    page.extract_text.side_effect = MemoryError

    with pytest.raises(UnsupportedDocument, match="too complex"):
        _extract(_reader(page))


@pytest.mark.parametrize("name, value", [
    ("PDF_TIMEOUT_SECONDS", 0),
    ("PDF_MAX_MEMORY_MB", 0),
    ("PDF_MAX_MEMORY_MB", 100),
])
def test_refuses_to_start_with_an_unusable_pdf_limit(monkeypatch, name, value):
    from forge.api.main import app, lifespan

    monkeypatch.setattr(config, name, value)
    # Nothing past the settings check may run.
    monkeypatch.setattr("forge.api.main.GraphStore", MagicMock(side_effect=AssertionError))

    async def start():
        async with lifespan(app):
            pass

    with pytest.raises(RuntimeError, match=name):
        asyncio.run(start())
