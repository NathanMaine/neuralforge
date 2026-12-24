"""Comprehensive tests for forge.ingest.document_loader -- 20+ tests.

Tests each format handler, the dispatcher, and error cases.
"""
import csv
import os
import sys
import zipfile
import pytest
from unittest.mock import patch

from forge.ingest.document_loader import (
    load_document,
    load_pdf,
    load_docx,
    load_text,
    load_html,
    load_csv,
    LOADERS,
    UnsupportedDocument,
)


# ---------------------------------------------------------------------------
# load_text / load_text (markdown)
# ---------------------------------------------------------------------------


class TestLoadText:
    """Tests for load_text (txt and md)."""

    def test_load_txt(self, tmp_path):
        """Plain text file is loaded correctly."""
        f = tmp_path / "test.txt"
        f.write_text("Hello, world!")
        result = load_text(str(f))
        assert result["text"] == "Hello, world!"
        assert result["title"] == "test"
        assert result["metadata"]["format"] == "txt"

    def test_load_md_with_heading(self, tmp_path):
        """Markdown file uses first heading as title."""
        f = tmp_path / "readme.md"
        f.write_text("# My Document\n\nSome content here.")
        result = load_text(str(f))
        assert result["title"] == "My Document"
        assert result["metadata"]["format"] == "md"

    def test_load_md_without_heading(self, tmp_path):
        """Markdown without heading uses filename as title."""
        f = tmp_path / "notes.md"
        f.write_text("No heading, just text.")
        result = load_text(str(f))
        assert result["title"] == "notes"

    def test_load_text_empty(self, tmp_path):
        """Empty text file returns empty text."""
        f = tmp_path / "empty.txt"
        f.write_text("")
        result = load_text(str(f))
        assert result["text"] == ""

    def test_load_text_missing_file(self):
        """Missing file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_text("/nonexistent/file.txt")

    def test_load_text_size_in_metadata(self, tmp_path):
        """Metadata includes file size."""
        f = tmp_path / "sized.txt"
        f.write_text("Some content")
        result = load_text(str(f))
        assert result["metadata"]["size_bytes"] > 0


# ---------------------------------------------------------------------------
# load_csv
# ---------------------------------------------------------------------------


class TestLoadCsv:
    """Tests for load_csv."""

    def test_load_csv_basic(self, tmp_path):
        """CSV file is loaded as text."""
        f = tmp_path / "data.csv"
        with open(str(f), "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["name", "age", "city"])
            writer.writerow(["Alice", "30", "NYC"])
            writer.writerow(["Bob", "25", "LA"])
        result = load_csv(str(f))
        assert "Alice" in result["text"]
        assert "Bob" in result["text"]
        assert result["metadata"]["rows"] == 2
        assert result["metadata"]["columns"] == 3

    def test_load_csv_empty(self, tmp_path):
        """Empty CSV returns empty text."""
        f = tmp_path / "empty.csv"
        f.write_text("")
        result = load_csv(str(f))
        assert result["text"] == ""
        assert result["metadata"]["rows"] == 0

    def test_load_csv_header_only(self, tmp_path):
        """CSV with only headers returns header info."""
        f = tmp_path / "headers.csv"
        with open(str(f), "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["col1", "col2"])
        result = load_csv(str(f))
        assert "Columns: col1, col2" in result["text"]
        assert result["metadata"]["rows"] == 0

    def test_load_csv_missing_file(self):
        """Missing CSV raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_csv("/nonexistent/data.csv")


# ---------------------------------------------------------------------------
# load_html
# ---------------------------------------------------------------------------


class TestLoadHtml:
    """Tests for load_html."""

    def test_load_html_basic(self, tmp_path):
        """HTML file is loaded and text extracted."""
        f = tmp_path / "page.html"
        f.write_text("<html><head><title>Test Page</title></head><body><p>Content</p></body></html>")

        with patch("trafilatura.extract", return_value="Content"):
            result = load_html(str(f))

        assert result["text"] == "Content"
        assert result["title"] == "Test Page"
        assert result["metadata"]["format"] == "html"

    def test_load_html_no_title(self, tmp_path):
        """HTML without title uses filename."""
        f = tmp_path / "page.html"
        f.write_text("<html><body><p>Content</p></body></html>")

        with patch("trafilatura.extract", return_value="Content"):
            result = load_html(str(f))

        assert result["title"] == "page"

    def test_load_html_extraction_fails(self, tmp_path):
        """Returns empty text when trafilatura returns None."""
        f = tmp_path / "bad.html"
        f.write_text("<html></html>")

        with patch("trafilatura.extract", return_value=None):
            result = load_html(str(f))

        assert result["text"] == ""

    def test_load_html_missing_file(self):
        """Missing HTML file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_html("/nonexistent/page.html")


# ---------------------------------------------------------------------------
# load_pdf
# ---------------------------------------------------------------------------


def _pdf_object(value):
    from pypdf import generic

    if isinstance(value, dict):
        return generic.DictionaryObject(
            {generic.NameObject(k): _pdf_object(v) for k, v in value.items()})
    if isinstance(value, list):
        return generic.ArrayObject([_pdf_object(v) for v in value])
    if isinstance(value, int):
        return generic.NumberObject(value)
    if value.startswith("/"):
        return generic.NameObject(value)
    return generic.TextStringObject(value)


def _pdf(path, pages=("Body text",), title=None, annotations=(), password=None):
    """Write a real PDF with one line of text on each page."""
    import pypdf
    from pypdf.generic import DecodedStreamObject

    writer = pypdf.PdfWriter()
    for line in pages:
        page = writer.add_blank_page(width=612, height=792)
        font = {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"}
        page[_pdf_object("/Resources")] = _pdf_object({"/Font": {"/F1": font}})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({line}) Tj ET".encode())
        page.replace_contents(stream)
    for annotation in annotations:
        box = [72, 600, 400, 620]
        writer.add_annotation(0, _pdf_object({"/Type": "/Annot", "/Rect": box, **annotation}))
    if title:
        writer.add_metadata({"/Title": title, "/Author": "Alice"})
    if password is not None:
        writer.encrypt(user_password=password, owner_password="owner", algorithm="AES-256")
    writer.write(path)
    return str(path)


def _field(value, kind="/Tx", **entries):
    return {"/Subtype": "/Widget", "/FT": kind, "/V": value, **entries}


class TestLoadPdf:
    """Tests for load_pdf."""

    def test_pages_and_metadata_are_read(self, tmp_path):
        path = _pdf(tmp_path / "real.pdf", ["Text on page 1", "Text on page 2"], title="Test PDF")

        result = load_pdf(path)

        assert result["text"] == "Text on page 1\n\nText on page 2"
        assert result["title"] == "Test PDF"
        assert result["metadata"]["format"] == "pdf"
        assert result["metadata"]["pages"] == 2
        assert result["metadata"]["author"] == "Alice"

    def test_pymupdf_is_not_needed(self, tmp_path, monkeypatch):
        """PyMuPDF is AGPL or commercial, and this repository is Apache 2.0."""
        monkeypatch.setitem(sys.modules, "pymupdf", None)  # makes the import fail
        monkeypatch.setitem(sys.modules, "fitz", None)
        from forge.ingest.pdf_worker import extract_pdf  # in process, so the block applies

        assert extract_pdf(_pdf(tmp_path / "a.pdf"))["text"] == "Body text"

    def test_no_title_in_metadata_uses_the_file_name(self, tmp_path):
        assert load_pdf(_pdf(tmp_path / "document.pdf"))["title"] == "document"

    def test_load_pdf_missing_file(self):
        """Missing PDF raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_pdf("/nonexistent/missing.pdf")

    def test_filled_form_fields_and_typed_notes_are_read(self, tmp_path):
        path = _pdf(tmp_path / "form.pdf", annotations=[
            _field("FIELDVALUE"),
            {"/Subtype": "/Widget", "/Parent": {"/FT": "/Tx", "/V": "INHERITED"}},
            _field(["CHOICE-A", "CHOICE-B"], kind="/Ch"),
            {"/Subtype": "/FreeText", "/Contents": "TYPEDNOTE"},
        ])

        text = load_pdf(path)["text"]

        for expected in ("Body text", "FIELDVALUE", "INHERITED",
                         "CHOICE-A", "CHOICE-B", "TYPEDNOTE"):
            assert expected in text

    def test_what_a_reader_does_not_see_is_not_read(self, tmp_path):
        path = _pdf(tmp_path / "hidden.pdf", annotations=[
            _field("HIDDENVALUE", **{"/F": 2}),
            _field("NOVIEWVALUE", **{"/F": 32}),
            _field("/Yes", kind="/Btn"),
            {"/Subtype": "/Text", "/Contents": "STICKYCOMMENT"},
        ])

        assert load_pdf(path)["text"] == "Body text"

    def test_a_file_encrypted_without_a_password_is_read(self, tmp_path):
        path = _pdf(tmp_path / "restricted.pdf", password="")

        assert load_pdf(path)["text"] == "Body text"

    def test_a_password_protected_file_is_refused(self, tmp_path):
        path = _pdf(tmp_path / "secret.pdf", password="open sesame")

        with pytest.raises(UnsupportedDocument, match="password"):
            load_pdf(path)

    def test_a_damaged_file_is_refused(self, tmp_path):
        path = tmp_path / "broken.pdf"
        path.write_bytes(b"%PDF-1.7 and then nothing useful")

        with pytest.raises(UnsupportedDocument, match="Could not read"):
            load_pdf(str(path))

    def test_a_file_over_the_parser_limits_is_not_called_damaged(self, tmp_path):
        from pypdf.errors import LimitReachedError
        from forge.ingest.pdf_worker import extract_pdf

        with patch("pypdf.PdfReader", side_effect=LimitReachedError("over")):
            with pytest.raises(UnsupportedDocument, match="too complex"):
                extract_pdf("any.pdf")

    def test_the_pdf_library_cannot_put_file_content_in_the_log(self, tmp_path, caplog, capfd):
        path = tmp_path / "offset.pdf"
        _pdf(path)
        data = path.read_bytes()
        start = data.rindex(b"startxref") + len(b"startxref\n")
        path.write_bytes(data[:start] + b"1\n%%EOF\n")  # pypdf warns about this

        assert load_pdf(str(path))["text"] == "Body text"
        assert not [r for r in caplog.records if r.name.startswith("pypdf")]
        assert "startxref" not in capfd.readouterr().err


# ---------------------------------------------------------------------------
# load_docx
# ---------------------------------------------------------------------------


class TestLoadDocx:
    """Tests for load_docx."""

    def test_load_docx_basic(self, tmp_path):
        """DOCX text is extracted from document.xml."""
        docx_path = tmp_path / "test.docx"

        with zipfile.ZipFile(str(docx_path), "w") as zf:
            zf.writestr(
                "word/document.xml",
                '<?xml version="1.0"?>'
                '<document><body><w:p><w:r><w:t>Hello World</w:t></w:r></w:p></body></document>',
            )
            zf.writestr(
                "docProps/core.xml",
                '<?xml version="1.0"?>'
                '<cp:coreProperties><dc:title>My Doc</dc:title></cp:coreProperties>',
            )

        result = load_docx(str(docx_path))
        assert "Hello World" in result["text"]
        assert result["title"] == "My Doc"
        assert result["metadata"]["format"] == "docx"

    def test_load_docx_no_title(self, tmp_path):
        """DOCX without title uses filename."""
        docx_path = tmp_path / "untitled.docx"

        with zipfile.ZipFile(str(docx_path), "w") as zf:
            zf.writestr(
                "word/document.xml",
                '<document><body><w:p><w:r><w:t>Content</w:t></w:r></w:p></body></document>',
            )

        result = load_docx(str(docx_path))
        assert result["title"] == "untitled"

    def test_load_docx_missing_file(self):
        """Missing DOCX raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_docx("/nonexistent/missing.docx")


# ---------------------------------------------------------------------------
# load_document (dispatcher)
# ---------------------------------------------------------------------------


class TestLoadDocument:
    """Tests for load_document dispatcher."""

    def test_dispatch_txt(self, tmp_path):
        """Dispatches .txt to load_text."""
        f = tmp_path / "file.txt"
        f.write_text("hello")
        result = load_document(str(f))
        assert result["text"] == "hello"

    def test_dispatch_md(self, tmp_path):
        """Dispatches .md to load_text."""
        f = tmp_path / "file.md"
        f.write_text("# Title\nContent")
        result = load_document(str(f))
        assert result["title"] == "Title"

    def test_unsupported_extension(self, tmp_path):
        """Unsupported extension raises ValueError."""
        f = tmp_path / "file.xyz"
        f.write_text("data")
        with pytest.raises(ValueError, match="Unsupported file type"):
            load_document(str(f))

    def test_loaders_dict_has_all_types(self):
        """LOADERS dict contains all expected extensions."""
        expected = {".pdf", ".docx", ".txt", ".md", ".html", ".csv"}
        assert set(LOADERS.keys()) == expected

    def test_dispatch_csv(self, tmp_path):
        """Dispatches .csv to load_csv."""
        f = tmp_path / "data.csv"
        with open(str(f), "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["a", "b"])
            writer.writerow(["1", "2"])
        result = load_document(str(f))
        assert result["metadata"]["format"] == "csv"


def _docx(path, document: str) -> str:
    with zipfile.ZipFile(str(path), "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", document)
    return str(path)


def test_docx_keeps_paragraphs_and_no_markup(tmp_path):
    # "<w:t" also begins <w:tbl>, <w:tc> and <w:tab/>, and Word splits words
    # across runs.
    document = (
        '<w:document><w:body>'
        '<w:p><w:r><w:t>Quan</w:t></w:r>'
        '<w:r><w:t xml:space="preserve">tization &amp; pruning</w:t></w:r></w:p>'
        '<w:tbl><w:tblPr/><w:tr><w:tc>'
        '<w:p><w:r><w:t>Bits</w:t></w:r><w:r><w:tab/><w:t>4</w:t></w:r></w:p>'
        '</w:tc></w:tr></w:tbl>'
        '</w:body></w:document>'
    )

    text = load_docx(_docx(tmp_path / "table.docx", document))["text"]

    assert text == "Quantization & pruning\n\nBits 4"


def test_docx_that_unpacks_too_large_is_refused(tmp_path, monkeypatch):
    # A few kilobytes of zip can expand to gigabytes of text.
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1, raising=False)
    document = "<w:p><w:r><w:t>" + "a" * 2 * 1024 * 1024 + "</w:t></w:r></w:p>"

    with pytest.raises(ValueError, match="MAX_UPLOAD_MB"):
        load_docx(_docx(tmp_path / "bomb.docx", document))
