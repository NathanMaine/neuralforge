"""Document loading for PDF, DOCX, TXT, HTML, CSV.

Each loader returns a dict with ``text``, ``title``, and ``metadata`` keys.
The top-level :func:`load_document` dispatches to the correct loader
based on file extension.
"""
import csv
import html
import io
import logging
import os
import threading
import zipfile
from pathlib import Path
from typing import Optional

from forge import config

logger = logging.getLogger(__name__)

# PyMuPDF does not support multithreaded use, and uploads parse in threads.
_PDF_LOCK = threading.Lock()


class DocumentTooLarge(ValueError):
    """The file, or what it unpacks to, is over ``MAX_UPLOAD_MB``."""


class UnsupportedDocument(ValueError):
    """The file is packed in a way that cannot be unpacked safely."""


def too_large() -> DocumentTooLarge:
    return DocumentTooLarge(
        f"File is larger than {config.MAX_UPLOAD_MB} MB. Set MAX_UPLOAD_MB to allow it."
    )


def _read_part(archive, name: str) -> str:
    # A small zip can expand to gigabytes and can lie about its size, so read
    # no further than the limit. zipfile can only bound deflate while unpacking.
    part = archive.getinfo(name)
    if part.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise UnsupportedDocument(
            "DOCX uses a compression method that Word does not; save it again and re-upload."
        )
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    with archive.open(part) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise too_large()
    return data.decode("utf-8")


def load_pdf(filepath: str) -> dict:
    """Extract text from a PDF using PyMuPDF.

    Parameters
    ----------
    filepath:
        Path to the PDF file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ImportError
        If PyMuPDF is not installed.
    """
    _check_exists(filepath)
    try:
        import pymupdf
    except ImportError:
        raise ImportError("PyMuPDF is required to load PDFs: pip install pymupdf")

    with _PDF_LOCK:
        doc = pymupdf.open(filepath)
        pages: list[str] = []
        limit, size = config.MAX_UPLOAD_MB * 1024 * 1024, 0
        # Pages iterate through __getitem__, which mypy does not recognize.
        for page in doc:  # type: ignore[attr-defined]
            text = page.get_text()
            if text and text.strip():
                pages.append(text.strip())
                # Pages can share one content stream, so stop as soon as the
                # text is too long instead of reading them all.
                size += len(pages[-1])
                if size > limit:
                    doc.close()
                    raise too_large()

        full_text = "\n\n".join(pages)

        # Try to get title from metadata
        meta = doc.metadata or {}
        title = meta.get("title", "") or Path(filepath).stem

        doc.close()

    return {
        "text": full_text,
        "title": title,
        "metadata": {
            "format": "pdf",
            "pages": len(pages),
            "filepath": filepath,
            **{k: v for k, v in meta.items() if v},
        },
    }


def load_docx(filepath: str) -> dict:
    """Extract text from a DOCX file.

    Uses ``zipfile`` to read the underlying XML directly, avoiding
    a dependency on ``python-docx`` while still extracting paragraph text.

    Parameters
    ----------
    filepath:
        Path to the DOCX file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    import re

    _check_exists(filepath)

    paragraphs: list[str] = []
    title = Path(filepath).stem

    with zipfile.ZipFile(filepath, "r") as zf:
        # Extract document.xml for body text
        if "word/document.xml" in zf.namelist():
            xml = _read_part(zf, "word/document.xml")
            for block in xml.split("</w:p>"):
                # No pattern here may run past a "<": unclosed tags would
                # otherwise take quadratic time and stall the server.
                block = re.sub(r"<w:(?:tab|br|cr)\b[^<>]*/>", "<w:t> </w:t>", block)
                # Only <w:t> itself: <w:tbl> and <w:tab/> also start with "<w:t".
                # Runs join with nothing between them, as Word splits words.
                text = "".join(re.findall(
                    r"<w:t(?:\s[^<>]*)?(?<!/)>([^<]*)</w:t>", block))
                if text.strip():
                    paragraphs.append(html.unescape(text).strip())

        # Try to get title from core.xml
        if "docProps/core.xml" in zf.namelist():
            core_xml = _read_part(zf, "docProps/core.xml")
            title_match = re.search(r"<dc:title>([^<]*)</dc:title>", core_xml)
            if title_match and title_match.group(1).strip():
                title = html.unescape(title_match.group(1)).strip()

    full_text = "\n\n".join(paragraphs)

    return {
        "text": full_text,
        "title": title,
        "metadata": {
            "format": "docx",
            "filepath": filepath,
        },
    }


def load_text(filepath: str) -> dict:
    """Load a plain text or markdown file.

    Parameters
    ----------
    filepath:
        Path to the .txt or .md file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    _check_exists(filepath)

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    ext = Path(filepath).suffix.lower()
    title = Path(filepath).stem

    # For markdown, try to extract first heading as title
    if ext == ".md":
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped.lstrip("# ").strip()
                break

    return {
        "text": text,
        "title": title,
        "metadata": {
            "format": ext.lstrip("."),
            "filepath": filepath,
            "size_bytes": os.path.getsize(filepath),
        },
    }


def load_html(filepath: str) -> dict:
    """Extract text from an HTML file using trafilatura.

    Parameters
    ----------
    filepath:
        Path to the HTML file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ImportError
        If trafilatura is not installed.
    """
    import re

    _check_exists(filepath)

    try:
        import trafilatura
    except ImportError:
        raise ImportError("trafilatura is required to load HTML: pip install trafilatura")

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        html_content = f.read()

    text = trafilatura.extract(
        html_content,
        include_comments=False,
        include_tables=True,
    )
    if text is None:
        text = ""

    # Try to extract title
    title = Path(filepath).stem
    title_match = re.search(r"<title>([^<]*)</title>", html_content, re.IGNORECASE)
    if title_match and title_match.group(1).strip():
        title = title_match.group(1).strip()

    return {
        "text": text,
        "title": title,
        "metadata": {
            "format": "html",
            "filepath": filepath,
        },
    }


def load_csv(filepath: str) -> dict:
    """Load a CSV file as a text representation.

    Converts the CSV into a readable text format with column headers
    and row data for ingestion into the knowledge graph.

    Parameters
    ----------
    filepath:
        Path to the CSV file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    _check_exists(filepath)

    with open(filepath, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        headers = next(reader, None)
        if headers is None:
            return {
                "text": "",
                "title": Path(filepath).stem,
                "metadata": {"format": "csv", "filepath": filepath, "rows": 0, "columns": 0},
            }

        lines: list[str] = ["Columns: " + ", ".join(headers), ""]
        # The headers repeat on every row, so a small file can expand enormously.
        # Rows are read one at a time: a list of them can dwarf the file.
        limit, size, count = config.MAX_UPLOAD_MB * 1024 * 1024, 0, 0
        for count, row in enumerate(reader, start=1):
            parts = []
            for header, value in zip(headers, row):
                parts.append(f"{header}: {value}")
            lines.append(f"Row {count}: " + " | ".join(parts))
            size += len(lines[-1])
            if size > limit:
                raise too_large()

    full_text = "\n".join(lines)

    return {
        "text": full_text,
        "title": Path(filepath).stem,
        "metadata": {
            "format": "csv",
            "filepath": filepath,
            "rows": count,
            "columns": len(headers),
        },
    }


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
    ".html": load_html,
    ".csv": load_csv,
}


def load_document(filepath: str) -> dict:
    """Load any supported document by dispatching on file extension.

    Supported extensions: ``.pdf``, ``.docx``, ``.txt``, ``.md``,
    ``.html``, ``.csv``.

    Parameters
    ----------
    filepath:
        Path to the document file.

    Returns
    -------
    dict
        ``{text: str, title: str, metadata: dict}``

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file extension is not supported.
    """
    ext = Path(filepath).suffix.lower()
    loader = LOADERS.get(ext)
    if loader is None:
        supported = ", ".join(sorted(LOADERS.keys()))
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {supported}"
        )
    document = loader(filepath)
    if len(document.get("text", "")) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise too_large()
    return document


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _check_exists(filepath: str) -> None:
    """Raise FileNotFoundError if the file does not exist."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
