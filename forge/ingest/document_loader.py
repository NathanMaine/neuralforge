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

# Parsing a PDF can take hundreds of megabytes, so uploads take turns.
_PDF_LOCK = threading.Lock()
# pypdf's warnings quote objects out of the file, unescaped. Failures are
# reported by this module instead.
logging.getLogger("pypdf").setLevel(logging.CRITICAL)

# Annotation flags for what is not shown on screen: Hidden and NoView.
_NOT_SHOWN = 2 | 32
# Pages can share one list of annotations, so a small file can ask for billions.
_MAX_ANNOTATIONS = 100_000
_INFO_KEYS = {
    "title": "/Title", "author": "/Author", "subject": "/Subject",
    "keywords": "/Keywords", "creator": "/Creator", "producer": "/Producer",
    "creationDate": "/CreationDate", "modDate": "/ModDate",
}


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


def _inherited(field, key: str):
    """A form field entry, which a widget may take from a parent field."""
    for _ in range(10):  # fields nest a few deep; a loop must not spin
        if key in field:
            return field[key]
        if "/Parent" not in field:
            break
        field = field["/Parent"]
    return None


def _typed_text(annotation) -> list[str]:
    """Text a reader sees that is not in the page content: form values, notes."""
    if int(annotation.get("/F", 0)) & _NOT_SHOWN:
        return []
    kind = annotation.get("/Subtype")
    if kind == "/FreeText" and "/Contents" in annotation:
        value = annotation["/Contents"]
    elif kind == "/Widget" and _inherited(annotation, "/FT") in ("/Tx", "/Ch"):
        value = _inherited(annotation, "/V")
    else:
        return []
    values = value if isinstance(value, list) else [value]
    return [v.strip() for v in values if isinstance(v, str) and v.strip()]


def _pdf_info(reader) -> dict[str, str]:
    info = reader.metadata or {}
    found = {name: info[key] for name, key in _INFO_KEYS.items() if key in info}
    # These are sent back as JSON, which refuses half characters.
    return {
        name: value.encode("utf-8", errors="replace").decode("utf-8")
        for name, value in found.items()
        if isinstance(value, str) and value
    }


def load_pdf(filepath: str) -> dict:
    """Extract text from a PDF using pypdf.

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
        If pypdf is not installed.
    UnsupportedDocument
        If the file is damaged, needs a password or cannot be read safely.
    """
    _check_exists(filepath)
    try:
        import pypdf
    except ImportError:
        raise ImportError("pypdf is required to load PDFs: pip install 'pypdf[crypto]'")

    pages: list[str] = []
    limit, size, annotations = config.MAX_UPLOAD_MB * 1024 * 1024, 0, 0
    with _PDF_LOCK:
        try:
            reader = pypdf.PdfReader(filepath)
            # Many files are encrypted only to restrict printing or editing.
            if reader.is_encrypted and not reader.decrypt(""):
                raise UnsupportedDocument(
                    "This PDF needs a password. Remove it and upload again."
                )
            for page in reader.pages:
                parts = [page.extract_text().strip()]
                references: list = page.annotations or []
                annotations += len(references)
                if annotations > _MAX_ANNOTATIONS:
                    raise UnsupportedDocument(
                        "This PDF has too many annotations to read safely."
                    )
                for reference in references:
                    parts += _typed_text(reference.get_object())
                text = "\n".join(part for part in parts if part)
                if text:
                    pages.append(text)
                    # Pages can share one content stream, so stop as soon as
                    # the text is too long instead of reading them all.
                    size += len(text)
                    if size > limit:
                        raise too_large()
            meta = _pdf_info(reader)
        except (DocumentTooLarge, UnsupportedDocument):
            raise
        except pypdf.errors.LimitReachedError as exc:
            raise UnsupportedDocument(
                "This PDF is too complex to read safely."
            ) from exc
        except Exception as exc:  # a damaged file can fail anywhere in pypdf
            logger.warning("Could not read a PDF: %s", type(exc).__name__)
            raise UnsupportedDocument(
                "Could not read this PDF. It may be damaged."
            ) from exc

    return {
        "text": "\n\n".join(pages),
        "title": meta.get("title") or Path(filepath).stem,
        "metadata": {
            "format": "pdf",
            "pages": len(pages),
            "filepath": filepath,
            **meta,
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
