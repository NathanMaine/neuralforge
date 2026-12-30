"""Document loading for PDF, DOCX, TXT, HTML, CSV.

Each loader returns a dict with ``text``, ``title``, and ``metadata`` keys.
The top-level :func:`load_document` dispatches to the correct loader
based on file extension.
"""
import csv
import errno
import html
import importlib.util
import itertools
import json
import logging
import os
import re
import subprocess
import sys
import threading
import zipfile
import zlib
from pathlib import Path

from forge import config

logger = logging.getLogger(__name__)

# Parsing a PDF can take hundreds of megabytes, so uploads take turns.
_PDF_LOCK = threading.Lock()

# How NIST's notice begins, on a sheet in front of a publication or a draft. Only a date can stand
# above it.
_NOTICE = re.compile(
    r"\W*(?:Date updated:[\w ,]{8,24} )?"
    r"Withdrawn (?:NIST Technical Series Publication(?!s)|Draft Warning Notice)")


class DocumentTooLarge(ValueError):
    """The file, or what it unpacks to, is over ``MAX_UPLOAD_MB``."""


class UnsupportedDocument(ValueError):
    """The file is packed in a way that cannot be unpacked safely."""


class ReaderUnavailable(RuntimeError):
    """The PDF reader process never got as far as the file."""


def too_large() -> DocumentTooLarge:
    return DocumentTooLarge(
        f"File is larger than {config.MAX_UPLOAD_MB} MB. Set MAX_UPLOAD_MB to allow it."
    )


def is_withdrawn(text: str) -> bool:
    """Whether a document opens with NIST's notice that it has been withdrawn.

    A memo can quote the notice, and a list of withdrawn publications can be called like it.
    """
    opening = " ".join(text[:4000].split())
    return _NOTICE.match(opening) is not None and "has been withdrawn" in opening


_NOTE = re.compile(r"Withdrawal Note (.{1,500}?) Superseding Publication\(s\)")
_SAYS_WITHDRAWN = re.compile(r"([^.]{0,200}has been withdrawn[^.]{0,200})")


def notice_sentence(opening: str) -> str:
    """What a withdrawal notice says about it: its note, or the sentence with "has been withdrawn"."""
    note = _NOTE.search(opening) or _SAYS_WITHDRAWN.search(opening)
    return note[1].strip() if note else ""


def _read_part(archive, name: str) -> str:
    # A small zip can expand to gigabytes and can lie about its size, so read
    # no further than the limit. zipfile can only bound deflate while unpacking.
    part = archive.getinfo(name)
    if part.flag_bits & 1:
        raise UnsupportedDocument("This DOCX needs a password. Remove it and re-upload.")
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
    """Extract text from a PDF using pypdf, in a separate process.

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
    DocumentTooLarge
        If the extracted text is over ``MAX_UPLOAD_MB``.
    UnsupportedDocument
        If the file is damaged, needs a password, or takes more than
        ``PDF_TIMEOUT_SECONDS`` or ``PDF_MAX_MEMORY_MB`` to read.
    ReaderUnavailable
        If the reader process fails before it reaches the file.
    """
    _check_exists(filepath)
    if importlib.util.find_spec("pypdf") is None:
        raise ImportError("pypdf is required to load PDFs: pip install 'pypdf[crypto]'")

    # The child must find this package whatever folder the app was started in.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH")]))
    command = [
        sys.executable, "-m", "forge.ingest.pdf_worker", filepath,
        str(config.MAX_UPLOAD_MB), str(config.PDF_MAX_MEMORY_MB),
        str(config.PDF_TIMEOUT_SECONDS),
    ]
    with _PDF_LOCK:
        try:
            # Its stderr is dropped: a parser's messages can quote the file.
            done = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env, timeout=config.PDF_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            logger.warning("Stopped reading a PDF after %s s", config.PDF_TIMEOUT_SECONDS)
            raise UnsupportedDocument(
                "This PDF took too long to read. Split it, or raise PDF_TIMEOUT_SECONDS."
            ) from exc

    # The reader writes a blank line once it is ready for the file.
    if not done.stdout.startswith(b"\n"):
        logger.error(
            "The PDF reader could not start (exit code %s). To see why, run: "
            "python -m forge.ingest.pdf_worker FILE.pdf 100 4096 120", done.returncode)
        raise ReaderUnavailable("The PDF reader could not start. See the server log.")
    try:
        result = json.loads(done.stdout)
    except ValueError as exc:  # killed, or out of memory before it could answer
        logger.warning("The PDF reader stopped with exit code %s", done.returncode)
        raise UnsupportedDocument("This PDF is too complex to read safely.") from exc
    if result.get("error") == "too_large":
        raise too_large()
    if result.get("error"):
        logger.warning("Could not read a PDF: %s", result.get("cause") or result["detail"])
        raise UnsupportedDocument(result["detail"])
    return result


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
        headers = next((row for row in reader if any(map(str.strip, row))), None)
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
            for header, value in itertools.zip_longest(headers, row):
                if value is not None:
                    parts.append(f"{header}: {value}" if header else value)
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
    try:
        document = loader(filepath)
    except (zipfile.BadZipFile, zlib.error, EOFError, UnicodeDecodeError, csv.Error,
            NotImplementedError, OSError) as exc:
        # A damaged zip can point outside itself, which the system calls an
        # invalid argument. Any other fault in reading the disk is the server's.
        if isinstance(exc, OSError) and exc.errno != errno.EINVAL:
            raise
        logger.warning("Could not read a %s file: %s", ext, type(exc).__name__)
        raise UnsupportedDocument(
            f"This {ext} file is damaged or is not really a {ext} file."
        ) from exc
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
