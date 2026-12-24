"""Read one PDF, in a process of its own.

A file of a few kilobytes can keep pypdf busy for hours or fill gigabytes of
memory, and a thread cannot be stopped. ``load_pdf`` runs this module as a
separate process with a time limit and reads the result as JSON from stdout.
"""
import json
import logging
import signal
import sys
from pathlib import Path

from forge import config
from forge.ingest.document_loader import DocumentTooLarge, UnsupportedDocument, too_large

# pypdf's warnings quote objects out of the file, and can run to gigabytes.
logging.getLogger("pypdf").setLevel(logging.CRITICAL)

TOO_COMPLEX = "This PDF is too complex to read safely."

# Annotation flags for what is not shown on screen: Hidden and NoView.
_NOT_SHOWN = 2 | 32
# Pages can share one list of annotations, so a small file can ask for billions.
_MAX_ANNOTATIONS = 100_000
# Properties are sent back to the caller, and a small file can hold huge ones.
_MAX_INFO_CHARS = 2000
_INFO_KEYS = {
    "title": "/Title", "author": "/Author", "subject": "/Subject",
    "keywords": "/Keywords", "creator": "/Creator", "producer": "/Producer",
    "creationDate": "/CreationDate", "modDate": "/ModDate",
}


def _resolved(value):
    """Follow an indirect reference, which an array element may still be."""
    return value.get_object() if hasattr(value, "get_object") else value


def _inherited(field, key: str):
    """A form field entry, which a widget may take from a parent field."""
    for _ in range(10):  # fields nest a few deep; a loop must not spin
        if not isinstance(field, dict):
            break
        if key in field:
            return field[key]
        field = field["/Parent"] if "/Parent" in field else None
    return None


def _labels(options) -> dict:
    """A drop-down stores a code and shows a label; the reader sees the label."""
    if not isinstance(options, list):
        return {}
    labels = {}
    for pair in map(_resolved, options):
        if isinstance(pair, list) and len(pair) == 2:
            code, label = _resolved(pair[0]), _resolved(pair[1])
            # Anything odd leaves the stored value as it is.
            if isinstance(code, str) and isinstance(label, str) and label.strip():
                labels[code] = label
    return labels


def _typed_text(annotation):
    """Yield text a reader sees that is not page content: form values, notes."""
    if not isinstance(annotation, dict):
        return
    flags = annotation["/F"] if "/F" in annotation else 0
    if isinstance(flags, (int, float)) and int(flags) & _NOT_SHOWN:
        return
    kind = annotation["/Subtype"] if "/Subtype" in annotation else None
    if kind == "/FreeText" and "/Contents" in annotation:
        values = [annotation["/Contents"]]
    elif kind == "/Widget" and _inherited(annotation, "/FT") in ("/Tx", "/Ch"):
        value = _inherited(annotation, "/V")
        labels = _labels(_inherited(annotation, "/Opt"))
        values = [_resolved(v) for v in (value if isinstance(value, list) else [value])]
        values = [labels.get(v, v) if isinstance(v, str) else v for v in values]
    else:
        return
    for value in values:
        if isinstance(value, str) and value.strip():
            yield value.strip()


def _pdf_info(reader) -> dict[str, str]:
    info = reader.trailer["/Info"] if "/Info" in reader.trailer else None
    if not isinstance(info, dict):
        return {}
    found = {}
    for name, key in _INFO_KEYS.items():
        value = info[key] if key in info else None
        if isinstance(value, str) and value:
            # Sent back as JSON, which refuses half characters.
            found[name] = value[:_MAX_INFO_CHARS].encode(
                "utf-8", errors="replace").decode("utf-8")
    return found


def extract_pdf(filepath: str) -> dict:
    """Extract the text and properties of a PDF. See ``load_pdf``."""
    import pypdf

    pages: list[str] = []
    limit, size, annotations = config.MAX_UPLOAD_MB * 1024 * 1024, 0, 0
    try:
        reader = pypdf.PdfReader(filepath)
        # Many files are encrypted only to restrict printing or editing.
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnsupportedDocument("This PDF needs a password. Remove it and upload again.")
        for page in reader.pages:
            parts = [page.extract_text().strip()]
            size += len(parts[0])
            references: list = page.annotations or []
            annotations += len(references)
            if annotations > _MAX_ANNOTATIONS:
                raise UnsupportedDocument("This PDF has too many annotations to read safely.")
            # Pages can share one content stream and one field value, so stop
            # as soon as the text is too long instead of reading everything.
            for reference in references:
                if size > limit:
                    raise too_large()
                for value in _typed_text(reference.get_object()):
                    size += len(value)
                    if size > limit:
                        raise too_large()
                    parts.append(value)
            if size > limit:
                raise too_large()
            text = "\n".join(part for part in parts if part)
            if text:
                pages.append(text)
        meta = _pdf_info(reader)
    except (DocumentTooLarge, UnsupportedDocument):
        raise
    except (pypdf.errors.LimitReachedError, MemoryError) as exc:
        raise UnsupportedDocument(TOO_COMPLEX) from exc
    except Exception as exc:  # a damaged file can fail anywhere in pypdf
        raise UnsupportedDocument("Could not read this PDF. It may be damaged.") from exc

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


def _limit(megabytes: int, seconds: int) -> None:
    """Bound this process.

    ``load_pdf`` stops it on time. The alarm is for when the app itself is gone.
    """
    if hasattr(signal, "alarm"):
        signal.alarm(seconds + 5)
    try:
        import resource

        cap = megabytes * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    except (ImportError, ValueError, OSError):
        pass  # macOS refuses this limit; the time limit still applies there


def main(arguments: list[str]) -> None:
    filepath, upload_mb, memory_mb, seconds = arguments
    import pypdf  # noqa: F401  (before the cap, so a broken install shows as one)

    config.MAX_UPLOAD_MB = int(upload_mb)
    _limit(int(memory_mb), int(seconds))
    # A blank line says the reader started. JSON allows it ahead of the result.
    sys.stdout.buffer.write(b"\n")
    sys.stdout.buffer.flush()
    try:
        result = extract_pdf(filepath)
    except DocumentTooLarge:
        result = {"error": "too_large"}
    except UnsupportedDocument as exc:
        cause = type(exc.__cause__).__name__ if exc.__cause__ else ""
        result = {"error": "unsupported", "detail": str(exc), "cause": cause}
    # As UTF-8: escapes would make the app hold several times the text.
    sys.stdout.buffer.write(
        json.dumps(result, ensure_ascii=False).encode("utf-8", "surrogatepass"))


if __name__ == "__main__":
    main(sys.argv[1:])
