"""Ingest API routes -- document upload, blog scraping, auto-capture."""
import asyncio
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from forge import config
from forge.cleanup import library, loading, record
from forge.cleanup.record import RecordUnavailable
from forge.core import qdrant_client
from forge.core.errors import BackendUnavailable
from forge.ingest.blog_scraper import SourcesUnreadable, add_source, load_sources, scrape_blog
from forge.ingest.chunker import chunk_document, chunk_text
from forge.ingest.conversation_miner import mine_conversation
from forge.ingest.document_loader import (
    LOADERS, DocumentTooLarge, ReaderUnavailable, UnsupportedDocument, load_document, too_large,
)
from forge.ingest.pii_scrubber import scrub_pii
from forge.ingest.upserter import (
    MAX_NAME_CHARS, MAX_SOURCE_CHARS, changing, compare_stored, ingest_chunks,
)
from forge.ingest.url_guard import BlockedURL, check_url

router = APIRouter(prefix="/api/ingest", tags=["ingest"])
logger = logging.getLogger(__name__)

# PDFs wait for a thread of their own. Reading one can take minutes, and the
# shared pool also serves search and chat.
_PDF_READER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-reader")

# Auto-capture state
_auto_capture_stats: dict[str, Any] = {
    "enabled": False,
    "messages_captured": 0,
    "last_capture": None,
    "started_at": None,
}


def _has_already(creator: str) -> bool:
    """Whether documents, a clean-up decision or a source are kept under this name. Blocking."""
    if qdrant_client.has_creator(creator):
        return True
    if any(decision.creator == creator for decision in record.load().values()):
        return True  # what was removed can be brought back
    try:
        return any(source.get("creator") == creator for source in load_sources())
    except SourcesUnreadable:
        return False


async def _refuse_personal_creator(creator: str) -> None:
    """The creator names the expert and is shown everywhere. Masked, two people could become one.

    A name that is in use already stays usable: it was not checked when it came in.
    """
    if not scrub_pii(creator)[1]:
        return
    try:
        known = await asyncio.to_thread(_has_already, creator)
    except (BackendUnavailable, RecordUnavailable) as exc:
        raise HTTPException(status_code=503, detail=f"Nothing was stored: {exc}")
    if not known:
        raise HTTPException(status_code=422, detail=(
            "Nothing was stored: the creator name looks like personal data. Use a name "
            "without an email address, a phone number or another number like that."))


# --- Request models ---

class BlogScrapeRequest(BaseModel):
    url: str
    name: str
    creator: str
    strategy: str = "auto"
    max_articles: int = Field(50, ge=1)


class AddSourceRequest(BaseModel):
    url: str
    name: str
    creator: str
    strategy: str = "auto"


class AutoCaptureRequest(BaseModel):
    messages: list[dict]
    # The creator identifies an expert, so an oversize one is refused. A long
    # title or source is shortened on storage rather than losing the capture.
    creator: str = Field("auto-capture", max_length=MAX_NAME_CHARS)
    title: str = ""
    source: str = "auto-capture"


# --- Helpers ---

async def _read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file, refusing one over ``MAX_UPLOAD_MB``."""
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=str(too_large()))
    return content


def _require_stored(chunks: int, ingested: int) -> None:
    """Raise 502 when there was content to store and none of it was stored."""
    if chunks and not ingested:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Nothing was stored: 0 of {chunks} chunks. Check that Triton and "
                "Qdrant are reachable; retrying is safe."
            ),
        )


async def _require_public_url(url: str) -> None:
    """400 for a URL the server must not fetch."""
    try:
        await asyncio.to_thread(check_url, url)
    except BlockedURL as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _require_blog_stored(result: dict, url: str) -> None:
    """Raise 502 unless something was stored or was already there."""
    failed = result.get("failed", 0)
    duplicates = result.get("skipped", 0) - result.get("unfetched", 0)
    if result.get("ingested", 0) or (duplicates and not failed):
        return
    if failed:
        reason = (
            f"{failed} of {result.get('extracted', failed)} extracted articles "
            "failed. Check that Triton and Qdrant are reachable; retrying is safe."
        )
    else:
        reason = (
            f"no article could be fetched from {url} "
            f"({result.get('discovered', 0)} discovered)."
        )
    raise HTTPException(status_code=502, detail=f"Nothing was stored: {reason}")


# --- Document upload ---

@router.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    creator: str = Form("upload", max_length=MAX_NAME_CHARS),
    title: str = Form("", max_length=MAX_NAME_CHARS),
    withdrawn: Optional[bool] = Form(None),
    replace: bool = Form(False),
    restore: bool = Form(False),
):
    """Upload and ingest a document (PDF, DOCX, TXT, HTML, CSV, MD).

    A document carrying NIST's withdrawal notice is marked withdrawn, so search
    and chat prefer current ones. ``withdrawn`` overrides that either way. What was
    decided earlier about the same text stays, and ``note`` in the reply says so.

    With ``replace``, passages of an earlier version (same file name and
    ``creator``) are removed once every new one is stored. Without it they stay,
    and ``older_passages`` counts them: two different files can share a name.

    A text that was removed as outdated is refused, unless ``restore`` is set. That brings a
    hidden one back too.
    """
    await _refuse_personal_creator(creator)
    # Validate extension
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in LOADERS:
        supported = ", ".join(sorted(LOADERS.keys()))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {supported}",
        )

    content = await _read_upload(file)

    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    del content  # an upload can wait for its turn without holding this

    try:
        # Load document
        try:
            executor = _PDF_READER if ext == ".pdf" else None  # None: the shared pool
            doc = await asyncio.get_running_loop().run_in_executor(
                executor, load_document, tmp_path)
        except DocumentTooLarge as exc:
            raise HTTPException(status_code=413, detail=str(exc))
        except UnsupportedDocument as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except ReaderUnavailable as exc:  # the server's fault, not the file's
            raise HTTPException(status_code=503, detail=str(exc))
        doc_text = doc.get("text", "")
        # A loader with no embedded title falls back to the temp file's name.
        embedded = doc.get("title", "")
        if embedded == Path(tmp_path).stem:
            embedded = ""
        # Titles and file names reach the model's context, so mask them too.
        doc_title = scrub_pii(title or embedded or Path(file.filename or "untitled").stem)[0]

        if not doc_text.strip():
            raise HTTPException(status_code=400, detail="Document contains no extractable text")

        # PII scrub
        scrubbed_text, pii_counts = await asyncio.to_thread(scrub_pii, doc_text)

        # Chunk
        chunks = await asyncio.to_thread(chunk_document, scrubbed_text)
        if not chunks:
            raise HTTPException(status_code=400, detail="Document produced no chunks")

        # Ingest
        # The file name, not a title from inside the file: those are often
        # generic ("PowerPoint Presentation") or leave the identifier out.
        # Masked as written, before underscores become spaces: "800-171_2020"
        # is not a phone number, but "800-171 2020" looks like one.
        label = title.strip() or Path(file.filename or "").stem
        source = scrub_pii(file.filename or "upload")[0]
        if replace and source != file.filename:
            raise HTTPException(status_code=400, detail=(
                f"Nothing was stored: part of the file name looks like personal data, so it "
                f"is kept as {source!r}, a name other files can share. Rename the file to use replace."
            ))
        missing: set[str] = set()
        older: Optional[set[str]] = None
        async with changing(creator, source):
            try:
                missing, older = await compare_stored(chunks, creator, source, "document")
            except BackendUnavailable:
                if replace:
                    raise HTTPException(status_code=503, detail=(
                        "Nothing was stored: the earlier version could not be looked up. "
                        "Check that Qdrant is reachable; retrying is safe."
                    ))
            try:
                decision, note, decided = await asyncio.to_thread(
                    loading.for_upload, creator, source, doc_title, chunks, missing,
                    withdrawn=withdrawn, restore=restore)
                marks = await asyncio.to_thread(library.marks_for, decision)
            except loading.Removed as exc:
                raise HTTPException(status_code=409, detail=str(exc))
            except (BackendUnavailable, RecordUnavailable) as exc:
                raise HTTPException(status_code=503, detail=f"Nothing was stored. {exc}")
            ingested = await ingest_chunks(
                chunks=chunks,
                creator=creator,
                title=doc_title,
                source=source,
                source_type="document",
                label=scrub_pii(label)[0].replace("_", " "),
                marks=marks,
            )
            _require_stored(len(chunks), ingested)
            if decided:
                try:
                    await asyncio.to_thread(record.put, decision)
                except RecordUnavailable as exc:
                    raise HTTPException(status_code=503, detail=(
                        f"The document was stored, but not what you said about it. {exc} "
                        f"Upload it again in the same way to finish."
                    ))

            replaced = 0
            if replace and older and ingested == len(chunks):
                try:
                    await asyncio.to_thread(qdrant_client.delete_points, older)
                except BackendUnavailable:
                    raise HTTPException(status_code=503, detail=(
                        "The new version was stored, but the earlier one could not be "
                        "removed. Upload it again with replace to finish."
                    ))
                replaced, older = len(older), set()
            # What an earlier upload stored, and this one did not, can have other marks. Asked every
            # time, because the last upload of this text may have failed here.
            partly_kept = ingested < len(chunks) and older is not None and len(missing) < len(chunks)
            if partly_kept or older or (marks or decided) and older is None:  # it could not be looked up
                try:
                    await asyncio.to_thread(library.mark_the_rest, creator, source, marks)
                except BackendUnavailable:
                    raise HTTPException(status_code=503, detail=(
                        "The document was stored, but passages from an earlier upload could not "
                        "be marked like it. Upload it again to finish."
                    ))

        from forge.api.routes.events import publish_event
        publish_event("ingest_complete", {
            "type": "document",
            "filename": file.filename,
            "chunks": len(chunks),
            "ingested": ingested,
        })

        return {
            "filename": file.filename,
            "title": doc_title,
            "creator": creator,
            "source": source,
            "state": decision.state,
            "withdrawn": decision.state != "current",
            "note": note,
            "chunks": len(chunks),
            "ingested": ingested,
            "failed": len(chunks) - ingested,
            "replaced": replaced,
            "older_passages": None if older is None else len(older),
            "pii_scrubbed": pii_counts,
            "metadata": doc.get("metadata", {}),
        }
    finally:
        os.unlink(tmp_path)


@router.delete("/documents")
async def delete_document(
    creator: str = Query(min_length=1, max_length=MAX_NAME_CHARS),
    source: str = Query(min_length=1, max_length=MAX_SOURCE_CHARS),
):
    """Remove every passage stored under *creator* and *source*.

    ``source`` is what search results and the upload response show: a file name,
    or the address of a scraped article.
    """
    try:
        async with changing(creator, source):
            ids = await asyncio.to_thread(qdrant_client.stored_ids, creator, source)
            if not ids:
                raise HTTPException(
                    status_code=404, detail="Nothing is stored under this creator and source")
            await asyncio.to_thread(qdrant_client.delete_points, ids)
    except BackendUnavailable:
        raise HTTPException(status_code=503, detail=(
            "The document could not be removed. Check that Qdrant is reachable; "
            "retrying is safe."
        ))
    return {"creator": creator, "source": source, "deleted": len(ids)}


# --- Blog scraping ---

@router.post("/blog")
async def trigger_blog_scrape(req: BlogScrapeRequest):
    """Trigger a blog scrape for the given URL."""
    await _refuse_personal_creator(req.creator)
    await _require_public_url(req.url)
    source = {
        "url": req.url,
        "name": req.name,
        "creator": req.creator,
        "strategy": req.strategy,
    }
    try:
        result = await scrape_blog(source, max_articles=req.max_articles)
    except RecordUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    _require_blog_stored(result, req.url)

    from forge.api.routes.events import publish_event
    publish_event("ingest_complete", {
        "type": "blog",
        "source": req.name,
        "discovered": result.get("discovered", 0),
        "ingested": result.get("ingested", 0),
    })

    return result


# --- Source management ---

@router.get("/sources")
async def list_sources():
    """List all configured blog/content sources."""
    try:
        sources = load_sources()
    except SourcesUnreadable as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"sources": sources, "count": len(sources)}


@router.post("/sources")
async def create_source(req: AddSourceRequest):
    """Add a new blog/content source."""
    await _refuse_personal_creator(req.creator)
    await _require_public_url(req.url)
    try:
        entry = add_source(
            url=req.url,
            name=req.name,
            creator=req.creator,
            strategy=req.strategy,
        )
    except SourcesUnreadable as exc:
        raise HTTPException(
            status_code=500, detail=f"{exc}. Repair or remove it in the data folder first.")
    return {"source": entry, "message": "Source added successfully"}


# --- Conversation upload ---

@router.post("/conversations")
async def upload_conversation(
    file: UploadFile = File(...),
    creator: str = Form("conversation", max_length=MAX_NAME_CHARS),
    title: str = Form("", max_length=MAX_NAME_CHARS),
    fmt: Optional[str] = Form(None),
):
    """Upload and mine a conversation file (Claude, ChatGPT, Slack, JSONL, MD)."""
    await _refuse_personal_creator(creator)
    content = await _read_upload(file)
    text = content.decode("utf-8-sig", errors="replace")

    if not text.strip():
        raise HTTPException(status_code=400, detail="File is empty")

    result = await mine_conversation(
        text=text,
        creator=creator,
        title=scrub_pii(title or file.filename or "conversation")[0],
        source=scrub_pii(file.filename or "upload")[0],
        fmt=fmt,
    )
    chunk_count = result.get("chunks", 0)
    if not chunk_count:
        raise HTTPException(status_code=400, detail="No messages could be parsed from the file")
    _require_stored(chunk_count, result.get("ingested", 0))
    result["failed"] = chunk_count - result.get("ingested", 0)

    from forge.api.routes.events import publish_event
    publish_event("ingest_complete", {
        "type": "conversation",
        "filename": file.filename,
        "messages": result.get("messages", 0),
        "ingested": result.get("ingested", 0),
    })

    return result


# --- Auto-capture ---

@router.post("/auto-capture")
async def auto_capture(req: AutoCaptureRequest):
    """Zero-config hook endpoint for capturing conversation messages.

    Accepts a list of messages and ingests them into the knowledge base.
    """
    global _auto_capture_stats
    await _refuse_personal_creator(req.creator)

    if not req.messages:
        return {"captured": 0, "message": "No messages to capture"}

    # Build text from messages
    text_parts = []
    for msg in req.messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if content:
            text_parts.append(f"{role}: {content}")

    combined_text = "\n\n".join(text_parts)
    # The title and source are searched for personal data too, so they count.
    size = len(combined_text) + len(req.title) + len(req.source)
    if size > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=str(too_large()))

    # PII scrub
    scrubbed, pii_counts = await asyncio.to_thread(scrub_pii, combined_text)

    # Chunk and ingest
    chunks = chunk_text(scrubbed)
    ingested = 0
    if chunks:
        ingested = await ingest_chunks(
            chunks=chunks,
            creator=req.creator,
            title=scrub_pii(req.title or "Auto-captured conversation")[0],
            source=scrub_pii(req.source)[0],
            source_type="auto-capture",
        )
    _require_stored(len(chunks), ingested)

    _auto_capture_stats["messages_captured"] += len(req.messages)
    _auto_capture_stats["last_capture"] = datetime.now().isoformat()
    if not _auto_capture_stats["started_at"]:
        _auto_capture_stats["started_at"] = datetime.now().isoformat()
    _auto_capture_stats["enabled"] = True

    return {
        "captured": len(req.messages),
        "chunks": len(chunks),
        "ingested": ingested,
        "failed": len(chunks) - ingested,
        "pii_scrubbed": pii_counts,
    }


@router.get("/auto-capture/status")
async def auto_capture_status():
    """Get the current status of the auto-capture system."""
    return _auto_capture_stats
