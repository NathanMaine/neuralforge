"""Tests for forge.api.routes.ingest -- upload, scrape, auto-capture."""
import gc
import inspect
import io
import threading
import zipfile
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient


@pytest.fixture
def mock_engine():
    engine = MagicMock()
    engine.load = MagicMock()
    engine.node_count.return_value = 0
    engine.edge_count.return_value = 0
    engine.store = MagicMock()
    engine.store.save = MagicMock()
    engine.store.get_stats.return_value = MagicMock(
        total_nodes=0, total_edges=0, active_edges=0, expired_edges=0,
        node_type_counts={}, edge_type_counts={},
    )
    return engine


@pytest.fixture
def client(mock_engine):
    with patch("forge.api.main.GraphStore"), \
         patch("forge.api.main.GraphEngine", return_value=mock_engine), \
         patch("forge.api.main.bootstrap_graph", return_value={"skipped": True}), \
         patch("forge.api.main.GuardrailsEngine"), \
         patch("forge.api.main.start_scheduler"), \
         patch("forge.api.main.stop_scheduler"):
        from forge.api.main import app
        import forge.api.main as m
        with TestClient(app) as c:
            m.graph_engine = mock_engine
            yield c


class TestDocumentUpload:
    def test_upload_txt(self, client):
        with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock, return_value=3):
            resp = client.post(
                "/api/ingest/documents",
                files={"file": ("test.txt", b"This is a test document with enough text for chunking. " * 20, "text/plain")},
                data={"creator": "tester", "title": "Test Doc"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["creator"] == "tester"
        assert data["ingested"] == 3

    def test_upload_unsupported_format(self, client):
        resp = client.post(
            "/api/ingest/documents",
            files={"file": ("test.xyz", b"data", "application/octet-stream")},
            data={"creator": "tester"},
        )
        assert resp.status_code == 400

    def test_upload_empty_document(self, client):
        resp = client.post(
            "/api/ingest/documents",
            files={"file": ("test.txt", b"", "text/plain")},
            data={"creator": "tester"},
        )
        assert resp.status_code == 400

    def test_upload_md(self, client):
        content = b"# Test\n\nThis is markdown content with enough text. " * 20
        with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock, return_value=2):
            resp = client.post(
                "/api/ingest/documents",
                files={"file": ("doc.md", content, "text/markdown")},
                data={"creator": "md-tester"},
            )
        assert resp.status_code == 200

    def test_upload_pii_scrubbing(self, client):
        content = b"Call me at 555-123-4567 or email test@example.com. " * 20
        with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock, return_value=1):
            resp = client.post(
                "/api/ingest/documents",
                files={"file": ("pii.txt", content, "text/plain")},
                data={"creator": "tester"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert "pii_scrubbed" in data


class TestBlogScraping:
    def test_trigger_scrape(self, client):
        with patch("forge.api.routes.ingest.scrape_blog", new_callable=AsyncMock, return_value={
            "source": "Test Blog", "discovered": 10, "extracted": 5, "ingested": 15, "skipped": 5,
        }):
            resp = client.post("/api/ingest/blog", json={
                "url": "https://example.com/blog",
                "name": "Test Blog",
                "creator": "blogger",
            })
        assert resp.status_code == 200
        assert resp.json()["discovered"] == 10


class TestSourceManagement:
    def test_list_sources(self, client):
        with patch("forge.api.routes.ingest.load_sources", return_value=[]):
            resp = client.get("/api/ingest/sources")
        assert resp.status_code == 200
        assert resp.json()["count"] == 0

    def test_add_source(self, client):
        with patch("forge.api.routes.ingest.add_source", return_value={
            "url": "https://example.com", "name": "Example", "creator": "test",
        }):
            resp = client.post("/api/ingest/sources", json={
                "url": "https://example.com",
                "name": "Example",
                "creator": "test",
            })
        assert resp.status_code == 200
        assert "source" in resp.json()


class TestConversationUpload:
    def test_upload_conversation(self, client):
        text = "Human: What is ML?\nAssistant: Machine learning is a branch of AI."
        with patch("forge.api.routes.ingest.mine_conversation", new_callable=AsyncMock, return_value={
            "format": "claude", "messages": 2, "chunks": 1, "ingested": 1,
            "entities": {}, "edges": 0, "classifications": {"factual": 1},
        }):
            resp = client.post(
                "/api/ingest/conversations",
                files={"file": ("chat.txt", text.encode(), "text/plain")},
                data={"creator": "conv-tester"},
            )
        assert resp.status_code == 200
        assert resp.json()["messages"] == 2

    def test_upload_empty_conversation(self, client):
        resp = client.post(
            "/api/ingest/conversations",
            files={"file": ("empty.txt", b"", "text/plain")},
            data={"creator": "tester"},
        )
        assert resp.status_code == 400


class TestAutoCapture:
    def test_auto_capture(self, client):
        with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock, return_value=2):
            resp = client.post("/api/ingest/auto-capture", json={
                "messages": [
                    {"role": "user", "content": "What is deep learning? " * 20},
                    {"role": "assistant", "content": "Deep learning is a subset of ML. " * 20},
                ],
                "creator": "auto",
            })
        assert resp.status_code == 200
        data = resp.json()
        assert data["captured"] == 2

    def test_auto_capture_empty(self, client):
        resp = client.post("/api/ingest/auto-capture", json={
            "messages": [],
        })
        assert resp.status_code == 200
        assert resp.json()["captured"] == 0

    def test_auto_capture_status(self, client):
        resp = client.get("/api/ingest/auto-capture/status")
        assert resp.status_code == 200
        assert "messages_captured" in resp.json()

    def test_auto_capture_pii(self, client):
        with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock, return_value=1):
            resp = client.post("/api/ingest/auto-capture", json={
                "messages": [
                    {"role": "user", "content": "My SSN is 123-45-6789 and email is test@test.com. " * 20},
                ],
            })
        assert resp.status_code == 200
        assert "pii_scrubbed" in resp.json()


@pytest.mark.parametrize("name, content", [
    ("big.txt", b"a " * (600 * 1024)),
    ("bomb.docx", None),
])
def test_an_upload_over_the_limit_is_refused(client, monkeypatch, name, content):
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1, raising=False)
    if content is None:  # small on the wire, 2 MB once unpacked
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("word/document.xml",
                             "<w:p><w:r><w:t>" + "a" * 2 * 1024 * 1024 + "</w:t></w:r></w:p>")
        content = buffer.getvalue()

    with patch("forge.api.routes.ingest.ingest_chunks",
               new_callable=AsyncMock, return_value=1) as stored:
        response = client.post("/api/ingest/documents", files={"file": (name, content)})

    assert response.status_code == 413
    assert "MAX_UPLOAD_MB" in response.json()["detail"]
    stored.assert_not_called()


@pytest.mark.parametrize("field", ["creator", "title"])
def test_an_upload_with_an_oversized_name_field_is_refused(client, field):
    with patch("forge.api.routes.ingest.ingest_chunks",
               new_callable=AsyncMock, return_value=1) as stored:
        response = client.post("/api/ingest/documents",
                               files={"file": ("a.txt", b"Some text to store.")},
                               data={field: "x" * 301})

    assert response.status_code == 422
    stored.assert_not_called()


def test_a_docx_with_an_unbounded_compression_method_gets_a_400(client):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_BZIP2) as archive:
        archive.writestr("word/document.xml", "<w:p><w:r><w:t>hi</w:t></w:r></w:p>")

    response = client.post("/api/ingest/documents",
                           files={"file": ("b.docx", buffer.getvalue())})

    assert response.status_code == 400
    assert "compression" in response.json()["detail"]


def test_a_conversation_over_the_limit_is_refused(client, monkeypatch):
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1)
    with patch("forge.api.routes.ingest.mine_conversation", new_callable=AsyncMock) as mined:
        response = client.post("/api/ingest/conversations",
                               files={"file": ("c.md", b"Human: hi\n" * 150_000)})

    assert response.status_code == 413
    assert "MAX_UPLOAD_MB" in response.json()["detail"]
    mined.assert_not_called()


@pytest.mark.parametrize("field", ["creator", "title"])
def test_a_conversation_with_an_oversized_name_field_is_refused(client, field):
    with patch("forge.api.routes.ingest.mine_conversation", new_callable=AsyncMock) as mined:
        response = client.post("/api/ingest/conversations",
                               files={"file": ("c.md", b"Human: hi")},
                               data={field: "x" * 301})

    assert response.status_code == 422
    mined.assert_not_called()


def test_an_auto_capture_over_the_limit_is_refused(client, monkeypatch):
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1)
    message = {"role": "user", "content": "word " * 300_000}
    with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock) as stored:
        response = client.post("/api/ingest/auto-capture", json={"messages": [message]})

    assert response.status_code == 413
    stored.assert_not_called()


def test_an_auto_capture_with_an_oversized_creator_is_refused(client):
    body = {"messages": [{"role": "user", "content": "hi"}], "creator": "x" * 301}
    with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock) as stored:
        response = client.post("/api/ingest/auto-capture", json=body)

    assert response.status_code == 422
    stored.assert_not_called()


@pytest.mark.parametrize("field, size", [("title", 301), ("source", 2001)])
def test_a_long_title_or_source_does_not_lose_an_auto_capture(client, field, size):
    # A hook cannot retry by hand; ingest_chunks shortens these when storing.
    body = {"messages": [{"role": "user", "content": "hi"}], field: "x" * size}
    with patch("forge.api.routes.ingest.ingest_chunks",
               new_callable=AsyncMock, return_value=1) as stored:
        response = client.post("/api/ingest/auto-capture", json=body)

    assert response.status_code == 200
    stored.assert_called_once()


@pytest.mark.parametrize("field", ["title", "source"])
def test_a_huge_auto_capture_name_counts_toward_the_limit(client, monkeypatch, field):
    # Both are searched for personal data before they are shortened.
    monkeypatch.setattr("forge.config.MAX_UPLOAD_MB", 1)
    body = {"messages": [{"role": "user", "content": "hi"}], field: "x" * 1_100_000}
    with patch("forge.api.routes.ingest.ingest_chunks",
               new_callable=AsyncMock, return_value=1) as stored:
        response = client.post("/api/ingest/auto-capture", json=body)

    assert response.status_code == 413
    stored.assert_not_called()


def test_a_damaged_pdf_is_a_400_with_the_reason(client):
    response = client.post("/api/ingest/documents",
                           files={"file": ("broken.pdf", b"%PDF-1.7 nothing useful")})

    assert response.status_code == 400
    assert "Could not read this PDF" in response.json()["detail"]


def test_pdfs_queue_for_their_own_thread_not_the_shared_pool(client):
    # Search and chat use the shared pool; slow PDFs must not fill it.
    seen = []

    def load(path):
        seen.append(threading.current_thread().name)
        return {"text": "Body text for the upload.", "title": "t", "metadata": {}}

    with patch("forge.api.routes.ingest.load_document", load), \
         patch("forge.api.routes.ingest.ingest_chunks",
               new_callable=AsyncMock, return_value=1):
        response = client.post("/api/ingest/documents",
                               files={"file": ("a.pdf", b"%PDF-1.7")})

    assert response.status_code == 200
    assert seen[0].startswith("pdf-reader")


def test_a_pdf_reader_that_cannot_start_gets_a_503(client):
    from forge.ingest.document_loader import ReaderUnavailable

    with patch("forge.api.routes.ingest.load_document",
               side_effect=ReaderUnavailable("The PDF reader could not start.")):
        response = client.post("/api/ingest/documents",
                               files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")})

    assert response.status_code == 503
    assert response.json()["detail"] == "The PDF reader could not start."


def test_a_waiting_upload_does_not_keep_its_bytes(client):
    from forge.ingest.document_loader import UnsupportedDocument

    size, held = 3_000_000, []

    def fake_load(path):
        uploads = [o for o in gc.get_objects()
                   if inspect.iscoroutine(o) and o.cr_code.co_name == "upload_document"]
        held.extend(isinstance(value, bytes) and len(value) == size
                    for upload in uploads for value in upload.cr_frame.f_locals.values())
        raise UnsupportedDocument("stop")

    with patch("forge.api.routes.ingest.load_document", side_effect=fake_load):
        client.post("/api/ingest/documents",
                    files={"file": ("a.pdf", b"x" * size, "application/pdf")})

    assert held, "the upload was not seen waiting"
    assert not any(held)


@pytest.fixture
def sources_of_its_own(monkeypatch, tmp_path):
    """The source list in a folder of the test, so that a source it adds is not left behind."""
    from forge.ingest import blog_scraper

    monkeypatch.setattr(blog_scraper, "_SOURCES_PATH", tmp_path / "sources.json")
    monkeypatch.setattr(blog_scraper, "_OLD_SOURCES_PATH", tmp_path / "old_sources.json")


@pytest.mark.parametrize(("path", "sent"), [
    ("/api/ingest/documents", {"files": {"file": ("a.txt", b"Some text to store.", "text/plain")},
                               "data": {"creator": "jane@example.com"}}),
    ("/api/ingest/conversations", {"files": {"file": ("a.txt", b"user: hello there", "text/plain")},
                                   "data": {"creator": "call 555-867-5309"}}),
    ("/api/ingest/auto-capture", {"json": {"messages": [{"role": "user", "content": "hi"}],
                                           "creator": "jane@example.com"}}),
    ("/api/ingest/blog", {"json": {"url": "https://example.com", "name": "n", "creator": "jane@example.com"}}),
    ("/api/ingest/sources", {"json": {"url": "https://example.com", "name": "n", "creator": "jane@example.com"}}),
], ids=["upload", "conversation", "auto-capture", "blog", "source"])
def test_a_creator_name_that_looks_like_personal_data_is_refused(api, sources_of_its_own, path, sent):
    """It names the expert and is shown everywhere, so it is refused rather than rewritten into another."""
    resp = api.post(path, **sent)
    assert resp.status_code == 422, resp.text
    assert "personal data" in resp.text and "example.com" not in resp.json()["detail"].__str__()


def test_a_creator_the_library_already_has_keeps_working(api):
    """A library filled before names were checked can still be added to under them."""
    from forge.api.routes import ingest as routes

    def send(creator, text):
        return api.post("/api/ingest/documents", data={"creator": creator},
                        files={"file": ("a.txt", text, "text/plain")})

    with patch.object(routes, "_refuse_personal_creator", AsyncMock()):
        assert send("team@example.com", b"The first text to store.").status_code == 200
    assert send("team@example.com", b"A later text to store.").status_code == 200
    assert send("other@example.com", b"A later text to store.").status_code == 422


def test_a_creator_of_a_configured_source_keeps_working(api, sources_of_its_own):
    from forge.ingest import blog_scraper

    blog_scraper.add_source("https://example.com", "n", "team@example.com", "auto")
    sent = {"url": "https://example.com/other", "name": "other", "creator": "team@example.com"}
    assert api.post("/api/ingest/sources", json=sent).status_code == 200


def test_an_outage_is_not_reported_as_a_bad_creator_name(api, sources_of_its_own):
    from forge.core import qdrant_client
    from forge.core.errors import BackendUnavailable

    with patch.object(qdrant_client, "has_creator", side_effect=BackendUnavailable("vector database")):
        resp = api.post("/api/ingest/documents", data={"creator": "team@example.com"},
                        files={"file": ("a.txt", b"Some text to store.", "text/plain")})
    assert resp.status_code == 503, resp.text


def test_a_creator_the_cleanup_has_removed_can_bring_documents_back(api, sources_of_its_own):
    from tests.cleanup_api import decided

    decided(creator="team@example.com")
    resp = api.post("/api/ingest/documents", data={"creator": "team@example.com", "restore": "true"},
                    files={"file": ("old.txt", b"Some text to store.", "text/plain")})
    assert resp.status_code == 200, resp.text
