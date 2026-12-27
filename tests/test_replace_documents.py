"""A changed document can replace its older passages, and a document can be removed."""
import asyncio
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from forge.ingest import blog_scraper


class _Store:
    """Stands in for Qdrant's points: upsert, scroll and delete."""

    def __init__(self):
        self.points = {}
        self.refuse = set()  # operations that answer 500

    def _answer(self, status, result=None):
        return httpx.Response(status, json={"result": result},
                              request=httpx.Request("POST", "http://qdrant.test"))

    def put(self, path, json=None, **kwargs):
        if "upsert" in self.refuse:
            return self._answer(500)
        for point in json["points"]:
            self.points[point["id"]] = point["payload"]
        return self._answer(200, {})

    def post(self, path, json=None, **kwargs):
        operation = path.rsplit("/", 1)[-1]
        if operation in self.refuse:
            return self._answer(500)
        if operation == "delete":
            for point_id in json["points"]:
                self.points.pop(point_id, None)
            return self._answer(200, {})
        assert operation == "scroll"
        wanted = {m["key"]: m["match"].get("any") or [m["match"]["value"]] for m in json["filter"]["must"]}
        ids = sorted(i for i, p in self.points.items()
                     if all(p.get(k) in values for k, values in wanted.items()))
        start = ids.index(json["offset"]) if "offset" in json else 0
        page, rest = ids[start:start + json["limit"]], ids[start + json["limit"]:]
        found = [{"id": i, "payload": self.points[i]} if json.get("with_payload") else {"id": i} for i in page]
        return self._answer(200, {"points": found, "next_page_offset": rest[0] if rest else None})

    def texts(self, source=None):
        return sorted(p["text"] for p in self.points.values()
                      if source is None or p["source"] == source)


@pytest.fixture
def store():
    store = _Store()

    async def embed(texts):
        return [[0.1] * 768 for _ in texts]

    with patch("forge.core.qdrant_client._post", side_effect=store.post), \
         patch("forge.core.qdrant_client._put", side_effect=store.put), \
         patch("forge.core.embeddings.get_embeddings_batch", side_effect=embed), \
         patch("forge.ingest.upserter._register_expert"):
        yield store


@pytest.fixture
def client():
    with patch("forge.api.main.GraphStore"), \
         patch("forge.api.main.GraphEngine"), \
         patch("forge.api.main.bootstrap_graph", return_value={"skipped": True}), \
         patch("forge.api.main.GuardrailsEngine", return_value=MagicMock(enabled=False)), \
         patch("forge.api.main.start_scheduler"), \
         patch("forge.api.main.stop_scheduler"):
        import forge.api.main as main

        with TestClient(main.app) as test_client:
            yield test_client


def _upload(client, text, name="policy.txt", creator="HR", **fields):
    return client.post("/api/ingest/documents", files={"file": (name, text.encode())},
                       data={"creator": creator, **fields})


OLD = "Passwords expire every 90 days."
NEW = "Passwords do not expire."


class TestUploadingAChangedDocument:
    def test_says_how_many_older_passages_are_still_there(self, client, store):
        assert _upload(client, OLD).json()["older_passages"] == 0
        answer = _upload(client, NEW).json()
        assert (answer["older_passages"], answer["replaced"]) == (1, 0)
        assert store.texts() == sorted([OLD, NEW])

    def test_replace_removes_them(self, client, store):
        _upload(client, OLD)
        answer = _upload(client, NEW, replace="true").json()
        assert (answer["older_passages"], answer["replaced"]) == (0, 1)
        assert store.texts() == [NEW]

    def test_replace_leaves_other_documents_and_creators_alone(self, client, store):
        _upload(client, OLD)
        _upload(client, "Another file.", name="other.txt")
        _upload(client, "Another team.", creator="Legal")
        _upload(client, NEW, replace="true")
        assert store.texts() == sorted(["Another file.", "Another team.", NEW])

    def test_replacing_a_document_with_itself_removes_nothing(self, client, store):
        _upload(client, OLD)
        assert _upload(client, OLD, replace="true").json()["replaced"] == 0
        assert store.texts() == [OLD]

    def test_a_long_document_is_replaced_whole(self, client, store):
        long_text = "\n\n".join(f"Rule {n}. " + "word " * 90 for n in range(1300))
        first = _upload(client, long_text).json()
        assert first["chunks"] > 1000  # more than one page of ids
        assert _upload(client, NEW, replace="true").json()["replaced"] == first["chunks"]
        assert store.texts() == [NEW]

    def test_nothing_is_removed_when_the_new_version_was_not_stored(self, client, store):
        _upload(client, OLD)
        store.refuse = {"upsert"}
        assert _upload(client, NEW, replace="true").status_code == 502
        assert store.texts() == [OLD]

    def test_nothing_is_removed_when_part_of_the_new_version_is_missing(self, client, store):
        _upload(client, OLD)

        async def one_missing(texts):
            return [None] + [[0.1] * 768 for _ in texts[1:]]

        with patch("forge.core.embeddings.get_embeddings_batch", side_effect=one_missing):
            answer = _upload(client, "\n\n".join(["word " * 90] * 3), replace="true").json()
        assert (answer["failed"], answer["replaced"], answer["older_passages"]) == (1, 0, 1)
        assert OLD in store.texts()

    def test_replace_stores_nothing_when_the_old_version_cannot_be_looked_up(self, client, store):
        _upload(client, OLD)
        store.refuse = {"scroll"}
        assert _upload(client, NEW, replace="true").status_code == 503
        assert store.texts() == [OLD]

    def test_a_plain_upload_still_works_when_it_cannot_be_looked_up(self, client, store):
        store.refuse = {"scroll"}
        answer = _upload(client, NEW)
        assert answer.status_code == 200
        assert answer.json()["older_passages"] is None

    def test_a_failed_removal_is_reported(self, client, store):
        _upload(client, OLD)
        store.refuse = {"delete"}
        assert _upload(client, NEW, replace="true").status_code == 503
        assert store.texts() == sorted([OLD, NEW])


    @pytest.mark.parametrize("name", ["Invoice 1000000002.txt", "NIST 800-171 2024.txt"])
    def test_replace_is_refused_when_masking_gives_two_files_one_name(self, client, store, name):
        _upload(client, OLD, name=name.replace("2.txt", "1.txt").replace("2024", "2020"))
        answer = _upload(client, NEW, name=name, replace="true")
        assert answer.status_code == 400
        assert "[REDACTED]" in answer.json()["detail"] and "2.txt" not in answer.json()["detail"]
        assert store.texts() == [OLD]
        assert _upload(client, NEW, name=name).status_code == 200  # without replace it is fine

    def test_a_conversation_with_the_same_name_is_left_alone(self, client, store):
        client.post("/api/ingest/conversations", files={"file": ("policy.txt", b"Notes on it.")},
                    data={"creator": "HR"})
        _upload(client, OLD)
        assert _upload(client, NEW, replace="true").json()["replaced"] == 1
        assert store.texts() == sorted(["Notes on it.", NEW])

    def test_text_with_half_characters_does_not_replace_itself(self, client, store):
        broken = {"text": "Half \ud83d character.", "title": "", "metadata": {}}
        with patch("forge.api.routes.ingest.load_document", return_value=broken):
            _upload(client, "x")
            answer = _upload(client, "x", replace="true").json()
        assert answer["replaced"] == 0 and len(store.points) == 1

    @pytest.mark.asyncio
    async def test_an_edit_and_its_undo_at_the_same_time_leave_the_last_one(self, store):
        import io

        from fastapi import UploadFile

        from forge.api.routes.ingest import upload_document

        async def upload(text):
            return await upload_document(
                file=UploadFile(io.BytesIO(text.encode()), filename="policy.txt"),
                creator="HR", title="", withdrawn=None, replace=True, restore=False)

        await upload(OLD)
        delete, held = store.post, threading.Event()

        def slow_first_delete(path, **kwargs):
            if path.endswith("/delete") and not held.is_set():
                held.set()
                time.sleep(0.3)
            return delete(path, **kwargs)

        with patch("forge.core.qdrant_client._post", side_effect=slow_first_delete):
            edit = asyncio.create_task(upload(NEW))
            await asyncio.to_thread(held.wait, 5)
            await asyncio.gather(edit, asyncio.create_task(upload(OLD)))
        assert store.texts() == [OLD]


class TestRemovingADocument:
    def test_removes_only_that_document(self, client, store):
        source = _upload(client, OLD).json()["source"]
        _upload(client, NEW, name="other.txt")
        answer = client.delete("/api/ingest/documents",
                               params={"creator": "HR", "source": source})
        assert (answer.status_code, answer.json()["deleted"]) == (200, 1)
        assert store.texts() == [NEW]

    def test_404_when_there_is_no_such_document(self, client, store):
        _upload(client, OLD)
        answer = client.delete("/api/ingest/documents",
                               params={"creator": "Legal", "source": "policy.txt"})
        assert answer.status_code == 404
        assert store.texts() == [OLD]

    @pytest.mark.parametrize("params", [
        {}, {"creator": "HR"}, {"source": "policy.txt"}, {"creator": "", "source": "policy.txt"},
        {"creator": "HR", "source": ""},
    ])
    def test_needs_both_the_creator_and_the_source(self, client, store, params):
        _upload(client, OLD)
        assert client.delete("/api/ingest/documents", params=params).status_code == 422
        assert store.texts() == [OLD]

    def test_503_when_the_database_is_down(self, client, store):
        _upload(client, OLD)
        store.refuse = {"scroll"}
        answer = client.delete("/api/ingest/documents",
                               params={"creator": "HR", "source": "policy.txt"})
        assert answer.status_code == 503


@pytest.fixture
def blog(monkeypatch, tmp_path):
    """A blog whose pages the test can edit."""
    pages = {}
    monkeypatch.setattr(blog_scraper, "SCRAPE_REQUEST_DELAY", 0)
    monkeypatch.setattr(blog_scraper, "_PROGRESS_PATH", tmp_path / "progress.json")
    monkeypatch.setattr(blog_scraper, "_seen_hashes", {})
    monkeypatch.setattr(blog_scraper, "discover_articles", lambda url, strategy: list(pages))
    monkeypatch.setattr(
        blog_scraper, "extract_article",
        lambda url: {"url": url, "title": url, "text": pages[url]} if pages[url] else None)
    return pages


class _Stopped(BaseException):
    """What cancelling a run looks like from inside it: not an Exception."""


SOURCE = {"url": "https://blog.test", "name": "Blog", "creator": "Ada"}


@pytest.mark.asyncio
class TestScrapingAChangedArticle:
    async def test_the_new_text_replaces_the_old(self, store, blog):
        blog["https://blog.test/a"] = OLD
        await blog_scraper.scrape_blog(SOURCE)
        blog["https://blog.test/a"] = NEW
        await blog_scraper.scrape_blog(SOURCE)
        assert store.texts() == [NEW]

    async def test_an_unchanged_article_is_skipped_after_a_restart(self, store, blog):
        blog["https://blog.test/a"] = OLD
        await blog_scraper.scrape_blog(SOURCE)
        blog_scraper._seen_hashes.clear()
        with patch("forge.ingest.blog_scraper.ingest_chunks", new_callable=AsyncMock) as ingest:
            result = await blog_scraper.scrape_blog(SOURCE)
        ingest.assert_not_called()
        assert (result["skipped"], result["ingested"]) == (1, 0)

    async def test_an_article_missing_from_the_database_is_stored_again(self, store, blog):
        blog["https://blog.test/a"] = OLD
        await blog_scraper.scrape_blog(SOURCE)
        store.points.clear()
        await blog_scraper.scrape_blog(SOURCE)
        assert store.texts() == [OLD]

    async def test_scraping_again_under_another_creator_stores_it(self, store, blog):
        blog["https://blog.test/a"] = OLD
        await blog_scraper.scrape_blog(SOURCE)
        blog["https://blog.test/b"] = blog.pop("https://blog.test/a")  # and at a new address
        result = await blog_scraper.scrape_blog({**SOURCE, "creator": "Ada Lovelace"})
        assert result["ingested"] == 1

    async def test_the_same_article_at_two_addresses_is_stored_once(self, store, blog):
        blog["https://blog.test/a"] = OLD
        blog["https://blog.test/a?ref=feed"] = OLD
        result = await blog_scraper.scrape_blog(SOURCE)
        assert (result["ingested"], result["skipped"]) == (1, 1)

    async def test_a_second_address_takes_over_when_the_first_one_changes(self, store, blog):
        blog["https://blog.test/current"] = OLD
        blog["https://blog.test/issue-12"] = OLD
        await blog_scraper.scrape_blog(SOURCE)
        blog["https://blog.test/current"] = NEW
        for _ in range(2):
            await blog_scraper.scrape_blog(SOURCE)
        assert store.texts() == sorted([OLD, NEW])

    async def test_the_summary_says_how_many_passages_were_replaced(self, store, blog):
        blog["https://blog.test/a"] = OLD
        assert (await blog_scraper.scrape_blog(SOURCE))["replaced"] == 0
        blog["https://blog.test/a"] = "We are down for maintenance."
        assert (await blog_scraper.scrape_blog(SOURCE))["replaced"] == 1

    async def test_a_document_named_like_the_address_is_left_alone(self, store, blog):
        from forge.ingest.upserter import ingest_chunks

        await ingest_chunks([OLD], "Ada", "t", "https://blog.test/a", source_type="document")
        blog["https://blog.test/a"] = NEW
        await blog_scraper.scrape_blog(SOURCE)
        assert store.texts() == sorted([OLD, NEW])

    async def test_an_article_counts_as_failed_when_the_database_is_down(self, store, blog):
        blog["https://blog.test/a"] = OLD
        store.refuse = {"scroll"}
        result = await blog_scraper.scrape_blog(SOURCE)
        assert (result["extracted"], result["failed"], result["ingested"]) == (1, 1, 0)


@pytest.mark.asyncio
class TestLongBlogs:
    async def test_each_run_goes_on_where_the_last_one_stopped(self, store, blog):
        blog.update({f"https://blog.test/{n}": f"Article number {n}." for n in range(120)})
        for _ in range(3):
            await blog_scraper.scrape_blog(SOURCE)
        assert len(store.texts()) == 120

    async def test_pages_that_cannot_be_read_do_not_hold_up_the_rest(self, store, blog):
        blog.update({f"https://blog.test/dead{n}": None for n in range(60)})
        blog["https://blog.test/live"] = NEW
        for _ in range(2):
            await blog_scraper.scrape_blog(SOURCE)
        assert store.texts() == [NEW]

    async def test_a_new_article_comes_before_ones_already_read(self, store, blog):
        blog.update({f"https://blog.test/{n}": f"Article number {n}." for n in range(5)})
        await blog_scraper.scrape_blog(SOURCE)
        blog["https://blog.test/new"] = NEW
        await blog_scraper.scrape_blog(SOURCE, max_articles=1)
        assert NEW in store.texts()

    async def test_articles_already_read_are_looked_at_again_in_turn(self, store, blog):
        blog.update({f"https://blog.test/{n}": f"Article number {n}." for n in range(4)})
        await blog_scraper.scrape_blog(SOURCE)
        blog["https://blog.test/3"] = NEW
        for _ in range(2):
            await blog_scraper.scrape_blog(SOURCE, max_articles=2)
        assert NEW in store.texts()

    async def test_an_article_that_was_not_stored_comes_first_next_time(self, store, blog):
        blog.update({f"https://blog.test/{n}": f"Article number {n}." for n in range(3)})
        store.refuse = {"upsert"}
        await blog_scraper.scrape_blog(SOURCE, max_articles=1)
        store.refuse = set()
        await blog_scraper.scrape_blog(SOURCE, max_articles=1)
        assert store.texts() == ["Article number 0."]

    async def test_a_damaged_progress_file_only_starts_the_order_again(self, store, blog):
        blog["https://blog.test/a"] = NEW
        for damage in ("{not json", "[]", '{"Ada": 7}'):
            blog_scraper._PROGRESS_PATH.write_text(damage)
            await blog_scraper.scrape_blog(SOURCE)
        assert store.texts() == [NEW]

    async def test_progress_that_cannot_be_saved_does_not_fail_the_scrape(self, store, blog):
        blog["https://blog.test/a"] = NEW
        with patch("forge.ingest.blog_scraper.write_json", side_effect=PermissionError("read only")):
            result = await blog_scraper.scrape_blog(SOURCE)
        assert result["ingested"] == 1

    async def test_a_run_that_is_stopped_keeps_its_place(self, store, blog, monkeypatch):
        blog.update({f"https://blog.test/{n}": f"Article number {n}." for n in range(3)})
        read = blog_scraper.extract_article

        def stopped_at_the_second(url):
            if url.endswith("/1"):
                raise _Stopped
            return read(url)

        with monkeypatch.context() as patched:
            patched.setattr(blog_scraper, "extract_article", stopped_at_the_second)
            with pytest.raises(_Stopped):
                await blog_scraper.scrape_blog(SOURCE)
        blog["https://blog.test/0"] = "Changed."
        await blog_scraper.scrape_blog(SOURCE, max_articles=2)
        assert store.texts() == ["Article number 0.", "Article number 1.", "Article number 2."]
