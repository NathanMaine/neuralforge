"""Current documents must win over the ones their publisher withdrew."""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge.api.routes.ingest import router as ingest_router
from forge.core.qdrant_client import search_candidates
from forge.ingest.document_loader import is_withdrawn
from forge.layers.engine import get_context
from forge.layers.ranker import prefer_current
from forge.mcp.tools import get_context as context_tool

NOTICE = (
    "Date updated: September 26, 2025\nWithdrawn NIST Technical Series Publication\n"
    "Warning Notice\nThe attached publication has been withdrawn (archived), and is "
    "provided solely for historical purposes.\n"
)


class TestWithdrawalNotice:
    def test_nists_notice_is_recognised_across_line_breaks(self):
        assert is_withdrawn(NOTICE.replace(" ", "\n"))

    def test_talking_about_withdrawn_requirements_is_not_a_notice(self):
        assert not is_withdrawn("Certain requirements have been withdrawn and merged.")

    def test_a_notice_quoted_deep_inside_a_document_is_not_its_own(self):
        assert not is_withdrawn("x " * 3000 + NOTICE)


def _hit(name, withdrawn=False):
    return {"text": name, "withdrawn": withdrawn}


def _names(hits):
    return [h["text"] for h in hits]


class TestPreferCurrent:
    def test_withdrawn_passages_get_a_quarter_of_the_places_and_come_last(self):
        hits = [_hit(f"old{n}", True) for n in range(10)] + [_hit(f"new{n}") for n in range(10)]
        assert _names(prefer_current(hits, 8)) == [f"new{n}" for n in range(6)] + ["old0", "old1"]

    @pytest.mark.parametrize("limit", [2, 3])
    def test_a_short_list_still_shows_the_closest_withdrawn_passage(self, limit):
        hits = [_hit("old0", True)] + [_hit(f"new{n}") for n in range(10)]
        assert _names(prefer_current(hits, limit))[-1] == "old0"

    def test_a_single_place_goes_to_a_current_passage(self):
        assert _names(prefer_current([_hit("old0", True), _hit("new0")], 1)) == ["new0"]

    @pytest.mark.parametrize("limit", [3, 8])
    def test_a_withdrawn_passage_ranked_too_low_is_given_no_place(self, limit):
        hits = [_hit(f"new{n}") for n in range(10)] + [_hit("old0", True)]
        assert prefer_current(hits, limit) == hits[:limit]

    def test_only_withdrawn_passages_that_earned_a_place_keep_one(self):
        hits = [_hit("old0", True)] + [_hit(f"new{n}") for n in range(10)] + [_hit("old1", True)]
        assert _names(prefer_current(hits, 8)) == [f"new{n}" for n in range(7)] + ["old0"]

    def test_without_withdrawn_passages_nothing_changes(self):
        hits = [_hit(f"new{n}") for n in range(10)]
        assert prefer_current(hits, 4) == hits[:4]

    def test_withdrawn_passages_fill_places_nothing_current_can_take(self):
        hits = [_hit("old0", True), _hit("old1", True), _hit("old2", True), _hit("new0")]
        assert _names(prefer_current(hits, 4)) == ["new0", "old0", "old1", "old2"]


def _upload(text, **form):
    app = FastAPI()
    app.include_router(ingest_router)
    ingest = AsyncMock(return_value=1)
    with patch("forge.api.routes.ingest.ingest_chunks", ingest):
        response = TestClient(app).post(
            "/api/ingest/documents",
            files={"file": ("doc.txt", text.encode(), "text/plain")},
            data=form,
        )
    return response.json()["withdrawn"], ingest.call_args.kwargs["withdrawn"]


class TestUpload:
    def test_a_document_carrying_the_notice_is_marked_withdrawn(self):
        assert _upload(NOTICE + "Media sanitization.") == (True, True)

    def test_an_ordinary_document_is_current(self):
        assert _upload("Media sanitization.") == (False, False)

    def test_the_uploader_can_keep_a_withdrawn_edition_current(self):
        assert _upload(NOTICE + "Requirements.", withdrawn="false") == (False, False)

    def test_the_uploader_can_mark_a_document_that_carries_no_notice(self):
        assert _upload("An old clause.", withdrawn="true") == (True, True)


@pytest.mark.asyncio
async def test_only_withdrawn_passages_are_flagged_and_keep_their_ids():
    from forge.ingest.upserter import ingest_chunks

    stored = []
    with patch("forge.core.embeddings.get_embeddings_batch", new_callable=AsyncMock,
               return_value=[[0.1] * 4]), \
         patch("forge.core.qdrant_client.upsert_points",
               side_effect=lambda points: stored.extend(points) or len(points)):
        await ingest_chunks(["a passage"], "NIST", "t", "s.pdf")
        await ingest_chunks(["a passage"], "NIST", "t", "s.pdf", withdrawn=True)

    current, old = stored
    assert "withdrawn" not in current["payload"]
    assert old["payload"]["withdrawn"] is True
    assert current["id"] == old["id"]  # loading it again replaces, never duplicates


class _Library:
    """Stands in for Qdrant: a long withdrawn document sits closest to every question."""

    def __init__(self, old=70, new=30, top=0.6):
        self.points = [self._point("old", n, 0.9 - n / 1000, True) for n in range(old)]
        self.points += [self._point("new", n, top - n / 1000, False) for n in range(new)]

    @staticmethod
    def _point(edition, n, score, withdrawn, creator="NIST"):
        payload = {"text": f"sanitize media {edition}-{n:02d}.", "creator": creator,
                   "title": "SP 800-88", "source": f"{edition}.pdf", "chunk_index": n}
        if withdrawn:
            payload["withdrawn"] = True
        return {"score": score, "payload": payload}

    def post(self, path, json=None, **kwargs):
        points = self.points
        for wanted in json.get("filter", {}).get("must", []):
            points = [p for p in points
                      if p["payload"].get(wanted["key"]) == wanted["match"]["value"]]
        barred = json.get("filter", {}).get("must_not", [])
        if {"key": "withdrawn", "match": {"value": True}} in barred:
            points = [p for p in points if not p["payload"].get("withdrawn")]
        response = MagicMock()
        response.json.return_value = {
            "result": sorted(points, key=lambda p: -p["score"])[: json["limit"]]}
        return response


@pytest.fixture
def library():
    store = _Library()
    with patch("forge.core.qdrant_client._post", side_effect=store.post), \
         patch("forge.core.embeddings.get_embedding", new_callable=AsyncMock,
               return_value=[0.1] * 768):
        yield store


@pytest.fixture
def client():
    engine = MagicMock()
    engine.expert_authority.return_value = []
    engine.find_contradictions.return_value = []
    guardrails = MagicMock()
    guardrails.enabled = False
    with patch("forge.api.main.GraphStore"), \
         patch("forge.api.main.GraphEngine", return_value=engine), \
         patch("forge.api.main.bootstrap_graph", return_value={"skipped": True}), \
         patch("forge.api.main.GuardrailsEngine", return_value=guardrails), \
         patch("forge.api.main.start_scheduler"), \
         patch("forge.api.main.stop_scheduler"):
        import forge.api.main as main

        with TestClient(main.app) as test_client:
            main.graph_engine = engine
            main.guardrails_engine = guardrails
            yield test_client


def _found(text, edition):
    return [n for n in range(70) if f"{edition}-{n:02d}." in text]


class TestEveryRetrievalPath:
    def test_chat_gives_current_passages_the_places_a_withdrawn_document_took(
            self, client, library):
        reply = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        with patch("forge.core.nim_client.chat_completion", new_callable=AsyncMock,
                   return_value=reply) as model:
            client.post("/v1/chat/completions", json={"messages": [
                {"role": "user", "content": "How do we sanitize media?"}]})
        sent = "\n".join(m["content"] for m in model.call_args.args[0])

        assert _found(sent, "new") == list(range(15))
        assert _found(sent, "old") == list(range(5))
        assert sent.index("new-14.") < sent.index("old-00.")
        assert sent.count('status="WITHDRAWN DOCUMENT">') == 5

    @pytest.mark.parametrize("question", ["sanitize media", "what is it"])
    def test_search_results_put_current_documents_first(self, client, library, question):
        body = client.get("/api/search", params={"q": question, "limit": 8}).json()

        assert [r["withdrawn"] for r in body["results"]] == [False] * 6 + [True] * 2
        assert _found(body["context"]["layer_2"], "new")[:6] == list(range(6))
        assert _found(body["context"]["layer_3"], "new")

    @pytest.mark.asyncio
    async def test_the_agent_search_tool_prefers_current_documents(self, library):
        from forge.mcp.tools import search_experts

        results = json.loads(await search_experts("sanitize media", limit=4))["results"]
        assert [r["withdrawn"] for r in results] == [False, False, False, True]

    @pytest.mark.asyncio
    async def test_the_agent_context_tool_prefers_current_documents(self, library):
        from forge.mcp.tools import get_context as context_tool

        text = json.loads(await context_tool("sanitize media"))["context"]
        assert _found(text, "new") == list(range(8))
        assert _found(text, "old") == list(range(2))


def _serving(store):
    return patch("forge.core.qdrant_client._post", side_effect=store.post)


class TestCandidates:
    def test_each_passage_is_offered_once_and_closest_first(self):
        # Current passages score between the withdrawn ones, so both queries find some.
        with _serving(_Library(old=20, new=20, top=0.895)):
            hits = search_candidates([0.1], 10)

        assert len({(h["source"], h["chunk_index"]) for h in hits}) == len(hits) == 18
        assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)

    def test_an_expert_filter_holds_for_the_extra_current_passages(self):
        store = _Library()
        store.points.append(store._point("other", 0, 0.99, False, creator="Someone"))
        with _serving(store):
            hits = search_candidates([0.1], 10, "NIST")

        assert {h["expert"] for h in hits} == {"NIST"}

    @pytest.mark.parametrize("ask", ["search", "agent"])
    def test_an_expert_filter_holds_end_to_end(self, client, library, ask):
        library.points.append(library._point("other", 0, 0.99, False, creator="Someone"))
        if ask == "search":
            body = client.get("/api/search", params={"q": "sanitize media", "expert": "NIST"}).json()
            seen = str(body["results"]) + body["context"]["assembled"]
        else:
            seen = asyncio.run(context_tool("sanitize media", expert="NIST"))

        assert "other-00." not in seen
        assert "new-00." in seen


class TestContextLabel:
    @staticmethod
    async def _context(*hits):
        return await get_context(query="q", search_fn=AsyncMock(return_value=list(hits)))

    @pytest.mark.asyncio
    async def test_the_model_is_told_what_the_label_means(self):
        old = {"expert": "NIST", "text": "Shred it.", "score": 0.5, "withdrawn": True}
        context = await self._context(old, old)
        text = context.layer_0  # a rule for the model, so not among the passages
        assert text.count("Prefer the other passages") == 1
        assert "Prefer the other passages" not in context.evidence()
        assert "a current rule requires that edition" in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("closest_is_withdrawn", [False, True])
    async def test_the_deep_search_layer_is_explained_once_too(self, closest_is_withdrawn):
        old = {"expert": "NIST", "text": "Shred it.", "score": 0.5, "withdrawn": True}
        first = old if closest_is_withdrawn else {**old, "withdrawn": False}
        context = await get_context(
            query="q", search_fn=AsyncMock(return_value=[first]),
            deep_search_fn=AsyncMock(return_value=[old]))

        assert "Prefer the other passages" in context.as_text()
        assert context.as_text().count("Prefer the other passages") == 1

    @pytest.mark.asyncio
    async def test_current_passages_are_sent_without_any_label(self):
        new = {"expert": "NIST", "text": "Purge it.", "score": 0.5, "withdrawn": False}
        assert "WITHDRAWN" not in (await self._context(new)).as_text()
