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
from tests.nist_forms import withdrawn_draft

NOTICE = (
    "Date updated: September 26, 2025\nWithdrawn NIST Technical Series Publication\n"
    "Warning Notice\nThe attached publication has been withdrawn (archived), and is "
    "provided solely for historical purposes.\n"
)


class TestWithdrawalNotice:
    def test_nists_notice_is_recognised_across_line_breaks(self):
        assert is_withdrawn(NOTICE.replace(" ", "\n"))

    def test_so_is_the_one_in_front_of_a_draft(self):
        assert is_withdrawn(f"{withdrawn_draft('NIST SP 800-171r3')} Protecting CUI")
        assert not is_withdrawn("Withdrawn Draft Policies This page lists every draft that has been withdrawn.")

    def test_talking_about_withdrawn_requirements_is_not_a_notice(self):
        assert not is_withdrawn("Certain requirements have been withdrawn and merged.")

    def test_only_the_date_of_its_last_change_stands_above_it(self):
        dated, notice = NOTICE.split("\n", 1)
        assert is_withdrawn(notice) and is_withdrawn("\ufeff" + NOTICE)
        assert not is_withdrawn(f"Memo of May 14, 2024\n{notice}")

    @pytest.mark.parametrize("before", ["x " * 3000, "NIST put this in front of the old guideline: ", (
        "Security Team memo. NIST has withdrawn a publication that our procedures cite. Replace the old "
        "reference in every contract by June, and tell the help desk once you have. Its notice reads: ")])
    def test_a_notice_quoted_inside_a_document_is_not_its_own(self, before):
        assert not is_withdrawn(before + NOTICE)

    def test_a_list_of_withdrawn_publications_is_not_one(self):
        assert not is_withdrawn("Withdrawn NIST Technical Series Publications This page lists every "
                                "publication that has been withdrawn, and where to find its successor.")

    def test_nor_is_a_page_that_explains_such_a_notice(self):
        assert not is_withdrawn("Withdrawn NIST Technical Series Publication: what this notice means "
                                "and how to find the current edition.")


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
    return response.json()["withdrawn"], ingest.call_args.kwargs["marks"]


@pytest.mark.usefixtures("nothing_stored")
class TestUpload:
    def test_a_document_carrying_the_notice_is_marked_withdrawn(self):
        assert _upload(NOTICE + "Media sanitization.") == (True, {"withdrawn": True})

    def test_an_ordinary_document_is_current(self):
        assert _upload("Media sanitization.") == (False, {})

    def test_the_uploader_can_keep_a_withdrawn_edition_current(self):
        assert _upload(NOTICE + "Requirements.", withdrawn="false") == (False, {})

    def test_the_uploader_can_mark_a_document_that_carries_no_notice(self):
        assert _upload("An old clause.", withdrawn="true") == (True, {"withdrawn": True})


@pytest.mark.asyncio
async def test_only_withdrawn_passages_are_flagged_and_keep_their_ids():
    from forge.ingest.upserter import ingest_chunks

    stored = []
    with patch("forge.core.embeddings.get_embeddings_batch", new_callable=AsyncMock,
               return_value=[[0.1] * 4]), \
         patch("forge.core.qdrant_client.upsert_points",
               side_effect=lambda points: stored.extend(points) or len(points)):
        await ingest_chunks(["a passage"], "NIST", "t", "s.pdf")
        await ingest_chunks(["a passage"], "NIST", "t", "s.pdf", marks={"withdrawn": True})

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
            if "should" in wanted:  # a lookup by number, and these passages hold none
                points = []
                continue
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


REV_2_NOTICE = NOTICE + (
    "Withdrawn Publication\nSeries/Number NIST SP 800-171r2\nTitle Protecting CUI\n"
    "Superseding Publication(s)\nSeries/Number NIST SP 800-171r3\n"
)


class TestStillRequiredForLevel2:
    """32 CFR 170.14(c)(3) assesses CMMC Level 2 against SP 800-171 Rev. 2, which NIST withdrew."""

    @staticmethod
    def _stored(text, **form):
        app = FastAPI()
        app.include_router(ingest_router)
        points = []
        with patch("forge.core.embeddings.get_embeddings_batch", new_callable=AsyncMock,
                   side_effect=lambda texts: [[0.1] * 4 for _ in texts]), \
             patch("forge.core.qdrant_client.stored_ids", return_value=set()), \
             patch("forge.core.qdrant_client.upsert_points",
                   side_effect=lambda new: points.extend(new) or len(new)):
            TestClient(app).post(
                "/api/ingest/documents", data=form,
                files={"file": ("doc.txt", text.encode(), "text/plain")})
        return points[0]["payload"]

    def test_revision_2_is_stored_as_withdrawn_and_still_required(self):
        payload = self._stored(REV_2_NOTICE)
        assert (payload["withdrawn"], payload["required_for"]) == (True, "CMMC Level 2")

    @pytest.mark.parametrize("text", [
        NOTICE + "Withdrawn Publication Series/Number NIST SP 800-88r1",
        # Revision 1 names Revision 2 as the one that replaced it.
        REV_2_NOTICE.replace("171r3", "171x").replace("171r2", "171r1").replace("171x", "171r2"),
        "SP 800-171 Revision 2 is what Level 2 is assessed against.",
    ])
    def test_other_documents_are_not(self, text):
        assert "required_for" not in self._stored(text)

    def test_the_uploaders_word_that_it_is_current_stands(self):
        payload = self._stored(REV_2_NOTICE, withdrawn="false")
        assert "withdrawn" not in payload and "required_for" not in payload

    @pytest.fixture
    def rev_2(self, library):
        for point in library.points:
            if point["payload"].get("withdrawn"):
                point["payload"]["required_for"] = "CMMC Level 2"
        return library

    @staticmethod
    def _sent(client, question):
        reply = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        with patch("forge.core.nim_client.chat_completion", new_callable=AsyncMock,
                   return_value=reply) as model:
            answer = client.post("/v1/chat/completions", json={"messages": [
                {"role": "user", "content": question}]}).json()
        return "\n".join(m["content"] for m in model.call_args.args[0]), answer

    @pytest.mark.parametrize("question", [
        "How do we sanitize media at CMMC Level 2?", "What does level two say on media?",
        "What does L2 want for media?", "What does MP.L2-3.8.3 require for media?",
        "What do CMMC Levels 1 and 2 say on media?", "Media at level 1 or 2?", "Level II media?",
        "What do levels 2 and 3 say on media?", "Media at levels 1, 2 and 3?",
        "Media, Level: 2?", "Media at lvl 2?", "L-2 media?", "Level 1 vs 2 on media?",
        "What does cybersecurity level 2 say on media?",
        "Does Level 2 want FIPS 140-3 modules for media?", "What does CMMC security L2 say on media?",
    ])
    def test_a_level_2_question_treats_it_as_current(self, client, rev_2, question):
        sent, answer = self._sent(client, question)

        assert _found(sent, "old") == list(range(20))
        assert 'status="REQUIRED FOR CMMC LEVEL 2"' in sent
        assert "WITHDRAWN DOCUMENT" not in sent
        assert "32 CFR 170" in sent
        given = answer["neuralforge_provenance"]["passages"][0]
        assert (given["withdrawn"], given["required_for"]) == (True, "CMMC Level 2")

    @pytest.mark.parametrize("question", [
        "How do we sanitize media?", "What does Level 1 say on media?",
        "What does Level 3 say on media?", "What does Level 20 say on media?",
        "Does FIPS 140-3 Security Level 2 cover media?", "Media at Authenticator Assurance Level 2?",
        "How do we sanitize media at Impact Level 2?", "Media at level 1, 2 weeks from now?",
        "Does a FIPS 140-2 Level 2 module cover media?", "Media at security levels 1, 2 and 3?",
        "Does a FIPS140-2 Level 2 module cover media?",
    ])
    def test_any_other_question_treats_it_as_withdrawn(self, client, rev_2, question):
        sent, answer = self._sent(client, question)

        assert _found(sent, "new") == list(range(15))
        assert sent.count('status="WITHDRAWN DOCUMENT">') == 5
        assert "CMMC LEVEL 2" not in sent
        assert "required_for" not in answer["neuralforge_provenance"]["passages"][-1]

    def test_another_withdrawn_document_stays_withdrawn_for_level_2(self, client, library):
        sent, _ = self._sent(client, "How do we sanitize media at CMMC Level 2?")
        assert _found(sent, "new") == list(range(15))

    def test_it_is_not_crowded_out_by_another_withdrawn_document(self, library):
        # The closest 10 are all from a document that is simply withdrawn.
        library.points.append(library._point("rev2", 0, 0.7, True))
        library.points[-1]["payload"]["required_for"] = "CMMC Level 2"
        hits = search_candidates([0.1], 10, query="sanitize media at Level 2")
        assert "rev2.pdf" in {h["source"] for h in hits}
