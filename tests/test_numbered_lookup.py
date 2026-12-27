"""A question that names a control, requirement or clause gets the passage that defines it."""
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from forge.core.errors import BackendUnavailable
from forge.core.part_numbers import Definition, definition, named_numbers, spellings
from forge.core.qdrant_client import search_candidates
from forge.layers.ranker import prefer_current

FILLER = "The organization keeps to this and reviews it at a set interval with the people concerned. " * 3


class TestNamedNumbers:
    @pytest.mark.parametrize("question, numbers", [
        ("What does control AC-11 require?", ["AC-11"]),
        ("Explain sc-17 to me.", ["SC-17"]),
        ("What is AC-2(1) for?", ["AC-2"]),  # an enhancement is described under its control
        ("What does 3.5.3 ask?", ["3.5.3"]),
        ("Rev 3 calls it 03.05.03.", ["03.05.03"]),
        ("Explain 3.1.1e.", ["3.1.1E"]),
        ("What is IR.L3-3.6.1e asking for?", ["IR.L3-3.6.1E"]),
        ("What does MP.L2-3.8.3 require?", ["3.8.3"]),  # Level 2 is SP 800-171, under its own numbers
        ("What does AC.L1-b.1.i require?", ["AC.L1-B.1.I"]),
        ("Under DFARS 252.204\u20137009, may we?", ["252.204-7009"]),
        ("What does FAR 52.204-21(b)(1)(vii) make us do?", ["52.204-21", "B.1.VII"]),
        ("Compare AC-11, AC-12 and ac-11.", ["AC-11", "AC-12"]),
    ])
    def test_a_number_is_recognised_as_people_write_it(self, question, numbers):
        assert named_numbers(question) == numbers

    @pytest.mark.parametrize("question", [
        "How do we sanitize media?", "What does SP 800-53 cover?", "Is 800-171 Rev. 2 current?",
        "Reach 10.1.2.3 on port 80", "Report by 2026-12-24", "Is FIPS-203 out?", "CVE-2024-1234",
        "Call 555-867-5309", "a 24-hour deadline", "Python 3.12", "co-10x",
    ])
    def test_other_figures_are_left_alone(self, question):
        assert named_numbers(question) == []

    def test_a_pasted_catalog_does_not_set_off_a_lookup_for_every_line(self):
        assert named_numbers(" ".join(f"AC-{n}" for n in range(1, 20))) == ["AC-1", "AC-2", "AC-3"]

    def test_both_editions_spellings_are_looked_for(self):
        assert spellings("3.5.3") == ["3.5.3", "03.05.03"]
        assert spellings("03.05.03") == ["3.5.3", "03.05.03"]
        assert spellings("AC-2") == ["AC-2", "AC-02"]
        assert spellings("252.204-7009") == ["252.204-7009"]


class TestDefinition:
    @pytest.mark.parametrize("number, text", [
        ("AC-11", "AC-11 DEVICE LOCK \nControl: \n" + FILLER),
        ("3.5.3", "Derived Requirements \n3.5.3 Use multifactor authentication. \n" + FILLER),
        ("3.5.3", "03.05.03  Multi-Factor Authentication \n" + FILLER),
        ("3.5.3", "IA.L2-3.5.3 \u2013 MULTIFACTOR AUTHENTICATION \n" + FILLER),
        ("IR.L3-3.6.1E", "IR.L3-3.6.1e \nSecurity Operations Center \n" + FILLER),
        ("B.1.VII", "MP.L1-B.1.VII \u2013 MEDIA DISPOSAL \n" + FILLER),
        ("52.204-21", "52.204\u201321  Basic Safeguarding \n" + FILLER),
        ("3.5.3", "3.5.3. Use multifactor authentication. \n" + FILLER),
    ])
    def test_a_heading_with_text_under_it_defines_the_number(self, number, text):
        assert definition(text, number) is not None

    @pytest.mark.parametrize("text", [
        "Related Controls: AC-2, AC-11, AC-17. " + FILLER,                    # a mention
        "AC-11 DEVICE LOCK ........................................ 58 \n" + FILLER,  # a contents page
        "AC-11 Device Lock x x \nAC-12 Session Termination x x \n" + FILLER,  # a table
        "AC-11 AC-12 AC-17 \n" + FILLER,                                      # a list of controls
        "AC-11 Device Lock x x \nAC-11(1) PATTERN-HIDING DISPLAYS x x \n" + FILLER,  # with enhancements
        "as in \nAC-11 will be considered met. " + FILLER,                    # a wrapped sentence
        "do not include \nAC-11. \nPART 212 ACQUISITION \n" + FILLER,         # the end of a sentence
        "AC-110 OTHER \n" + FILLER,
        "AC-11(1) PATTERN-HIDING DISPLAYS \n" + FILLER,
        "",
    ])
    def test_a_passage_that_only_mentions_it_does_not(self, text):
        assert definition(text, "AC-11") is None

    def test_an_enhanced_requirement_is_not_taken_for_the_basic_one(self):
        assert definition("3.1.1e Employ dual authorization. \n" + FILLER, "3.1.1") is None

    def test_a_paragraph_number_has_a_few_letters_at_most(self):
        assert named_numbers(f"FAR 52.204-21(b)(1)({'i' * 5000})") == ["52.204-21"]

    def test_a_long_run_of_headings_is_read_once(self):
        # Reading the rest of the passage again for each line took 0.5 s for these lines.
        started = time.perf_counter()
        definition("AC-11 A\n" * 5000, "AC-11")
        assert time.perf_counter() - started < 0.2

    def test_a_long_run_of_spaces_is_read_once(self):
        # Each space could be read in two ways, which took 2.5 s for these.
        started = time.perf_counter()
        definition("AC-11 A\nAC-11" + " " * 20_000 + "x", "AC-11")
        assert time.perf_counter() - started < 0.2

    def test_a_number_on_a_contents_page_and_again_as_a_heading(self):
        text = "AC-11 DEVICE LOCK ............ 58 \nAC-11 DEVICE LOCK \nControl: \n" + FILLER
        assert definition(text, "AC-11") is not None

    def test_it_says_whether_the_section_goes_on_and_how_the_number_is_spelled(self):
        text = "03.05.03 Multi-Factor Authentication \n" + FILLER
        assert definition(text, "3.5.3") == Definition(as_written=False, ends_here=False)
        assert definition(text, "3.5.3", more="\n3.5.4 Employ it.").ends_here is False
        ended = "3.5.3 Use two factors. \n" + FILLER + "\n3.5.4 Employ replay resistance."
        assert definition(ended, "3.5.3") == Definition(as_written=True, ends_here=True)


class _Store:
    """Stands in for Qdrant, filters included. The nearest passages never name a control."""

    def __init__(self, near=80):
        self.points = []
        self.requests = []
        for n in range(near):
            self.add("near.pdf", n, f"near-{n:02d}. Controls are reviewed.", 0.9 - n / 1000)

    def add(self, source, index, text, score=0.2, creator="NIST", **extra):
        self.points.append({"score": score, "payload": {
            "text": text, "creator": creator, "title": source, "source": source,
            "chunk_index": index, **extra}})

    def _matches(self, payload, condition):
        if "key" in condition:
            value, match = payload.get(condition["key"]), condition["match"]
            if "phrase" in match:
                words = "".join(c if c.isalnum() else " " for c in f" {value} ".lower()).split()
                wanted = "".join(c if c.isalnum() else " " for c in match["phrase"].lower()).split()
                return any(words[i:i + len(wanted)] == wanted for i in range(len(words)))
            return value in match["any"] if "any" in match else value == match["value"]
        return (all(self._matches(payload, c) for c in condition.get("must", []))
                and not any(self._matches(payload, c) for c in condition.get("must_not", []))
                and (not condition.get("should")
                     or any(self._matches(payload, c) for c in condition["should"])))

    def post(self, path, json=None, **kwargs):
        self.requests.append(json)
        found = [p for p in self.points if self._matches(p["payload"], json.get("filter", {}))]
        response = MagicMock()
        response.json.return_value = {
            "result": sorted(found, key=lambda p: -p["score"])[: json["limit"]]}
        return response


def _control(store, source="catalog.pdf", at=10, number="AC-11", score=0.5, **extra):
    """A control cut into three passages, with a neighbour on either side."""
    store.add(source, at - 1, f"before-{source}", score, **extra)
    store.add(source, at, f"{number} DEVICE LOCK \nControl: \ndefines-{source} {FILLER}", score, **extra)
    store.add(source, at + 1, f"second-{source} {FILLER}", score, **extra)
    store.add(source, at + 2, f"third-{source} {FILLER}", score, **extra)
    store.add(source, at + 3, f"fourth-{source} {FILLER}", score, **extra)


@pytest.fixture
def store():
    store = _Store()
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


def _ask(client, question):
    """The passages the model was given for *question*, in order."""
    reply = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    with patch("forge.core.nim_client.chat_completion", new_callable=AsyncMock,
               return_value=reply) as model:
        client.post("/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": question}]})
    return "\n".join(m["content"] for m in model.call_args.args[0]).split("<passage ")[1:]


def _texts(store, question, limit=20):
    hits = search_candidates([0.1], limit * 3, query=question)
    return [h["text"].split(" ")[0] if not h["text"].startswith("AC-") else h["text"].split()[4]
            for h in prefer_current(hits, limit)]


class TestLookup:
    def test_chat_reads_the_definition_first_and_the_text_after_it(self, client, store):
        _control(store)
        given = _ask(client, "What does control AC-11 require?")

        assert [w for g in given[:3] for w in ("defines", "second", "third") if f"{w}-cat" in g] \
            == ["defines", "second", "third"]
        assert not any("fourth-" in g or "before-" in g for g in given)
        assert len(given) == 20
        assert "near-00." in given[3]

    def test_search_results_begin_with_the_definition(self, client, store):
        _control(store)
        body = client.get("/api/search", params={"q": "AC-11", "limit": 5}).json()

        assert "defines-catalog" in body["results"][0]["text"]
        assert body["results"][0]["score"] == 0.5  # the real closeness, not a made-up one
        assert len(body["results"]) == 5
        assert "defines-catalog" in body["context"]["layer_2"]
        assert all(set(r) - {"bm25_score"} == set(body["results"][-1]) - {"bm25_score"}
                   for r in body["results"])

    @pytest.mark.asyncio
    async def test_the_agent_tools_find_it_too(self, store):
        from forge.mcp.tools import get_context, search_experts

        _control(store, score=0.41)
        found = json.loads(await search_experts("AC-11", limit=4))["results"]
        assert "defines-catalog" in found[0]["text"]
        assert "defines-catalog" in json.loads(await get_context("AC-11"))["context"]

    def test_a_question_without_a_number_asks_qdrant_nothing_more(self, store):
        search_candidates([0.1], 60, query="How do we lock a device?")
        assert len(store.requests) == 1

    def test_a_number_nothing_defines_changes_nothing(self, store):
        store.add("notes.pdf", 1, "See also AC-11 for this.")
        assert _texts(store, "AC-11") == _texts(store, "locks")

    def test_reading_on_stops_where_the_section_ends(self, store):
        store.add("a.pdf", 1, f"AC-11 DEVICE LOCK Control: defines-a {FILLER}\nAC-12 SESSION TERMINATION ")
        store.add("a.pdf", 2, "next-a")
        assert _texts(store, "AC-11")[:2] == ["defines-a", "near-00."]

    def test_reading_on_stops_at_the_heading_in_the_next_passage(self, store):
        store.add("a.pdf", 1, f"AC-11 DEVICE LOCK Control: defines-a {FILLER}")
        store.add("a.pdf", 2, "second-a end. \nAC-12 SESSION TERMINATION \nControl: End it.")
        store.add("a.pdf", 3, "third-a")
        assert _texts(store, "AC-11")[:3] == ["defines-a", "second-a", "near-00."]

    def test_a_next_passage_that_opens_another_section_is_not_read(self, store):
        store.add("a.pdf", 1, f"AC-11 DEVICE LOCK Control: defines-a {FILLER}")
        store.add("a.pdf", 2, f"AC-12 SESSION TERMINATION Control: other-a {FILLER}")
        assert _texts(store, "AC-11")[:2] == ["defines-a", "near-00."]

    def test_a_heading_cut_off_from_its_text_is_still_found(self, store):
        store.add("rule.pdf", 1, f"{FILLER}\nAC-11 DEVICE")
        store.add("rule.pdf", 2, f"LOCK Control: rest-of-it {FILLER}")
        hits = prefer_current(search_candidates([0.1], 60, query="AC-11"), 20)
        assert [(h["source"], h["chunk_index"]) for h in hits[:2]] == [("rule.pdf", 1), ("rule.pdf", 2)]

    def test_the_last_row_of_a_table_is_not_taken_for_a_cut_off_heading(self, store):
        store.add("table.pdf", 1, "AC-10 Session Control x \nAC-11 Device Lock x x")
        store.add("table.pdf", 2, f"Lock x x \nAC-12 Session Termination x \n{FILLER}")
        assert _texts(store, "AC-11")[0] == "near-00."

    def test_the_text_after_it_comes_from_the_same_document(self, store):
        store.add("a.pdf", 1, f"AC-11 DEVICE LOCK Control: defines-a {FILLER}")
        store.add("a.pdf", 2, "other-title", title="another edition")
        assert "other-title" not in _texts(store, "AC-11")

    def test_documents_are_compared_by_the_passage_that_would_be_given(self, store):
        store.add("a.pdf", 1, f"AC-11 DEVICE LOCK Control: a {FILLER}", 0.5)
        store.add("a.pdf", 9, f"AC-11 DEVICE LOCK Control: a, later {FILLER}", 0.7)
        store.add("b.pdf", 1, f"AC-11 DEVICE LOCK Control: b {FILLER}", 0.6)
        hits = prefer_current(search_candidates([0.1], 60, query="AC-11"), 20)
        assert [h["source"] for h in hits[:2]] == ["b.pdf", "a.pdf"]

    def test_current_documents_are_looked_up_before_withdrawn_ones(self, store):
        for n in range(3):
            store.add(f"old{n}.pdf", 1, f"AC-11 DEVICE LOCK Control: {FILLER}", 0.7, withdrawn=True)
        store.add("current.pdf", 1, f"AC-11 DEVICE LOCK Control: {FILLER}", 0.5)
        named = [h["source"] for h in search_candidates([0.1], 60, query="AC-11") if "named" in h]
        assert "current.pdf" in named

    def test_three_documents_are_enough_and_the_closest_go_first(self, store):
        for n, name in enumerate("abcd"):
            _control(store, f"{name}.pdf", score=0.2 + n / 100)
        named = [t for t in _texts(store, "AC-11", 40) if t.startswith("defines")]
        assert named == ["defines-d.pdf", "defines-c.pdf", "defines-b.pdf"]

    def test_the_spelling_in_the_question_goes_before_the_other_editions(self, store):
        store.add("rev3.pdf", 1, f"03.05.03 Multi-Factor. rev3 {FILLER}", 0.5)
        store.add("rev2.pdf", 1, f"3.5.3 Use two factors. rev2 {FILLER}", 0.3)
        hits = prefer_current(search_candidates([0.1], 60, query="What is 3.5.3?"), 20)
        assert [h["source"] for h in hits[:2]] == ["rev2.pdf", "rev3.pdf"]

    @pytest.mark.parametrize("limit, places", [(1, 1), (2, 1), (8, 4), (20, 9)])
    def test_the_definitions_take_no_more_than_half_the_places(self, store, limit, places):
        for name in "abc":
            _control(store, f"{name}.pdf")
        texts = _texts(store, "AC-11", limit)
        assert sum(not t.startswith("near") for t in texts) == places
        assert len(texts) == limit

    def test_two_numbers_both_get_a_place(self, store):
        for name in "abc":
            _control(store, f"{name}.pdf")
            _control(store, f"{name}.pdf", at=30, number="AC-12")
        hits = prefer_current(search_candidates([0.1], 24, query="AC-11 or AC-12?"), 8)
        assert [h["text"][:5] for h in hits if h["text"].startswith("AC-")] == ["AC-11", "AC-12"]

    def test_a_passage_that_defines_two_numbers_keeps_the_better_place(self, store):
        # It is the only one to define 3.1.1, and the last of three to define 3.1.2.
        store.add("overview.pdf", 7, f"3.1.1 Limit people. {FILLER}\n3.1.2 Limit them. {FILLER}")
        for name in "ab":
            for n, text in enumerate(("3.1.2 Limit functions.", "More.", "The end.")):
                store.add(f"{name}.pdf", n, f"{text} {FILLER}", 0.5)
        question = "How do 3.1.1 and 3.1.2 differ?"
        hits = prefer_current(search_candidates([0.1], 60, query=question), 20)
        assert hits[0]["source"] == "overview.pdf"

    def test_the_passages_to_choose_from_are_closest_first(self, store):
        rev_2 = {"withdrawn": True, "required_for": "CMMC Level 2"}
        store.add("old.pdf", 0, "old", 0.95, withdrawn=True)
        store.add("rev2.pdf", 0, "rev2", 0.8915, **rev_2)  # between the last two current ones
        _control(store, score=0.85)
        scores = [h["score"] for h in search_candidates([0.1], 10, query="AC-11 at Level 2")]
        assert len(scores) > 10 and scores == sorted(scores, reverse=True)

    def test_no_passage_is_given_twice(self, store):
        _control(store, score=0.95)  # close enough to be found both ways
        hits = search_candidates([0.1], 60, query="AC-11")
        assert len({(h["source"], h["chunk_index"]) for h in hits}) == len(hits)

    @pytest.mark.parametrize("question", ["How do we lock a device?", "What does AC-11 require?"])
    def test_a_withdrawn_copy_does_not_stand_in_for_the_current_one(self, store, question):
        # One file under two creators. The copies are equally close, and the withdrawn one is first.
        for creator, withdrawn in (("Old", True), ("New", False)):
            store.add("a.pdf", 1, f"AC-11 DEVICE LOCK Control: {FILLER}", 0.95, creator,
                      withdrawn=withdrawn)
        hits = prefer_current(search_candidates([0.1], 60, query=question), 20)
        assert [(h["expert"], h["withdrawn"]) for h in hits if h["source"] == "a.pdf"] == [
            ("New", False), ("Old", True)]

    def test_an_expert_filter_holds(self, store):
        _control(store, "theirs.pdf", creator="Someone")
        hits = search_candidates([0.1], 60, "NIST", query="AC-11")
        assert {h["expert"] for h in hits} == {"NIST"}

    def test_the_expert_filter_holds_for_the_edition_level_2_requires(self, store):
        rev_2 = {"withdrawn": True, "required_for": "CMMC Level 2"}
        store.add("mine.pdf", 0, "mine", 0.95, withdrawn=True)
        store.add("theirs.pdf", 0, "theirs", 0.94, creator="Someone", **rev_2)
        hits = search_candidates([0.1], 60, "NIST", query="Level 2 media")
        assert {h["expert"] for h in hits} == {"NIST"}

    @pytest.mark.parametrize("limit", [1, 3, 5, 7, 20])
    def test_the_current_edition_is_given_before_the_withdrawn_one(self, store, limit):
        # Rev. 2 spells it as the question does, Rev. 3 does not.
        store.add("rev2.pdf", 1, f"3.5.3 Use two factors. {FILLER}", 0.6, withdrawn=True)
        store.add("rev2.pdf", 2, f"second. {FILLER}", 0.6, withdrawn=True)
        store.add("rev3.pdf", 1, f"03.05.03 Multi-Factor. {FILLER}", 0.95)
        hits = prefer_current(search_candidates([0.1], limit * 3, query="What is 3.5.3?"), limit)
        assert hits[0]["source"] == "rev3.pdf"

    def test_level_2_gets_its_own_edition_first(self, store):
        rev_2 = {"withdrawn": True, "required_for": "CMMC Level 2"}
        store.add("rev2.pdf", 1, f"3.5.3 Use two factors. {FILLER}", 0.6, **rev_2)
        store.add("rev3.pdf", 1, f"03.05.03 Multi-Factor. {FILLER}", 0.95)
        hits = prefer_current(search_candidates([0.1], 60, query="What is 3.5.3 at Level 2?"), 20)
        assert [h["source"] for h in hits[:2]] == ["rev2.pdf", "rev3.pdf"]

    @pytest.mark.parametrize("heading, score", [
        ("3.1.3 Another Subject.", 0.55),          # closer, and about something else
        ("XX.L2-3.1.3 Send It Anywhere.", 0.10),   # looks like a practice, and is not close
    ])
    @pytest.mark.parametrize("question", ["What is 3.1.3 at Level 2?", "What is AC.L2-3.1.3?"])
    def test_other_documents_do_not_crowd_out_the_edition_level_2_requires(
            self, store, question, heading, score):
        rev_2 = {"withdrawn": True, "required_for": "CMMC Level 2"}
        store.add("rev2.pdf", 1, f"3.1.3 Control the flow of CUI. {FILLER}", 0.5, **rev_2)
        for n in range(3):
            store.add(f"other{n}.pdf", 1, f"{heading} {FILLER}", score)
        hits = prefer_current(search_candidates([0.1], 60, query=question), 20)
        assert hits[0]["source"] == "rev2.pdf"

    def test_the_other_edition_keeps_one_of_the_three_places(self, store):
        for n in range(4):
            store.add(f"guide{n}.pdf", 1, f"3.5.3 Use two factors. {FILLER}", 0.6)
        store.add("rev3.pdf", 1, f"03.05.03 Multi-Factor. {FILLER}", 0.5)
        sources = [h["source"] for h in search_candidates([0.1], 60, query="3.5.3?") if "named" in h]
        assert len(sources) == 3 and "rev3.pdf" in sources
        # A withdrawn one is no reason to give up a current one.
        store.points[-1]["payload"]["withdrawn"] = True
        with_old = search_candidates([0.1], 60, query="3.5.3?")
        assert "rev3.pdf" not in [h["source"] for h in with_old if "named" in h]
        store.points[-1]["payload"]["withdrawn"] = False
        # Level 2 is assessed against Rev. 2 alone.
        level_2 = search_candidates([0.1], 60, query="3.5.3 at Level 2?")
        assert "rev3.pdf" not in [h["source"] for h in level_2 if "named" in h]

    def test_an_edition_that_has_a_place_is_not_replaced_by_one_farther_away(self, store):
        for n in range(2):
            store.add(f"guide{n}.pdf", 1, f"3.5.3 Use two factors. {FILLER}", 0.6)
            store.add(f"other{n}.pdf", 1, f"03.05.03 Multi-Factor. {FILLER}", 0.5 - n / 10)
        named = {h["source"] for h in search_candidates([0.1], 60, query="3.5.3?") if "named" in h}
        assert named == {"guide0.pdf", "guide1.pdf", "other0.pdf"}

    def test_a_section_with_its_number_on_every_page_is_read_from_the_first(self, store):
        store.add("guide.pdf", 4, f"AC-11 DEVICE LOCK Control: states-it {FILLER}", 0.5)
        store.add("guide.pdf", 5, f"goes-on {FILLER}", 0.5)
        store.add("guide.pdf", 7, f"AC-11 DEVICE LOCK Control: later-page {FILLER * 2}\nAC-11 AGAIN", 0.6)
        assert _texts(store, "AC-11")[:3] == ["states-it", "goes-on", "near-00."]

    def test_reading_on_goes_past_the_number_at_the_top_of_the_next_page(self, store):
        store.add("guide.pdf", 4, f"AC-11 DEVICE LOCK Control: states-it {FILLER}", 0.5)
        store.add("guide.pdf", 5, "AC-11 DEVICE LOCK page two", 0.5)
        store.add("guide.pdf", 6, "page-three", 0.5)
        hits = prefer_current(search_candidates([0.1], 60, query="AC-11"), 20)
        assert [h["chunk_index"] for h in hits if h["source"] == "guide.pdf"] == [4, 5, 6]

    def test_a_short_line_before_it_is_not_taken_for_the_section(self, store):
        store.add("guide.pdf", 1, f"AC-11 DEVICE LOCK Control: summary {FILLER[:120]}\nAC-12 X", 0.5)
        store.add("guide.pdf", 7, f"AC-11 DEVICE LOCK Control: states-it {FILLER * 2}", 0.5)
        assert _texts(store, "AC-11")[0] == "states-it"

    def test_the_closest_passages_keep_their_places(self, client, store):
        # The word "require" is in ten passages that are far from the question.
        for name in "abc":
            _control(store, f"{name}.pdf")
        for n in range(20):
            store.add("words.pdf", n, f"far-{n} require require", 0.86)
        given = _ask(client, "What does control AC-11 require?")
        assert [sum(w in g for g in given) for w in ("near-", "far-")] == [6, 5]

    def test_a_definition_that_gets_no_place_as_one_can_still_get_its_own(self, store):
        for n in range(3):
            store.add(f"{n}.pdf", 1, f"AC-11 DEVICE LOCK Control: {FILLER}", 0.95)
        hits = prefer_current(search_candidates([0.1], 60, query="AC-11"), 4)
        # Two places go to definitions as such. The third is still the closest of the rest.
        assert [h["source"] for h in hits] == ["0.pdf", "1.pdf", "2.pdf", "near.pdf"]

    def test_a_definition_that_is_not_close_to_the_question_is_still_given(self, client, store):
        # Closeness says little here: SP 800-53's own text of AC-23 scores 0.41, under the 0.45
        # that chat asks of other passages.
        _control(store, score=0.41)
        assert "defines-catalog" in _ask(client, "What does control AC-11 require?")[0]

    def test_a_requirement_goes_before_sections_that_happen_to_have_its_number(self, store):
        for n in range(3):
            store.add(f"report{n}.pdf", 1, f"3.1.3 Another Subject. {FILLER}", 0.7)
        store.add("guide.pdf", 1, f"AC.L2-3.1.3 \u2013 CONTROL CUI FLOW \n{FILLER}", 0.5)
        hits = prefer_current(search_candidates([0.1], 60, query="What is 3.1.3?"), 20)
        assert hits[0]["source"] == "guide.pdf"

    def test_the_spelling_in_the_question_goes_before_a_practice(self, store):
        store.add("rev3.pdf", 1, f"03.01.03 Information Flow. {FILLER}", 0.4)
        store.add("guide.pdf", 1, f"AC.L2-3.1.3 CONTROL CUI FLOW {FILLER}", 0.5)
        hits = prefer_current(search_candidates([0.1], 60, query="What is 03.01.03?"), 20)
        assert [h["source"] for h in hits[:2]] == ["rev3.pdf", "guide.pdf"]

    def test_one_document_full_of_headings_does_not_hide_the_others(self, store):
        for n in range(200):
            store.add("flood.txt", n, f"AC-11 Flood it. flood {FILLER}", 0.7)
        _control(store, score=0.6)
        hits = search_candidates([0.1], 60, query="AC-11")
        assert "catalog.pdf" in {h["source"] for h in hits if "named" in h}

    def test_two_uploads_of_a_document_are_not_mixed(self, store):
        for day, score in (("01", 0.5), ("02", 0.6)):
            for n, text in enumerate((f"AC-11 DEVICE LOCK Control: starts-{day} {FILLER}",
                                      f"goes-on-{day}", f"ends-{day}")):
                # Of the older upload, the text after the heading is the closest.
                store.add("a.pdf", n, text, 0.7 if (day, n) == ("01", 1) else score,
                          ingested_at=f"2026-12-{day}")
        assert _texts(store, "AC-11")[:3] == ["starts-02", "goes-on-02", "ends-02"]
        assert all("ingested_at" not in h for h in search_candidates([0.1], 60, query="AC-11"))

    def test_earlier_uploads_of_a_document_do_not_take_the_places(self, store):
        for day in range(1, 5):  # without `replace`, each stays stored
            store.add("policy.pdf", 1, f"AC-11 DEVICE LOCK Control: day-{day} {FILLER}", 0.6,
                      ingested_at=f"2026-12-0{day}")
        store.add("catalog.pdf", 1, f"AC-11 DEVICE LOCK Control: catalog {FILLER}", 0.5,
                  ingested_at="2026-11-01")
        named = [h for h in search_candidates([0.1], 60, query="AC-11") if "named" in h]
        assert [h["text"].split()[4] for h in named] == ["day-4", "catalog"]
        # A title can come from inside the file, so it can differ from upload to upload.
        for point in store.points[80:84]:
            point["payload"]["title"] = f"Policy, {point['payload']['ingested_at']}"
        named = [h for h in search_candidates([0.1], 60, query="AC-11") if "named" in h]
        assert [h["text"].split()[4] for h in named] == ["day-4", "catalog"]

    def test_the_newest_upload_counts_also_when_the_clocks_go_back(self, store):
        for which, at in (("older", "2026-11-01T01:50:00-04:00"), ("newer", "2026-11-01T01:10:00-05:00")):
            store.add("policy.pdf", 1, f"AC-11 DEVICE LOCK Control: {which} {FILLER}", 0.6, ingested_at=at)
        named = [h for h in search_candidates([0.1], 60, query="AC-11") if "named" in h]
        assert [h["text"].split()[4] for h in named] == ["newer"]

    def test_the_same_file_of_two_creators_takes_one_place(self, store):
        for creator in ("NIST", "Legal"):
            store.add("guide.pdf", 1, f"3.5.3 Use two factors. {FILLER}", 0.6, creator=creator)
        store.add("overview.pdf", 1, f"3.5.3 Sign in with two. {FILLER}", 0.5)
        store.add("rev3.pdf", 1, f"03.05.03 Multi-Factor. {FILLER}", 0.4)
        named = [h["source"] for h in search_candidates([0.1], 60, query="3.5.3?") if "named" in h]
        assert named == ["guide.pdf", "overview.pdf", "rev3.pdf"]

    def test_the_current_copy_is_the_one_given(self, store):
        text = f"3.5.3 Use two factors. {FILLER}"
        store.add("guide.pdf", 1, text, 0.6, creator="NIST", withdrawn=True)
        store.add("guide.pdf", 1, text, 0.6, creator="Legal")
        named = [h for h in search_candidates([0.1], 60, query="3.5.3?") if "named" in h]
        assert [(h["expert"], h["withdrawn"]) for h in named] == [("Legal", False)]

    def test_two_creators_different_files_of_one_name_both_count(self, store):
        for day, creator in enumerate(("Legal", "HR"), 1):
            store.add("policy.pdf", 1, f"AC-11 DEVICE LOCK Control: {creator} {FILLER}", 0.5,
                      creator=creator, ingested_at=f"2026-12-0{day}")
        named = {h["expert"] for h in search_candidates([0.1], 60, query="AC-11") if "named" in h}
        assert named == {"Legal", "HR"}

    def test_a_withdrawn_definition_is_given_last_and_marked(self, client, store):
        _control(store, withdrawn=True)
        given = _ask(client, "What does control AC-11 require?")
        assert "defines-catalog" not in given[0]
        assert any("defines-catalog" in g and 'status="WITHDRAWN DOCUMENT"' in g for g in given[-3:])

    def test_a_failed_lookup_is_reported_not_hidden(self, store):
        calls = [store.post, MagicMock(side_effect=ConnectionError)]
        with patch("forge.core.qdrant_client._post", side_effect=lambda *a, **k: calls.pop(0)(*a, **k)), \
             pytest.raises(BackendUnavailable):
            search_candidates([0.1], 60, query="AC-11")

    def test_the_lookup_compares_every_passage(self, store):
        # An approximate search with a filter it has no index for can miss matches.
        search_candidates([0.1], 60, query="AC-11")
        assert store.requests[1]["params"] == {"exact": True}
