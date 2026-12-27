"""The data clean-up and followed blogs: pages change, and one article can have several addresses."""
import json
import random
from unittest.mock import patch

import pytest

from forge import config
from forge.cleanup import library, loading, record
from forge.cleanup.record import Decision, Step
from forge.ingest import blog_scraper
from forge.ingest.chunker import chunk_text
from tests.cleanup_api import answer, change, listed, run, search, suggested, upload, waited
from tests.memory_qdrant import vector
from tests.nist_forms import R3

U1 = "https://blog.example.com/passwords"
U2 = "https://blog.example.com/2026/passwords"
U3 = "https://blog.example.com/tokens"
ARTICLE = (
    "Passwords expire every 90 days, says this article. A new one has at least 12 characters. Nobody "
    "writes it on paper or shares it with a colleague. The help desk never asks for one on the phone. ") * 3
OTHER = "Tokens are the better choice. They fit on a key ring and need no battery for five years. " * 5
NOTICE = "We are working on this site. Please come back later."
SHOP = "The shop is open and the help desk is closed today."
DESK = "The help desk is open and the shop is closed today."  # the same words
# Five passages, and a change at the end of the page leaves the first three as they are.
LONG = " ".join(f"Rule {n} says to lock the screen before lunch." for n in range(1, 41))
LONG_2 = LONG.replace("Rule 40 says", "Rule 40 forbids")
TEASER = LONG[:LONG.index("Rule 14")]
OVERVIEW = f"{OTHER}{ARTICLE}{LONG}"  # a page with all of them
OLD_GUIDE = (
    "The password guide of 2024. Passwords expire every 90 days, and a new one has at least 12 characters. "
    "Nobody writes it on paper. The help desk never asks for one on the phone. ") * 3
NEW_GUIDE = (
    "Our guide for 2026. Tokens take the place of what people had to remember. They fit on a key ring, and "
    "whoever loses one tells the front office on the same day. ") * 3
MOVED = "This page has moved. Please use the search field at the top of the page to find what you are looking for."
# One paragraph without a single space: rule n says to lock the screen and not to write passwords down.
CHINESE = "".join(f"\u7b2c{n}\u6761\u89c4\u5b9a\u5458\u5de5\u79bb\u5f00\u529e\u516c\u684c\u4e4b\u524d"
                  "\u5fc5\u987b\u9501\u5b9a\u5c4f\u5e55\u5e76\u4e14\u4e0d\u5f97\u628a\u5bc6\u7801"
                  "\u5199\u5728\u7eb8\u4e0a\u3002" for n in range(1, 41))
CHANGED = "The page has changed since that was decided, and nobody has judged its new text."


def changed(text: str, days: int = 91) -> str:
    """The same article, with another number in it."""
    assert "90 days" in text
    return text.replace("90 days", f"{days} days")


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    for name, value in (("CLEANUP_AUTO", set()), ("CLEANUP_TRUSTED", set()),
                        ("CLEANUP_MODEL_CHECKS", 0), ("CLEANUP_WAIT_DAYS", 30),
                        ("CLEANUP_QUESTIONS", [])):
        monkeypatch.setattr(config, name, value)


@pytest.fixture
def pages(monkeypatch):
    """A blog that the test can edit: the text at each address, in the order they are read."""
    pages: dict[str, str] = {}
    monkeypatch.setattr(blog_scraper, "SCRAPE_REQUEST_DELAY", 0)
    monkeypatch.setattr(blog_scraper, "_seen_hashes", {})
    monkeypatch.setattr(blog_scraper, "discover_articles", lambda *a, **k: list(pages))
    monkeypatch.setattr(blog_scraper, "extract_article",
                        lambda url: {"url": url, "title": "On passwords", "text": pages[url]})
    return pages


def ask_to_scrape(api, creator="Blog"):
    return api.post("/api/ingest/blog", json={
        "url": "https://blog.example.com", "name": "Blog", "creator": creator})


def scrape(api, creator="Blog") -> dict:
    reply = ask_to_scrape(api, creator)
    assert reply.status_code == 200, reply.text
    return reply.json()


def scrape_in_part(api, *fails: int) -> None:
    """The embedding service fails for some passages."""
    async def embed(texts):
        return [None if n in fails else vector(text) for n, text in enumerate(texts)]
    with patch("forge.core.embeddings.get_embeddings_batch", side_effect=embed):
        reply = ask_to_scrape(api)
    assert reply.status_code == 502 or reply.json()["failed"] == 1  # the first if nothing was stored


# What the reply to a scrape says when there is nothing to do.
NOTHING_NEW = {"source": "Blog", "discovered": 0, "extracted": 0, "ingested": 0, "skipped": 0, "failed": 0,
               "unfetched": 0, "removed": 0, "replaced": 0}


def restart() -> None:
    blog_scraper._seen_hashes.clear()


def decide(api, state: str, url: str = U1) -> None:
    """Give an article this state, as a person does."""
    if state != "removed":
        change(api, url, "Blog", state=state)
        return
    change(api, url, "Blog", state="hidden")
    waited(31)
    answer(api, suggested(run(api))[url])


def stored(database) -> dict[str, str]:
    """What the library has: every address with the state that its passages carry."""
    found: dict[str, set[str]] = {}
    for point in database.points.values():
        payload = point["payload"]
        state = "hidden" if payload.get("hidden") else "outdated" if payload.get("withdrawn") else "current"
        found.setdefault(payload["source"], set()).add(state)
    return {source: " and ".join(sorted(states)) for source, states in found.items()}


def text_at(url: str) -> str:
    return library.get("Blog", url).text


def build_the_index_again(api, database) -> None:
    database.points.clear()
    restart()
    scrape(api)


class TestOneAddress:
    """An address is one article. A date or a counter in it does not make it another one."""

    def test_a_mark_stays_when_the_article_is_read_again(self, api, database, pages):
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "hidden")
        marks = database.marks(U1)
        scrape(api)
        assert database.marks(U1) == marks and marks[0]["hidden"] is True
        database.points.clear()  # the index is built again
        scrape(api)
        assert database.marks(U1) == marks

    def test_a_removed_article_is_left_out_and_counted(self, api, database, pages):
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "removed")
        assert scrape(api) == {**NOTHING_NEW, "discovered": 1, "skipped": 1, "removed": 1}
        assert not database.points

    def test_a_page_that_ends_earlier_now_has_another_text(self, api, database, pages):
        """All its passages are stored already, as a part of the longer one."""
        first = LONG[:1350]
        pages[U1] = f"{first:<1400}{OTHER}"
        scrape(api)
        passages = chunk_text(first)
        assert len(passages) == 3 < len(database.points) and chunk_text(pages[U1])[:3] == passages
        pages[U1] = first
        scrape(api)
        assert len(database.points) == 3
        assert library.get("Blog", U1).fingerprint == record.fingerprint(passages)

    @pytest.mark.parametrize("change_it", [changed, lambda text: text[:len(text) // 2]])
    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_a_mark_stays_when_the_article_changes(self, api, database, pages, state, change_it):
        pages[U1] = "\n\n".join(f"Rule {n}. Passwords expire every 90 days. " * 8 for n in range(8))
        scrape(api)
        assert len(database.points) > 3
        change(api, U1, "Blog", state=state, replaced_by="The handbook")
        marks = database.marks(U1)[0]
        pages[U1] = change_it(pages[U1])
        for _ in range(2):
            scrape(api)
            assert {json.dumps(m) for m in database.marks(U1)} == {json.dumps(marks)}
            entry, = listed(api).values()
            assert (entry["state"], entry["decided_by"], entry["left_behind"]) == (state, "person", 0)
            assert run(api)["reports"][0]["put_right"] == 0
        assert len(record.load()) == 1  # not one for each text

    def test_a_removed_article_stays_away_when_it_changes(self, api, database, pages):
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "removed")
        pages[U1] = changed(ARTICLE)
        assert (scrape(api)["removed"], len(database.points)) == (1, 0)

    @pytest.mark.parametrize("state, reason", [("current", None), ("hidden", "stored twice")])
    def test_other_decisions_are_about_one_text(self, api, database, pages, state, reason):
        pages[U1] = ARTICLE
        scrape(api)
        change(api, U1, "Blog", state="hidden", reason="stored twice")
        if state == "current":
            decide(api, "current")
        pages[U1] = changed(ARTICLE)
        scrape(api)
        assert stored(database) == {U1: "current"}
        entry = listed(api)[U1]
        assert (entry["state"], entry["decided_by"]) == ("current", "upload")  # nobody has seen this text

    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_whoever_is_asked_about_it_later_is_told_that_it_changed(self, api, pages, state):
        """What was written about the page need not be true of what it says now."""
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, state)
        waited(31)
        assert CHANGED not in suggested(run(api))[U1]["notes"]
        pages[U1] = changed(ARTICLE)
        scrape(api)
        found = suggested(run(api))[U1]
        assert found["propose"] == {"outdated": "hidden", "hidden": "removed"}[state] and CHANGED in found["notes"]

        decide(api, state)  # by somebody who has seen what is there now
        assert CHANGED not in suggested(run(api))[U1]["notes"]

    def test_an_answer_is_about_what_the_page_says_now(self, api, database, pages):
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "hidden")
        waited(31)
        pages[U1] = changed(ARTICLE)
        scrape(api)
        answer(api, suggested(run(api))[U1])
        assert not database.points
        pages[U1] = ARTICLE  # and what was said about this text earlier is over
        assert scrape(api)["removed"] == 1 and not database.points
        decide(api, "current")
        assert "91 days" in text_at(U1) and stored(database) == {U1: "current"}
        scrape(api)
        assert "90 days" in text_at(U1) and stored(database) == {U1: "current"}

    def test_a_decision_about_the_new_text_ends_the_earlier_one(self, api, database, pages):
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "hidden")
        pages[U1] = changed(ARTICLE)
        scrape(api)
        decide(api, "current")
        for text in (ARTICLE, changed(ARTICLE, 92)):
            pages[U1] = text
            scrape(api)
            run(api)
            assert stored(database) == {U1: "current"}

    @pytest.mark.parametrize("later", ["current", "outdated"])
    def test_the_last_answer_holds_when_an_earlier_text_is_back(self, api, database, pages, later):
        def now(days) -> tuple:
            pages[U1] = changed(ARTICLE, days)
            scrape(api)
            entry = listed(api)[U1]
            return entry["state"], (entry["replaced_by"] or {}).get("title")
        now(91)
        decide(api, "current")
        now(92)
        change(api, U1, "Blog", state="outdated", replaced_by="The handbook")
        assert now(91) == ("outdated", "The handbook")  # although somebody had kept this very text
        change(api, U1, "Blog", state=later, **({"replaced_by": "The wiki"} if later == "outdated" else {}))
        for days in 92, 93:
            assert now(days) == ((later, "The wiki") if later == "outdated" else (later, None))
        assert stored(database) == {U1: later}

    def test_one_that_was_kept_with_two_texts_stays_kept_with_both(self, api, pages):
        for first_time in True, False:
            for days in 90, 91:
                pages[U1] = changed(ARTICLE, days)
                scrape(api)
                if first_time:
                    decide(api, "current")
                entry = listed(api)[U1]
                assert (entry["state"], entry["decided_by"]) == ("current", "person")

    @pytest.mark.parametrize("state", ["outdated", "hidden", "removed"])
    def test_an_older_copy_of_the_page_does_not_bring_back_what_was_kept_before(self, api, database, pages, state):
        for days, said in (91, "hidden"), (91, "current"), (92, state):
            pages[U1] = changed(ARTICLE, days)
            scrape(api)
            decide(api, said)
        for days in 91, 92:
            pages[U1] = changed(ARTICLE, days)
            scrape(api)
            assert stored(database) == ({} if state == "removed" else {U1: state})
            assert U1 not in suggested(run(api)) or state == "outdated"

    def test_but_a_rule_does_not_overrule_who_kept_it(self, api, database, pages):
        """A run marked the article while its page said that it is out of date."""
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "current")
        pages[U1] = changed(ARTICLE)
        scrape(api)
        library.settle_now("Blog", U1, lambda _, was: was.then("outdated", "rule", reason="withdrawn"))
        assert stored(database) == {U1: "outdated"}
        pages[U1] = ARTICLE
        scrape(api)
        assert stored(database) == {U1: "current"}

    def test_a_long_name_is_looked_up_as_it_is_stored(self, api, database, pages):
        name = "Blog " * 80
        pages[U1] = ARTICLE
        scrape(api, name)
        change(api, U1, name[:300], state="hidden")
        pages[U1] = changed(ARTICLE)
        scrape(api, name)
        assert stored(database) == {U1: "hidden"} and "91 days" in library.get(name[:300], U1).text

    @pytest.mark.parametrize("later, holds", [("hidden", {U1: "hidden"}), ("removed", {})])
    def test_a_hidden_article_is_not_found_again_with_an_earlier_text(self, api, database, pages, later, holds):
        for days, state in (91, "current"), (92, "outdated"), (91, later):
            pages[U1] = changed(ARTICLE, days)
            scrape(api)
            decide(api, state)
        pages[U1] = changed(ARTICLE, 92)
        scrape(api)
        assert stored(database) == holds

    @pytest.mark.parametrize("before", [[(92, "outdated"), (91, "hidden")], [(92, "hidden"), (91, "outdated")], [(91, "hidden")]])
    @pytest.mark.parametrize("state", ["current", "outdated"])
    def test_whoever_finds_it_again_with_an_earlier_text_ends_what_hid_it(self, api, database, pages, state, before):
        for days, said in (91, "current"), *before, (92, state):
            pages[U1] = changed(ARTICLE, days)
            scrape(api)
            decide(api, said)
        for days in 91, 92:
            pages[U1] = changed(ARTICLE, days)
            scrape(api)
            assert stored(database) == {U1: state}

    @pytest.mark.parametrize("back", [ARTICLE, changed(ARTICLE)])
    @pytest.mark.parametrize("since", ["current", "outdated"])
    @pytest.mark.parametrize("state", ["hidden", "removed"])
    def test_nor_once_another_one_was_judged_there(self, api, database, pages, state, since, back):
        for text, said in (OTHER, "current"), (ARTICLE, state), (OTHER, since):
            pages[U1] = text
            scrape(api)
            decide(api, said)
        assert stored(database) == {U1: since}
        pages[U1] = back
        scrape(api)
        assert stored(database) == {U1: "hidden" if state == "hidden" else since}
        assert text_at(U1) == (back if state == "hidden" else OTHER).strip()

    def test_a_removed_article_that_is_stored_all_the_same_is_hidden_whatever_its_text(
            self, api, database, pages):
        pages[U1] = changed(ARTICLE)
        scrape(api)
        copy = database.copy()
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "removed")
        database.points = copy  # an old copy of the database is put back
        assert "is hidden now" in run(api)["reports"][0]["problems"][0]
        assert stored(database) == {U1: "hidden"}
        assert run(api)["reports"][0]["problems"] == []


class TestStoredInPart:
    @pytest.mark.parametrize("disk_is_full", [False, True])
    def test_the_decision_with_all_that_was_said_holds_for_the_new_text(
            self, api, database, pages, disk_is_full):
        pages[U1] = LONG
        scrape(api)
        change(api, U1, "Blog", state="outdated", required_for="Contract 7")
        change(api, U1, "Blog", state="outdated", required_for=None)
        answer(api, suggested(run(api))[U1], "keep")  # it is not to be hidden
        waited(5)
        before, = record.load().values()
        pages[U1] = LONG_2
        if disk_is_full:  # so the record cannot be written, and that is not needed
            with patch("forge.cleanup.record.write_json", side_effect=OSError(28, "No space left on device")):
                assert scrape(api)["failed"] == 0
        else:
            scrape_in_part(api, 3)
        assert U1 not in suggested(run(api))
        after, = record.load().values()
        assert after == before
        assert scrape(api)["failed"] == 0 and stored(database) == {U1: "outdated"}

    @pytest.mark.parametrize("fails", [(0,), (3, 4)])
    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_a_mark_is_lifted_from_all_of_it(self, api, database, pages, state, fails):
        pages[U1] = LONG
        scrape(api)
        decide(api, state)
        pages[U1] = LONG_2
        scrape_in_part(api, *fails)
        for text in (LONG_2, LONG):  # the rest of it is stored, or its earlier text is back
            before = database.copy()
            pages[U1] = text
            scrape(api)
            entry = listed(api)[U1]
            assert (entry["state"], entry["passages"], entry["left_behind"]) == (state, 5, 0)
            decide(api, "current")
            assert stored(database) == {U1: "current"} and text_at(U1) == text
            decide(api, state)
            database.points = before

    @pytest.mark.parametrize("fails, holds", [((3,), "hidden"), (range(5), "current")])
    def test_a_hidden_article_is_hidden_as_a_whole(self, api, database, pages, fails, holds):
        """Also where it still has passages of an earlier text that a person had called current."""
        pages[U1] = LONG
        scrape(api)
        decide(api, "current")
        pages[U1] = LONG_2
        scrape(api)
        library.settle_now("Blog", U1, lambda _, was: was.then("hidden", "rule", reason="withdrawn"))
        pages[U1] = LONG
        scrape(api)
        assert stored(database) == {U1: "current"}
        pages[U1] = LONG_2
        scrape_in_part(api, *fails)
        assert stored(database) == {U1: holds}  # nothing of the new text, so it is the earlier one still

    def test_what_is_left_of_a_hidden_text_stays_hidden(self, api, database, pages):
        """The page shows the text again that a person had kept, and not all of it could be stored."""
        pages[U1] = LONG
        scrape(api)
        decide(api, "current")
        pages[U1] = LONG_2
        scrape(api)
        library.settle_now("Blog", U1, lambda _, was: was.then("hidden", "rule", reason="withdrawn"))
        pages[U1] = LONG
        scrape_in_part(api, 3)
        assert stored(database) == {U1: "current and hidden"}
        assert all(p.get("hidden") for p in database.payloads(U1) if "forbids" in p["text"])

    def test_nobody_is_asked_to_remove_what_the_next_scrape_replaces(self, api, database, pages):
        pages[U1] = LONG
        scrape(api)
        pages[U1] = LONG_2
        scrape_in_part(api, 3)
        assert run(api)["suggestions"] == [] and listed(api)[U1]["left_behind"] == 0
        scrape(api)
        assert text_at(U1) == LONG_2 and len(database.points) == 5


class TestARemovalThatStopsHalfway:
    @pytest.mark.parametrize("fingerprints", [True, False])  # earlier versions of the program stored none
    def test_what_is_left_waits_until_the_backup_can_be_read(self, api, database, pages, fingerprints):
        pages[U1] = LONG
        scrape(api)
        if not fingerprints:
            for point in database.points.values():
                del point["payload"]["fingerprint"]
        change(api, U1, "Blog", state="hidden")
        waited(31)
        s = suggested(run(api))[U1]
        database.refuse = {"delete"}
        answer(api, s, status=503)
        database.refuse = set()
        for point_id in list(database.points)[:2]:
            del database.points[point_id]
        before = database.copy()
        path, = (record.FOLDER / "backups").iterdir()
        good = path.read_bytes()
        path.write_bytes(good[:-20])
        for _ in range(2):
            assert scrape(api)["removed"] == 1
            found = run(api)
            problem, = found["reports"][0]["problems"]
            assert "was not finished" in problem and "stays hidden" in problem and found["suggestions"] == []
            assert listed(api)[U1]["state"] == "removed" and database.copy() == before
        change(api, U1, "Blog", state="current", status=503)
        path.write_bytes(good)
        assert run(api)["reports"][0]["problems"] == [] and not database.points
        change(api, U1, "Blog", state="current")
        assert text_at(U1) == LONG


class TestTheSameArticleElsewhere:
    @pytest.mark.parametrize("restarted", [False, True])
    @pytest.mark.parametrize("moved", [False, True])
    @pytest.mark.parametrize("state", ["outdated", "hidden", "removed"])
    def test_a_decision_is_about_every_address(self, api, database, pages, state, moved, restarted):
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, state)
        if moved:
            del pages[U1]
        for text in (ARTICLE, changed(ARTICLE, 91), changed(ARTICLE, 92)):
            pages.update(dict.fromkeys((*pages, U2), text))
            if restarted:
                restart()
            found = scrape(api)
            assert (found["removed"] > 0) == (state == "removed")
            assert stored(database) == ({} if state == "removed" else {U1: state})
            run(api)
        entry, = listed(api).values()
        assert (entry["source"], entry["state"], entry["also_at"]) == (U1, state, [U2])

    def test_also_if_its_text_is_another_one_at_every_visit(self, api, database, pages):
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "removed")
        for days in range(90, 95):
            pages.update(dict.fromkeys((U1, U2), changed(ARTICLE, days)))
            assert scrape(api)["removed"] == 2 and not database.points
        del pages[U1]
        pages[U2] = changed(ARTICLE, 95)
        assert scrape(api)["removed"] == 1 and not database.points

    @pytest.mark.parametrize("reason, count", [("withdrawn", 0), ("stored twice", 1)])
    def test_that_it_was_stored_twice_is_about_one_copy(self, api, database, pages, reason, count):
        pages[U1] = ARTICLE
        scrape(api)
        text = [payload["text"] for payload in database.payloads(U1)]
        database.points.clear()
        restart()
        record.put(Decision(creator="Blog", source=U1, fingerprint=record.fingerprint(text), reason=reason,
                            history=(Step(state="removed", by="person", at="2026-11-02T10:00:00"),),
                            sketch=record.sketch(text), also_at=(U2,)))
        del pages[U1]
        pages[U2] = ARTICLE
        scrape(api)
        assert len(stored(database)) == count

    @pytest.mark.parametrize("state", ["hidden", "removed"])
    def test_once_it_is_back_it_is_an_article_like_any_other(self, api, database, pages, state):
        pages.update(dict.fromkeys((U1, U2), ARTICLE))
        scrape(api)
        decide(api, state)
        scrape(api)
        decide(api, "current")
        scrape(api)
        assert stored(database) == {U1: "current"}  # once
        assert listed(api)[U1]["also_at"] == []
        pages[U2] = changed(ARTICLE)
        scrape(api)
        assert stored(database) == {U1: "current", U2: "current"}

    @pytest.mark.parametrize("before, after", [
        (NOTICE, ARTICLE), (TEASER, LONG), (SHOP, DESK), (OVERVIEW, LONG)])
    @pytest.mark.parametrize("state", ["outdated", "hidden", "removed"])
    def test_another_article_at_that_address_is_stored(self, api, database, pages, state, before, after):
        """The page showed a notice or every article of the week, or nobody had written it yet, and
        somebody hid that text."""
        pages[U1] = before
        scrape(api)
        decide(api, state)
        pages[U2] = before
        scrape(api)
        assert U2 not in stored(database) and listed(api)[U1]["also_at"] == [U2]
        pages[U2] = after
        scrape(api)
        assert stored(database)[U2] == "current" and text_at(U2) == after.strip()

    def test_a_second_address_is_skipped_and_counted(self, api, database, pages):
        pages.update(dict.fromkeys((U1, U2), ARTICLE))
        found = scrape(api)
        assert stored(database) == {U1: "current"}
        assert found == {**NOTHING_NEW, "discovered": 2, "extracted": 1, "skipped": 1, "ingested": len(database.points)}

    def test_it_is_stored_there_once_the_first_one_is_gone(self, api, database, pages):
        pages.update(dict.fromkeys((U1, U2), ARTICLE))
        scrape(api)
        database.points.clear()  # somebody has deleted it
        del pages[U1]
        scrape(api)
        assert stored(database) == {U2: "current"}

    @pytest.mark.parametrize("first", ["current", "outdated"])
    def test_of_two_copies_the_one_that_was_judged_last_counts(self, api, database, pages, first):
        for address in U1, U2:
            pages[address] = ARTICLE
            scrape(api)
            restart()
        decide(api, first)
        decide(api, "hidden", U2)
        pages[U3] = ARTICLE
        scrape(api)
        assert stored(database) == {U1: first, U2: "hidden"}
        assert (listed(api)[U1]["also_at"], listed(api)[U2]["also_at"]) == ([], [U3])

    def test_what_another_creator_has_there_is_an_article_of_its_own(self, api, database, pages):
        pages.update(dict.fromkeys((U1, U2), ARTICLE))
        scrape(api)
        decide(api, "hidden")
        scrape(api)
        assert listed(api)[U1]["also_at"] == [U2]
        del pages[U1]
        pages[U2] = changed(ARTICLE)
        scrape(api, "Another")
        assert stored(database) == {U1: "hidden", U2: "current"}

    def test_a_text_that_has_moved_to_another_address_is_stored_there(self, api, database, pages):
        for texts in {U1: ARTICLE}, {U1: OTHER}, {U2: ARTICLE}:
            pages.update(texts)
            scrape(api)
        assert stored(database) == {U1: "current", U2: "current"} and text_at(U2) == ARTICLE.strip()

    @pytest.mark.parametrize("restarted", [False, True])
    def test_a_notice_at_a_hidden_page_says_nothing_about_other_pages(self, api, database, pages, restarted):
        pages.update({U1: ARTICLE, U3: OTHER})
        scrape(api)
        decide(api, "hidden")
        pages[U1] = NOTICE
        scrape(api)
        del pages[U1]
        pages[U3] = NOTICE
        if restarted:
            restart()
        for text in (NOTICE, OTHER):
            pages[U3] = text
            scrape(api)
            run(api)
            assert stored(database) == {U1: "hidden", U3: "current"}
        assert text_at(U3) == OTHER.strip()

    @pytest.mark.parametrize("state", ["hidden", "removed"])
    def test_a_page_keeps_its_article_while_it_shows_what_was_hidden_elsewhere(
            self, api, database, pages, state):
        pages.update({U1: NOTICE, U3: OTHER})
        scrape(api)
        decide(api, state)
        del pages[U1]
        pages[U3] = NOTICE
        for _ in range(2):
            scrape(api)
            run(api)
            assert stored(database)[U3] == "current" and text_at(U3) == OTHER.strip()
            assert listed(api)[U1]["also_at"] == []  # there is something else
            restart()
        pages[U3] = changed(ARTICLE)
        scrape(api)
        assert stored(database)[U3] == "current" and "91 days" in text_at(U3)

    def test_a_copy_that_is_stored_there_is_a_document_of_its_own(self, api, database, pages):
        pages[U1] = ARTICLE
        scrape(api)
        restart()
        pages[U2] = ARTICLE
        scrape(api)
        assert stored(database) == {U1: "current", U2: "current"}
        decide(api, "hidden")
        for text in (ARTICLE, changed(ARTICLE)):
            pages.update(dict.fromkeys((U1, U2), text))
            scrape(api)
            assert stored(database) == {U1: "hidden", U2: "current"}
            assert text_at(U2) == text.strip()  # it follows its page, also if the hidden one has that text
            assert listed(api)[U1]["also_at"] == []

    def test_one_that_somebody_wants_stays_one_when_the_index_is_built_again(self, api, database, pages):
        for address in U1, U2:
            pages[address] = ARTICLE
            scrape(api)
            restart()
        decide(api, "hidden")
        decide(api, "current", U2)
        database.points.clear()
        pages.update(dict.fromkeys((U1, U2), changed(ARTICLE)))
        scrape(api)
        assert stored(database) == {U1: "hidden", U2: "current"}

    @pytest.mark.parametrize("change_it", [lambda text: text, changed])
    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_the_decision_moves_if_only_another_address_is_left_when_the_index_is_built_again(
            self, api, database, pages, state, change_it):
        pages.update(dict.fromkeys((U1, U2), ARTICLE))
        scrape(api)
        decide(api, state)
        scrape(api)
        database.points.clear()
        restart()
        del pages[U1]
        pages[U2] = change_it(ARTICLE)
        scrape(api)
        run(api)
        assert stored(database) == {U2: state}
        entry, = listed(api).values()
        assert (entry["source"], entry["state"], entry["decided_by"]) == (U2, state, "person")
        assert entry["also_at"] == [U1]
        pages[U1] = pages[U2]
        scrape(api)
        assert stored(database) == {U2: state} and len(record.load()) == 1

    def test_only_so_many_addresses_are_noted(self, api, pages, monkeypatch):
        """A site can make a new address for every visitor."""
        monkeypatch.setattr(loading, "_MOST_ADDRESSES", 2)
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "hidden")
        pages.update({f"{U1}?visitor={n}": ARTICLE for n in range(4)})
        assert scrape(api)["ingested"] == 0
        assert listed(api)[U1]["also_at"] == [f"{U1}?visitor={n}" for n in range(2)]

    def test_noting_an_address_does_not_undo_what_somebody_decides_meanwhile(self, api, pages):
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "hidden")
        seen, = record.load().values()
        decide(api, "current")
        after, = record.load().values()
        record.amend(seen, also_at=(U2,))
        assert list(record.load().values()) == [after]

    def test_noting_an_address_does_not_make_an_older_decision_the_latest(self, api, pages):
        pages[U1] = ARTICLE
        scrape(api)
        change(api, U1, "Blog", state="hidden", reason="stored twice")
        pages[U1] = changed(ARTICLE)
        scrape(api)
        decide(api, "outdated")
        first, second = record.load().values()
        record.amend(first, also_at=(U2,))
        assert [d.key for d in record.load().values()] == [first.key, second.key]

    def test_that_a_copy_was_put_away_later_does_not_undo_what_was_said_about_the_article(self, api, database, pages):
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "hidden")
        judged, = record.load().values()
        record.put(judged.model_copy(update={"source": U2, "reason": "stored twice"}))
        pages[U3] = ARTICLE
        scrape(api)
        assert stored(database) == {U1: "hidden"} and listed(api)[U1]["also_at"] == [U3]

    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_a_record_that_is_made_again_from_the_marks_knows_the_article_too(self, api, database, pages, state):
        pages[U1] = LONG
        scrape(api)
        decide(api, state)
        (record.FOLDER / "decisions.json").unlink()
        run(api)
        pages.update({U2: LONG, U3: LONG_2})
        scrape(api)
        assert stored(database) == {U1: state, U3: "current"}
        assert "about 96% the same" in suggested(run(api))[U3]["evidence"]

    @pytest.mark.parametrize("state", ["outdated", "hidden", "removed"])
    def test_a_language_without_spaces_is_compared_too(self, api, database, pages, state):
        pages.update(dict.fromkeys((U1, U2), CHINESE))
        scrape(api)
        decide(api, state)
        scrape(api)
        del pages[U1]
        pages[U2] = CHINESE.replace("\u7eb8\u4e0a", "\u5899\u4e0a", 1)  # on the wall, in one of the rules
        scrape(api)
        assert U2 not in stored(database) and listed(api)[U1]["also_at"] == [U2]

    @pytest.mark.parametrize("elsewhere", ["hidden", "removed"])
    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_where_it_was_judged_before_that_holds(self, api, database, pages, state, elsewhere):
        """Even if somebody has kept another article there since."""
        pages.update({U1: changed(ARTICLE), U2: ARTICLE})
        scrape(api)
        decide(api, state)
        pages[U1] = OTHER
        scrape(api)
        decide(api, "current")
        decide(api, elsewhere, U2)
        pages[U1] = ARTICLE
        scrape(api)
        assert stored(database)[U1] == state and text_at(U1) == ARTICLE.strip()

    @pytest.mark.parametrize("theirs", [OTHER, OVERVIEW])
    @pytest.mark.parametrize("own", ["current", "outdated", "hidden"])
    @pytest.mark.parametrize("state", ["outdated", "hidden", "removed"])
    def test_another_article_stays_as_it_is_while_its_page_shows_that_one(
            self, api, database, pages, state, own, theirs):
        pages.update({U1: ARTICLE, U3: theirs})
        scrape(api)
        if own != "current":
            decide(api, own, U3)
        decide(api, state)
        pages[U3] = ARTICLE
        for _ in range(2):
            scrape(api)
            run(api)
            assert stored(database)[U3] == own and text_at(U3) == theirs.strip()
            restart()

    @pytest.mark.parametrize("own", ["outdated", "hidden"])
    def test_a_removed_one_is_not_stored_where_the_index_has_nothing_yet(self, api, database, pages, own):
        pages.update({U1: ARTICLE, U3: OTHER})
        scrape(api)
        decide(api, own, U3)
        decide(api, "removed")
        pages[U3] = ARTICLE
        build_the_index_again(api, database)
        assert not database.points
        pages[U3] = OTHER
        scrape(api)
        assert stored(database) == {U3: own}

    @pytest.mark.parametrize("state, own, holds", [
        ("outdated", "hidden", "hidden"), ("hidden", "outdated", "hidden"), ("outdated", "outdated", "outdated")])
    def test_what_goes_further_holds_when_the_index_is_built_again(self, api, database, pages, state, own, holds):
        pages.update({U1: ARTICLE, U3: OTHER})
        scrape(api)
        decide(api, own, U3)
        decide(api, state)
        del pages[U1]
        pages[U3] = ARTICLE
        build_the_index_again(api, database)
        assert stored(database) == {U3: holds}
        assert run(api)["reports"][0]["put_right"] == 0

    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_where_it_moves_to_it_is_the_latest_decision(self, api, database, pages, state):
        """Even if a person has kept another article there since."""
        pages.update({U1: ARTICLE, U2: OTHER})
        scrape(api)
        decide(api, state)
        decide(api, "outdated", U2)
        decide(api, "current", U2)
        del pages[U1]
        pages[U2] = ARTICLE
        build_the_index_again(api, database)
        assert stored(database) == {U2: state}
        for text in changed(ARTICLE), LONG:
            pages[U2] = text
            scrape(api)
            assert stored(database) == {U2: state} and text_at(U2) == text.strip()

    def test_a_part_of_a_copy_is_completed_and_asked_about(self, api, database, pages):
        """It was stored before anybody judged the article, and not all of it."""
        pages[U1] = LONG
        scrape(api)
        restart()
        pages[U2] = LONG
        scrape_in_part(api, 1, 2, 3, 4)
        decide(api, "removed")
        assert suggested(run(api))[U2]["found_by"] == "earlier decision"
        scrape(api)
        assert stored(database) == {U2: "current"} and text_at(U2) == LONG
        assert suggested(run(api))[U2]["found_by"] == "earlier decision"

    def test_one_whose_decision_has_moved_on_keeps_its_marks(self, api, database, pages):
        """Two scrapes at once, after the index was built again: this one stored it, and the other gave
        the decision to another address in the meantime."""
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "hidden")
        decision, = record.load().values()
        record.amend(decision, source=U2, also_at=(U1,))
        pages[U1] = changed(ARTICLE)
        scrape(api)
        assert stored(database) == {U1: "hidden"} and "91 days" in text_at(U1)
        run(api)
        assert stored(database) == {U1: "hidden"}
        assert listed(api)[U1]["state"] == "hidden"

    def test_the_copy_that_is_to_stay_is_there_when_the_index_is_built_again(self, api, database, pages):
        for address in U1, U2:
            pages.clear()
            pages[address] = ARTICLE
            scrape(api)
            restart()
        change(api, U1, "Blog", state="hidden", reason="stored twice", replaced_by={"creator": "Blog", "source": U2})
        pages[U1] = ARTICLE  # which was read longer ago, so it is read first
        build_the_index_again(api, database)
        assert stored(database) == {U1: "hidden", U2: "current"}

    @pytest.mark.parametrize("before, after", [("outdated", "hidden"), ("hidden", "outdated"), ("hidden", "current")])
    def test_a_decision_counts_while_another_address_looks_for_it(self, api, database, pages, before, after):
        """Its text has changed since, so the new decision takes the place of the one that was found."""
        pages.update(dict.fromkeys((U1, U2), ARTICLE))
        scrape(api)
        decide(api, before)
        scrape(api)
        pages.update(dict.fromkeys((U1, U2), changed(ARTICLE)))
        look = loading._judged_elsewhere

        def and_then(article):
            found = look(article)
            if article.source == U2 and record.about("Blog", U1)[-1].state == before:
                library.settle_now("Blog", U1, lambda _, decision: decision.then(after, "person"))
            return found
        with patch.object(loading, "_judged_elsewhere", side_effect=and_then):
            scrape(api)
        assert stored(database) == {U1: after}
        scrape(api)
        assert stored(database) == {U1: after}

    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_a_decision_in_the_middle_of_a_scrape_counts(self, api, database, pages, state):
        pages[U1] = ARTICLE
        scrape(api)
        pages[U2] = ARTICLE
        look = loading.for_article

        def and_then(creator, url, *more, **fields):
            found = look(creator, url, *more, **fields)
            if url == U2:
                decide(api, state)
            return found
        with patch.object(loading, "for_article", side_effect=and_then):
            scrape(api)
        scrape(api)
        assert stored(database) == {U1: state}


def say(api, what) -> None:
    """Answer about the hidden article at U1, which the list offers to remove, or change what was decided."""
    offered = suggested(run(api))[U1]
    assert offered["propose"] == "removed" and CHANGED in offered["notes"]
    if isinstance(what, dict):
        change(api, U1, "Blog", **what)
    else:
        answer(api, offered, what)


GOES_ON = ["accept", "keep", {"reason": "withdrawn"}, {"replaced_by": "Our guide for 2026"},
           {"state": "hidden", "reason": "no longer applies"}, {"state": "outdated"}]


def asked_for_its_address(api, url, much="100%") -> dict:
    """The question about *url*, which has the text that an address showed when that was decided about."""
    found = suggested(run(api))[url]
    assert (found["propose"], found["found_by"], found["certain"]) == ("outdated", "earlier decision", False)
    assert f"about {much} the same as one whose address was" in found["evidence"] and U1 in found["evidence"]
    return found


class TestAnAnswerOnceThePageShowsAnotherArticle:
    """It is about the page. The article that was judged stays judged. Whether the other one was meant
    too cannot be told, so it is found where else it is, and a run asks."""

    @pytest.fixture
    def moved_on(self, api, pages):
        """The old guide was hidden, and its address leads to the new one by now."""
        pages[U1] = OLD_GUIDE
        scrape(api)
        decide(api, "hidden")
        pages[U1] = NEW_GUIDE
        scrape(api)
        waited(31)

    @pytest.mark.parametrize("seen_before", [False, True])
    @pytest.mark.parametrize("what", [*GOES_ON, {"state": "current"}])
    def test_the_one_that_was_judged_is_not_found_elsewhere(self, api, database, pages, what, seen_before):
        pages[U1] = OLD_GUIDE
        scrape(api)
        decide(api, "hidden")
        if seen_before:
            pages[U2] = OLD_GUIDE
            scrape(api)
        pages[U1] = NEW_GUIDE
        scrape(api)
        waited(31)
        say(api, what)
        assert listed(api)[U1]["also_at"] == []  # which the new one was not
        pages[U2] = OLD_GUIDE
        for _ in range(2):
            scrape(api)
            run(api)
            # Its own address has something else, so it is there now, where it can be brought back.
            assert stored(database)[U2] == "hidden" and text_at(U2) == OLD_GUIDE.strip()
            assert listed(api)[U2]["also_at"] == [U1]
            restart()
        decide(api, "current", U2)
        scrape(api)
        assert stored(database)[U2] == "current"

    @pytest.mark.parametrize("there_already", [False, True])
    @pytest.mark.parametrize("what", GOES_ON)
    def test_the_new_one_is_found_at_its_own_address(self, api, database, pages, moved_on, what, there_already):
        def is_found():
            asked_for_its_address(api, U3)
            assert stored(database)[U3] == "current"
        if there_already:
            pages[U3] = NEW_GUIDE
            scrape(api)
        say(api, what)
        pages[U3] = NEW_GUIDE
        scrape(api)
        is_found()
        build_the_index_again(api, database)
        is_found()

    @pytest.mark.parametrize("what", ["accept", "keep"])
    def test_what_is_said_about_that_one_holds(self, api, database, pages, moved_on, what):
        say(api, "accept")
        pages[U3] = NEW_GUIDE
        scrape(api)
        answer(api, asked_for_its_address(api, U3), what)
        state = "current" if what == "keep" else "outdated"
        for _ in range(2):
            assert stored(database) == {U3: state}
            assert "outdated" not in {s["propose"] for s in run(api)["suggestions"]}
            build_the_index_again(api, database)

    @pytest.mark.parametrize("step", ["removed", "back"])
    def test_the_next_step_is_offered_for_one_that_was_only_outdated_itself(self, api, database, pages, step):
        """Its page was hidden while that showed another one, and shows it again now."""
        pages.update({U1: OLD_GUIDE, U3: OTHER})
        scrape(api)
        decide(api, "outdated")
        pages[U1] = NEW_GUIDE
        scrape(api)
        change(api, U1, "Blog", state="hidden", replaced_by={"creator": "Blog", "source": U3})
        pages[U1] = OLD_GUIDE
        scrape(api)
        assert stored(database) == {U1: "hidden", U3: "current"}
        waited(31)
        if step == "back":  # because nothing stands in for it any more
            decide(api, "hidden", U3)
        s = suggested(run(api))[U1]
        assert s["propose"] == step
        answer(api, s)
        assert stored(database).get(U1) == (None if step == "removed" else "outdated")
        assert U1 not in suggested(run(api))

    @pytest.mark.parametrize("answers", [["current"], ["hidden", "current"]])
    def test_whoever_lets_it_in_means_that_one(self, api, database, pages, answers):
        """Also if it was judged at another address."""
        pages[U1] = OLD_GUIDE
        scrape(api)
        decide(api, "hidden")
        for url in U1, U3:
            pages[url] = NEW_GUIDE
            scrape(api)
        decide(api, "hidden", U3)
        for state in answers:
            decide(api, state)
        del pages[U3]
        scrape(api)  # so the other address was read longer ago, and comes first
        pages[U3] = NEW_GUIDE
        for _ in range(2):
            assert stored(database) == {U1: "current", U3: "hidden"}
            build_the_index_again(api, database)

    @pytest.mark.parametrize("noted", [False, True])
    @pytest.mark.parametrize("back", [ARTICLE, changed(ARTICLE)])
    @pytest.mark.parametrize("state", ["outdated", "hidden", "removed"])
    def test_whoever_answers_about_one_that_was_judged_there_before_means_that(
            self, api, database, pages, state, back, noted):
        """Its page has shown a notice since, and somebody hid that."""
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "outdated")
        if noted:
            pages[U2] = ARTICLE
            scrape(api)
            del pages[U2]
        pages[U1] = NOTICE
        scrape(api)
        decide(api, "hidden")
        pages[U1] = back
        scrape(api)
        assert stored(database) == {U1: "hidden"} and text_at(U1) == back.strip()
        decide(api, state)
        assert listed(api)[U1]["also_at"] == ([U2] if noted else [])
        pages[U2] = back
        for _ in range(2):
            scrape(api)
            run(api)
            assert stored(database) == ({} if state == "removed" else {U1: state})
        pages[U1] = NOTICE  # which goes by its own decision, so the article is only at the other address now
        scrape(api)
        assert stored(database) == ({} if state == "removed" else {U1: "hidden", U2: state})

    @pytest.mark.parametrize("then", ["current", "outdated"])
    @pytest.mark.parametrize("first", ["current", "outdated", "hidden"])
    def test_what_was_said_about_the_notice_stays_for_when_that_is_back(self, api, database, pages, first, then):
        for text, said in (ARTICLE, first), (NOTICE, "hidden"), (changed(ARTICLE), then):
            pages[U1] = text
            scrape(api)
            decide(api, said)
        for text, holds in (NOTICE, "hidden"), (changed(ARTICLE), then):
            pages[U1] = text
            scrape(api)
            assert stored(database) == {U1: holds}
            assert not [s for s in run(api)["suggestions"] if s["propose"] == "outdated"]

    def test_whoever_lets_that_one_in_frees_its_other_addresses(self, api, database, pages):
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "outdated")
        pages[U2] = ARTICLE
        scrape(api)
        assert listed(api)[U1]["also_at"] == [U2]
        del pages[U2]
        for text, said in (NOTICE, "hidden"), (ARTICLE, "current"), (ARTICLE, "outdated"):
            pages[U1] = text
            scrape(api)
            decide(api, said)
        pages[U2] = changed(ARTICLE)
        scrape(api)
        assert stored(database) == {U1: "outdated", U2: "current"}

    @pytest.mark.parametrize("state", ["hidden", "removed"])
    def test_but_not_if_somebody_had_kept_that(self, api, database, pages, state):
        for text, said in (ARTICLE, "current"), (NOTICE, "hidden"), (changed(ARTICLE), state):
            pages[U1] = text
            scrape(api)
            decide(api, said)
        pages[U2] = changed(ARTICLE)
        scrape(api)
        assert stored(database)[U2] == "current"
        asked_for_its_address(api, U2)

    def test_nor_if_the_last_one_like_it_was_kept(self, api, database, pages):
        """It is between that one and one that was hidden earlier: about 85% the same as each."""
        def page(new: int) -> str:
            """The first so many of its rules are new."""
            return " ".join(f"Guard {n} asks for the badge at every door." for n in range(1, new + 1)) + (
                LONG[LONG.index(f" Rule {new + 1} "):])
        for text, said in (LONG, "hidden"), (page(12), "current"), (NOTICE, "hidden"), (page(6), "hidden"):
            pages[U1] = text
            scrape(api)
            decide(api, said)
        pages[U2] = page(6)
        scrape(api)
        assert stored(database)[U2] == "current"
        asked_for_its_address(api, U2)

    @pytest.mark.parametrize("state", ["current", "hidden"])
    def test_an_answer_about_it_ends_an_earlier_one_that_was_about_the_page(self, api, database, pages, state):
        for text, said in (ARTICLE, "hidden"), (LONG, "outdated"), (ARTICLE, "hidden"), (LONG_2, state):
            pages[U1] = text
            scrape(api)
            decide(api, said)
        pages[U1] = LONG
        scrape(api)
        assert stored(database) == {U1: state}
        if state == "current":
            assert not run(api)["suggestions"]
            return
        pages[U2] = LONG_2  # and that answer was about the page as well
        scrape(api)
        assert stored(database) == {U1: "hidden", U2: "current"}
        asked_for_its_address(api, U2)

    def test_each_goes_by_the_answer_that_was_given_when_the_page_showed_it(self, api, database, pages, moved_on):
        decide(api, "hidden")
        pages[U1] = OTHER
        scrape(api)
        decide(api, "outdated")
        for text, state in (NEW_GUIDE, "hidden"), (OLD_GUIDE, "hidden"), (OTHER, "outdated"):
            pages[U1] = text
            scrape(api)
            assert stored(database) == {U1: state}
        pages[U1] = LONG  # and one that the page never showed by the last one of all
        scrape(api)
        assert stored(database) == {U1: "outdated"} and len(record.load()) == 3

    @pytest.mark.parametrize("said, text", [("outdated", OTHER), ("current", OTHER.replace("five", "six"))])
    def test_a_link_that_is_followed_is_no_new_answer(self, api, database, pages, said, text):
        """What replaced the first article is stored after somebody answered about the second one."""
        pages[U1] = ARTICLE
        scrape(api)
        change(api, U1, "Blog", state="hidden", replaced_by="SP 800-171 Rev. 3")
        pages[U1] = OTHER
        scrape(api)
        decide(api, said)
        pages[U1] = ARTICLE
        scrape(api)
        upload(api, R3, "r3.txt", "Blog")
        run(api)
        assert listed(api)[U1]["replaced_by"]["source"] == "r3.txt"
        pages[U1] = text
        scrape(api)
        assert stored(database)[U1] == said

    def test_with_a_third_of_it_replaced_it_is_another_one(self, api, database, pages):
        pages[U1] = LONG
        scrape(api)
        decide(api, "hidden")
        pages[U1] = f"{OTHER}{LONG[LONG.index('Rule 12'):]}"
        scrape(api)
        judged, = record.load().values()
        assert 0.5 < library.in_common(library.get("Blog", U1), judged) < 0.8
        decide(api, "current")
        pages[U1] = LONG
        scrape(api)
        assert stored(database) == {U1: "hidden"}

    @pytest.mark.parametrize("state", ["current", "outdated"])
    def test_what_is_still_there_of_the_old_one_is_no_part_of_the_new_one(self, api, database, pages, state):
        """Not all of that could be stored, so nothing was replaced yet."""
        pages[U1] = LONG
        scrape(api)
        decide(api, "hidden")
        pages[U1] = LONG.replace("lock the screen", "water the plants")
        scrape_in_part(api, 0, 1)
        assert "Rule 40 says to lock" in text_at(U1) and "Rule 40 says to water" in text_at(U1)
        decide(api, state)
        scrape(api)
        assert stored(database) == {U1: state}
        pages.update({U1: LONG, U2: LONG})
        scrape(api)
        assert stored(database) == {U1: "hidden"}  # as somebody has said about this one

    def test_what_an_earlier_version_stored_bit_by_bit_is_one_text(self, api, database, pages):
        """It did not store whose text a passage is from."""
        pages[U1] = LONG
        scrape(api)
        for n, point in enumerate(database.points.values()):
            del point["payload"]["fingerprint"]
            point["payload"]["ingested_at"] = f"2026-11-0{n + 1}T10:00:00+00:00"
        decide(api, "hidden")
        pages[U2] = LONG_2
        scrape(api)
        assert stored(database)[U2] == "current"
        assert "about 96% the same" in suggested(run(api))[U2]["evidence"]

    def test_it_is_not_asked_about_if_it_is_known_to_have_replaced_the_old_one(self, api, database, pages):
        pages.update({U1: OLD_GUIDE, U3: NEW_GUIDE})
        scrape(api)
        change(api, U1, "Blog", state="hidden", replaced_by={"creator": "Blog", "source": U3})
        restart()
        pages[U1] = NEW_GUIDE
        scrape(api)
        waited(31)
        say(api, "accept")
        scrape(api)
        assert stored(database) == {U3: "current"} and not run(api)["suggestions"]

    def test_nor_does_a_second_answer_judge_it(self, api, database, pages, moved_on):
        say(api, "keep")
        change(api, U1, "Blog", reason="withdrawn")
        pages[U1] = NEW_GUIDE.replace("the same day", "the next day")
        scrape(api)
        change(api, U1, "Blog", replaced_by="The handbook")
        assert len(record.load()) == 2  # about the old guide, and about the page
        pages[U3] = pages[U1]
        scrape(api)
        assert stored(database) == {U1: "hidden", U3: "current"}
        asked_for_its_address(api, U3)

    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_what_a_run_goes_on_with_is_about_the_page_too(self, api, database, pages, state):
        """Somebody accepts that the outdated article is hidden, whatever its page shows by now."""
        pages[U1] = OLD_GUIDE
        scrape(api)
        decide(api, "outdated")
        pages[U1] = NEW_GUIDE
        scrape(api)
        found = suggested(run(api))[U1]
        assert found["propose"] == "hidden" and CHANGED in found["notes"]
        answer(api, found, "accept" if state == "hidden" else "keep")
        pages.update({U2: OLD_GUIDE, U3: NEW_GUIDE})
        scrape(api)
        assert stored(database) == {U1: state, U2: "outdated", U3: "current"}
        asked_for_its_address(api, U3)

    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_a_person_can_let_the_new_one_in(self, api, database, pages, state):
        pages[U1] = OLD_GUIDE
        scrape(api)
        decide(api, state)
        pages[U1] = NEW_GUIDE
        scrape(api)
        decide(api, "current")
        for text in NEW_GUIDE, NEW_GUIDE.replace("the same day", "the next day"):
            pages[U1] = text
            scrape(api)
            assert stored(database) == {U1: "current"} and not run(api)["suggestions"]
        for text in OLD_GUIDE, changed(OLD_GUIDE):  # what was kept was another article
            pages[U1] = text
            scrape(api)
            assert stored(database) == {U1: state} and text_at(U1) == text.strip()

    @pytest.mark.parametrize("state", ["outdated", "hidden", "removed"])
    def test_one_that_has_only_much_of_the_old_one_is_asked_about(self, api, database, pages, state):
        for text, said in (OTHER, "current"), (LONG, state), (OTHER, "current"):
            pages[U1] = text
            scrape(api)
            decide(api, said)
        pages[U1] = LONG[LONG.index("Rule 12"):]
        scrape(api)
        assert stored(database) == {U1: "current"}
        found = suggested(run(api))[U1]
        assert (found["propose"], found["found_by"]) == ("outdated", "earlier decision")
        about, on = "marked as outdated" if state == "outdated" else state, listed(api)[U1]["decided_at"][:10]
        assert found["evidence"].endswith(f"% the same as an earlier one at this address, which was {about} on {on}.")

    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_until_somebody_answers_it_is_left_out_elsewhere(self, api, database, pages, state):
        """Its page still goes by that decision."""
        pages[U1] = OLD_GUIDE
        scrape(api)
        decide(api, state)
        pages[U1] = NEW_GUIDE
        pages[U2] = OLD_GUIDE
        scrape(api)
        assert stored(database) == {U1: state} and listed(api)[U1]["also_at"] == [U2]
        decide(api, "current")
        scrape(api)
        assert stored(database) == {U1: "current", U2: state}
        pages[U1] = OLD_GUIDE  # which is there now, so this address keeps what it has
        scrape(api)
        assert stored(database) == {U1: "current", U2: state} and text_at(U1) == NEW_GUIDE.strip()

    def test_a_page_that_was_removed_stays_away_with_any_text(self, api, database, pages):
        """On the day of the answer it showed a notice."""
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, "hidden")
        pages[U1] = NOTICE
        scrape(api)
        waited(31)
        say(api, "accept")
        for text in ARTICLE, changed(ARTICLE), OTHER:
            pages[U1] = text
            assert scrape(api)["removed"] == 1 and not database.points

    def test_what_was_removed_is_listed_by_the_title_that_it_had(self, api, pages, monkeypatch):
        monkeypatch.setattr(blog_scraper, "extract_article", lambda url: {
            "url": url, "title": pages[url].split(".")[0], "text": pages[url]})
        pages[U1] = OLD_GUIDE
        scrape(api)
        decide(api, "hidden")
        pages[U1] = NEW_GUIDE
        scrape(api)
        waited(31)
        for _ in range(2):
            assert listed(api)[U1]["title"] == "Our guide for 2026"
            if listed(api)[U1]["state"] == "hidden":
                say(api, "accept")
        assert listed(api)[U1]["state"] == "removed"

    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_small_changes_can_add_up_to_another_article(self, api, database, pages, state):
        """Its other address still shows the first text."""
        rules = [f"Rule {n} says to lock the screen before lunch." for n in range(1, 21)]
        pages.update(dict.fromkeys((U1, U2), " ".join(rules)))
        scrape(api)
        decide(api, state)
        for month in range(1, 9):
            for n in range(2 * month - 2, 2 * month):
                rules[n] = f"Since month {month} the guards ask for badge {n * 7} at every one of the {n + 3} doors."
            pages[U1] = " ".join(rules)
            scrape(api)
            if month in (3, 6):
                change(api, U1, "Blog", state=state, reason="no longer applies")
            run(api)
            assert stored(database).get(U2, state) == state and stored(database)[U1] == state


class TestAnArticleThatNobodyJudged:
    """It is stored where it is, as current. If it has much of one that was judged, a person is asked."""

    @pytest.mark.parametrize("restarted", [False, True])
    @pytest.mark.parametrize("new_one_first", [False, True])
    @pytest.mark.parametrize("state", ["outdated", "hidden", "removed"])
    def test_an_old_address_can_lead_to_it(self, api, database, pages, state, new_one_first, restarted):
        pages[U1] = OLD_GUIDE
        scrape(api)
        if new_one_first:
            pages[U2] = NEW_GUIDE
            scrape(api)
        decide(api, state)
        pages.update(dict.fromkeys((U1, U2), NEW_GUIDE))
        holds = {U2: "current"} if state == "removed" else {U1: state, U2: "current"}
        for _ in range(2):
            if restarted:
                restart()
            scrape(api)
            run(api)
            assert stored(database) == holds and text_at(U2) == NEW_GUIDE.strip()
        build_the_index_again(api, database)
        assert stored(database) == holds and text_at(U2) == NEW_GUIDE.strip()
        assert listed(api)[U1]["also_at"] == []

    @pytest.mark.parametrize("last, holds", [(LONG_2, "hidden"), (LONG, "current")])
    def test_what_was_said_last_about_nearly_this_text_counts(self, api, database, pages, last, holds):
        said = {LONG: "current", LONG_2: "hidden", OTHER: "current"}
        for text in LONG, LONG_2, last, OTHER:
            pages[U1] = text
            scrape(api)
            decide(api, said[text])
        pages[U1] = LONG_2.replace("Rule 1 says", "Rule 1 demands")
        scrape(api)
        assert stored(database) == {U1: holds} and not run(api)["suggestions"]

    def test_a_page_that_always_shows_the_latest_one_says_nothing_about_them(self, api, database, pages):
        latest = "https://blog.example.com/latest"
        pages[latest] = NOTICE
        scrape(api)
        decide(api, "hidden", latest)
        for address, text in (U1, ARTICLE), (U2, NEW_GUIDE):
            pages[address] = pages[latest] = text
            scrape(api)
            assert stored(database)[address] == "current" and text_at(address) == text.strip()
        build_the_index_again(api, database)
        assert stored(database) == {latest: "hidden", U1: "current", U2: "current"}

    def test_one_that_has_moved_is_stored_although_the_note_at_its_old_address_was_hidden(self, api, database, pages):
        for text in ARTICLE, MOVED:
            pages[U1] = text
            scrape(api)
        decide(api, "hidden")
        pages[U2] = ARTICLE
        scrape(api)
        assert stored(database) == {U1: "hidden", U2: "current"} and text_at(U2) == ARTICLE.strip()

    @pytest.mark.parametrize("state", ["hidden", "removed"])
    def test_a_notice_that_every_page_showed_says_nothing_about_them_later(self, api, database, pages, state):
        pages[U1] = NOTICE
        scrape(api)
        decide(api, state)
        pages[U3] = NOTICE
        scrape(api)
        assert listed(api)[U1]["also_at"] == [U3]
        for backup in (record.FOLDER / "backups").glob("*"):  # a person can delete them
            backup.unlink()
        del pages[U1]
        pages[U3] = OTHER
        build_the_index_again(api, database)
        assert stored(database) == {U3: "current"}

    @pytest.mark.parametrize("says, holds", [
        ("keep", {U1: "hidden", U2: "current"}), ("accept", {U1: "hidden", U2: "outdated"}), (None, {U1: "hidden"})])
    def test_a_person_is_asked_about_another_copy_of_what_was_hidden(self, api, database, pages, says, holds):
        """Its very text was judged, so without an answer it is left out when the index is built again."""
        for address in U1, U2:
            pages[address] = ARTICLE
            scrape(api)
            restart()
        decide(api, "hidden")
        found = suggested(run(api))[U2]
        assert (found["propose"], found["found_by"]) == ("outdated", "earlier decision")
        assert found["evidence"].startswith("This text is about 100% the same as an article that was hidden on ")
        assert found["evidence"].endswith(f": {U1}")
        if says:
            answer(api, found, says)
        build_the_index_again(api, database)
        assert stored(database) == holds
        assert U2 not in suggested(run(api)) or says == "accept"  # which is to be hidden next

    @pytest.mark.parametrize("still_there", [False, True])
    @pytest.mark.parametrize("state", ["outdated", "hidden", "removed"])
    def test_a_changed_text_at_an_address_that_nobody_has_seen_is_asked_about(
            self, api, database, pages, state, still_there):
        """The old address can lead to a new edition, and most of that can be the same."""
        pages[U1] = ARTICLE
        scrape(api)
        decide(api, state)
        pages[U1] = changed(ARTICLE)
        if not still_there:  # it changed first, and moved later
            scrape(api)
            del pages[U1]
            restart()
        pages[U2] = changed(ARTICLE)
        scrape(api)
        assert stored(database)[U2] == "current"
        found = suggested(run(api))[U2]
        assert (found["propose"], found["found_by"], found["certain"]) == ("outdated", "earlier decision", False)
        assert U1 in found["evidence"]
        answer(api, found, "keep")
        pages[U2] = changed(ARTICLE, 92)  # and that is still what was kept
        scrape(api)
        assert stored(database)[U2] == "current" and U2 not in suggested(run(api))

    @pytest.mark.parametrize("kept_first", [False, True])
    @pytest.mark.parametrize("state", ["outdated", "hidden", "removed"])
    def test_a_text_that_was_judged_since_is_asked_about_where_nearly_that_was_kept(
            self, api, database, pages, state, kept_first):
        pages.update({U1: ARTICLE, U2: changed(ARTICLE)})
        scrape(api)
        if kept_first:
            decide(api, "current", U2)
        decide(api, state)
        if not kept_first:  # by somebody who was told what was said about the other one
            answer(api, suggested(run(api))[U2], "keep")
        assert U2 not in suggested(run(api))
        pages[U2] = ARTICLE
        scrape(api)
        assert stored(database)[U2] == "current"
        found = suggested(run(api))
        assert (U2 in found) == kept_first
        if kept_first:
            assert found[U2]["evidence"].startswith("This text is about 100% the same as an article that was ")
            assert found[U2]["evidence"].endswith(f": {U1}")
            answer(api, found[U2], "keep")
            pages[U2] = changed(ARTICLE, 92)
            scrape(api)
            assert stored(database)[U2] == "current" and U2 not in suggested(run(api))

    def test_a_decision_about_a_file_stays_with_the_file(self, api, database, pages):
        upload(api, SHOP, "shop.txt", "Blog")
        change(api, "shop.txt", "Blog", state="hidden")
        database.points.clear()
        pages[U1] = SHOP
        scrape(api)
        assert stored(database) == {U1: "current"}
        assert upload(api, SHOP, "shop.txt", "Blog").json()["state"] == "hidden"
        assert stored(database) == {U1: "current", "shop.txt": "hidden"}
        assert listed(api)["shop.txt"]["also_at"] == []


class TestWhatIsKeptToCompare:
    @staticmethod
    def share(one: str, other: str) -> float:
        return record.share(*(record.sketch(chunk_text(text)) for text in (one, other)))

    def test_it_tells_how_much_of_the_longer_text_is_in_the_other_one(self):
        assert self.share(LONG, LONG) == 1
        assert 0.25 < self.share(TEASER, LONG) == self.share(LONG, TEASER) < 0.4
        assert self.share(LONG_2, LONG) > 0.95
        assert self.share(OTHER, LONG) < 0.1 and self.share(SHOP, DESK) < 0.3
        assert self.share("Moved.", "Moved.") == 1 and self.share("Moved.", LONG) == 0

    def test_where_the_text_is_cut_does_not_matter(self):
        assert self.share(LONG, f"A new first line. {LONG}") > 0.97

    @pytest.mark.parametrize("much", [0.3, 0.5, 0.8, 0.95])
    @pytest.mark.parametrize("words", [150, 1000, 8000])
    def test_of_a_long_text_a_sample_is_enough(self, words, much):
        rng = random.Random(f"{words} {much}")
        def word() -> str:
            return "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(2, 11)))
        old = [word() for _ in range(words)]
        start = int(words * much)
        new = old[:start] + [word() for _ in range(words - start)]
        assert self.share(" ".join(new), " ".join(old)) == pytest.approx(much, abs=0.1)
        assert len(record.sketch(chunk_text(" ".join(old)))) <= 2048

    def test_the_text_is_not_in_it(self):
        kept = record.sketch(chunk_text(LONG))
        assert set(kept) <= set("0123456789abcdef")

    def test_half_a_character_counts_as_what_is_stored_for_it(self):
        assert record.sketch(["a \ud83d b"]) == record.sketch(["a ? b"])


class TestARecordThatCannotBeRead:
    @pytest.mark.parametrize("lost", [False, True])
    def test_nothing_is_stored(self, api, database, pages, monkeypatch, lost):
        pages[U1] = ARTICLE
        monkeypatch.setattr(blog_scraper, "extract_article", lambda url: pytest.fail("no page may be read"))
        if lost:
            (record.FOLDER / "backups").mkdir(parents=True)
            (record.FOLDER / "backups" / "2026-11-02T100000-0123456789ab.jsonl.gz").write_bytes(b"")
        else:
            record.FOLDER.mkdir()
            (record.FOLDER / "decisions.json").write_text("{")
        reply = ask_to_scrape(api)
        detail = reply.json()["detail"]
        assert reply.status_code == 503 and "decisions.json" in detail and "Nothing was stored" in detail
        assert not database.points

    def test_one_that_breaks_during_a_scrape_ends_it_and_the_reply_says_what_happened(
            self, api, database, pages, monkeypatch):
        pages.update({U1: ARTICLE, U3: OTHER})
        extract = blog_scraper.extract_article

        def and_break(url):
            if url == U3:
                record.FOLDER.mkdir()
                (record.FOLDER / "decisions.json").write_text("{")
            return extract(url)
        monkeypatch.setattr(blog_scraper, "extract_article", and_break)
        reply = ask_to_scrape(api)
        detail = reply.json()["detail"]
        assert reply.status_code == 503 and "decisions.json" in detail
        assert "Nothing was stored" not in detail and "stays" in detail
        assert set(stored(database)) == {U1}

    def test_search_goes_on(self, api, pages):
        pages[U1] = ARTICLE
        scrape(api)
        record.FOLDER.mkdir()
        (record.FOLDER / "decisions.json").write_text("{")
        assert [r["source"] for r in search(api)][:1] == [U1]
