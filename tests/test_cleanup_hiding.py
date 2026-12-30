"""Stage 3 of the data clean-up, hiding: the check before it, what stops it, and coming back."""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from forge import config
from forge.api.routes import proxy
from forge.cleanup import library, record, rules, suggestions, trial
from forge.cleanup import run as cleanup_run
from forge.cleanup.record import Replacement
from forge.core import qdrant_client
from forge.core.errors import BackendUnavailable
from tests.cleanup_api import (
    OLD, answer, ask_chat, change, decided, finished, listed, marked, run, search, suggested, upload,
)
from tests.memory_qdrant import vector
from tests.nist_forms import address, fips, withdrawn

NEWER = {"creator": "HR", "source": "new.txt"}
RECEIPTS = ("Do I keep receipts of my trips?", "keep receipts")  # both travel policies answer this
HOW_LONG = "How long do I keep receipts?"
LOST = f'The question "{HOW_LONG}" would lose: seven years.'
FIRST, SECOND = fips(199, 1, "Old text."), fips(199, 2, "New text.", replaces=1)


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    """Marking and hiding may run by themselves, without the model."""
    for name, value in (("CLEANUP_AUTO", {"mark", "hide"}), ("CLEANUP_TRUSTED", {"NIST"}),
                        ("CLEANUP_MODEL_CHECKS", 0), ("CLEANUP_QUESTIONS", []),
                        ("RETRIEVAL_MIN_SCORE", 0.0)):
        monkeypatch.setattr(config, name, value)


@pytest.fixture
def known(monkeypatch, tmp_path):
    """Sets the questions with known answers, each with the fact or facts that answer it and perhaps the files."""
    def write(*questions):
        path = tmp_path / "questions.jsonl"
        path.write_text("\n".join(
            json.dumps({"id": f"q{n}", "question": question, "expected_sources": sources,
                        "expected_facts": [facts] if facts and isinstance(facts, str) else list(facts)})
            for n, (question, facts, *sources) in enumerate(questions)))
        monkeypatch.setattr(config, "CLEANUP_QUESTIONS", [str(path)])
    return write


@pytest.fixture
def policy(api, known):
    """A travel policy that was marked from the approval list, and a question that both answer."""
    upload(api, "Book your own trips. Keep receipts.", "old.txt", title="Travel 2025")
    upload(api, "The travel desk books all trips. Keep receipts.", "new.txt", title="Travel 2026")
    marked(api, replaced_by=NEWER)
    known(RECEIPTS)


@pytest.fixture
def takes_a_place(api, monkeypatch, known):
    """An old document that says nothing about receipts. Without it, chat has another place to fill,
    and puts a document there that says nothing about them either."""
    monkeypatch.setattr(config, "CHAT_PASSAGES", 2)
    upload(api, "The travel desk books all trips.", "new.txt")
    upload(api, "The archive keeps receipts for seven years.", "archive.txt")
    upload(api, "How do I book a trip?", "book.txt")
    upload(api, "How long is the lunch break?", "lunch.txt")
    upload(api, "How long is a trip?", "old.txt")
    marked(api, replaced_by=NEWER)
    known((HOW_LONG, "seven years"))


class TestHiding:
    def test_what_nothing_needs_is_hidden_if_that_may_run_by_itself(self, api, policy):
        report = run(api)["reports"][0]
        assert (report["hidden"], report["listed"], report["problems"]) == (["Travel 2025"], 0, [])
        entry = listed(api)["old.txt"]
        assert (entry["state"], entry["decided_by"], entry["reason"], entry["replaced_by"]["source"]) == (
            "hidden", "rule", "replaced", "new.txt")
        assert [r["source"] for r in search(api, "Who books trips?")] == ["new.txt"]
        assert run(api)["reports"][0]["hidden"] == []

    @pytest.mark.parametrize("auto", [set(), {"mark"}])
    def test_otherwise_a_person_is_asked(self, api, database, monkeypatch, known, policy, auto):
        monkeypatch.setattr(config, "CLEANUP_AUTO", auto)
        upload(api, OLD, "passwords.txt")
        known(RECEIPTS, ("When do passwords expire?", "90 days"))
        before = database.copy()
        s = suggested(run(api))["old.txt"]
        assert (s["propose"], s["reason"], s["replaced_by"]["source"], s["certain"]) == (
            "hidden", "replaced", "new.txt", False)
        assert s["notes"] == ["No known answer is lost without it. Questions that test it: 1 of 2."]
        assert database.copy() == before and listed(api)["old.txt"]["state"] == "outdated"

        shown = answer(api, s).json()
        assert (shown["state"], shown["decided_by"]) == ("hidden", "person")
        assert api.get("/api/cleanup").json()["suggestions"] == [] == run(api)["suggestions"]

    def test_it_can_be_marked_and_hidden_in_one_run(self, api, known):
        upload(api, FIRST, "FIPS_199-1.txt", "NIST")
        upload(api, SECOND, "FIPS_199-2.txt", "NIST")
        known(("What does FIPS 199 say?", "new text"))
        report = run(api)["reports"][0]
        assert report["marked"] == report["hidden"] == ["FIPS_199-1"]
        assert listed(api)["FIPS_199-1.txt"]["found_by"] == "replacement notice"

    def test_what_showed_that_it_is_outdated_stays_with_it(self, api, monkeypatch):
        upload(api, "Book your own trips.", "Travel_v1.txt")
        upload(api, "The desk books trips.", "Travel_v2.txt")
        first = suggested(run(api))["Travel_v1.txt"]
        answer(api, first)
        change(api, "Travel_v1.txt", replaced_by="The handbook")  # a person knows better
        s = suggested(run(api))["Travel_v1.txt"]
        assert (s["propose"], s["found_by"], s["evidence"], s["evidence_from"]) == (
            "hidden", first["found_by"], first["evidence"], first["evidence_from"])
        change(api, "Travel_v1.txt", replaced_by="The new handbook")
        shown = answer(api, s, status=409).json()  # it is not what the list says any more
        assert "The new handbook" in shown["detail"]

    def test_a_rule_can_tell_what_replaced_it(self, api, database, monkeypatch, known):
        """A withdrawal notice marks a document when it is uploaded, and names nothing that is stored."""
        monkeypatch.setattr(config, "CLEANUP_AUTO", set())
        upload(api, withdrawn("FIPS 199-1"), "FIPS_199-1.txt", "NIST")
        upload(api, SECOND, "FIPS_199-2.txt", "NIST")
        known(("What does FIPS 199 say?", "new text"))
        s = suggested(run(api))["FIPS_199-1.txt"]
        assert (s["propose"], s["replaced_by"]["source"], s["found_by"], s["evidence"]) == (
            "hidden", "FIPS_199-2.txt", "replacement notice", "Supersedes FIPS PUB 199-1")
        assert len(s["notes"]) == 1
        shown = answer(api, s).json()
        assert (shown["state"], shown["replaced_by"]["source"], shown["found_by"]) == (
            "hidden", "FIPS_199-2.txt", "replacement notice")
        assert database.marks("FIPS_199-1.txt")[0]["replaced_by"] == "FIPS 199-2"

    def test_but_only_if_its_publisher_is_trusted(self, api, monkeypatch, known):
        monkeypatch.setattr(config, "CLEANUP_TRUSTED", set())
        upload(api, withdrawn("FIPS 199-1"), "FIPS_199-1.txt", "NIST")
        upload(api, SECOND, "FIPS_199-2.txt", "NIST")
        known(("What does FIPS 199 say?", "new text"))
        s = suggested(run(api))["FIPS_199-1.txt"]
        assert (s["propose"], s["replaced_by"], s["notes"][0]) == (
            "hidden", None, "What replaced it is not known.")
        assert not any("by hand" in note for note in s["notes"])  # its own notice marked it

    def test_but_what_a_person_said_about_it_stays(self, api, monkeypatch, known):
        monkeypatch.setattr(config, "CLEANUP_AUTO", set())
        upload(api, FIRST, "FIPS_199-1.txt", "NIST")
        upload(api, SECOND, "FIPS_199-2.txt", "NIST")
        change(api, "FIPS_199-1.txt", "NIST", state="outdated")
        s = suggested(run(api))["FIPS_199-1.txt"]
        assert (s["propose"], s["replaced_by"], s["notes"][0]) == (
            "hidden", None, "What replaced it is not known.")

    def test_also_if_they_say_it_while_the_run_looks(self, api, monkeypatch, known):
        monkeypatch.setattr(config, "CLEANUP_AUTO", {"hide"})
        upload(api, FIRST, "FIPS_199-1.txt", "NIST")
        upload(api, SECOND, "FIPS_199-2.txt", "NIST")
        upload(api, "New text.", "ours.txt")
        known(("What does FIPS 199 say?", "new text"))
        find, ours = rules.find, {"creator": "HR", "source": "ours.txt"}

        def and_then(documents):
            found = find(documents)
            change(api, "FIPS_199-1.txt", "NIST", state="outdated", replaced_by=ours)
            return found
        with patch.object(rules, "find", side_effect=and_then):
            s = suggested(run(api))["FIPS_199-1.txt"]
        assert (s["propose"], s["replaced_by"]["source"]) == ("hidden", "ours.txt") and "by hand" in s["notes"][0]
        assert listed(api)["FIPS_199-1.txt"]["state"] == "outdated"

    def test_a_document_that_is_hidden_already_is_not_marked(self, api, known):
        upload(api, FIRST, "FIPS_199-1.txt", "NIST")
        upload(api, SECOND, "FIPS_199-2.txt", "NIST")
        decided("removed", FIRST, "FIPS_199-1.txt", "NIST")  # it is there all the same, so it gets hidden
        report = run(api)["reports"][0]
        assert report["marked"] == [] and "FIPS_199-1 had been removed" in report["problems"][0]
        entry = listed(api)["FIPS_199-1.txt"]
        assert (entry["state"], entry["decided_by"], entry["replaced_by"]) == ("hidden", "rule", None)

    @pytest.mark.parametrize("question", [
        ("Who books trips?", "travel desk"),               # what replaced it says so
        ("Who books trips?", "", "old.txt", "new.txt")])   # one of the documents that do is enough
    def test_what_replaced_it_can_give_the_answer(self, api, policy, known, question):
        known(question)
        report = run(api)["reports"][0]
        assert (report["hidden"], report["problems"]) == (["Travel 2025"], [])

    def test_what_replaced_that_in_turn_can_too(self, api, policy, known):
        upload(api, "An agent books all trips.", "newest.txt")
        marked(api, "new.txt", replaced_by={"creator": "HR", "source": "newest.txt"})
        known(("Who books trips?", "an agent"))
        assert run(api)["reports"][0]["hidden"] == ["Travel 2026", "Travel 2025"]

    def test_what_stopped_a_run_halfway_does_not_hide_what_it_did(self, api, monkeypatch, policy):
        upload(api, "Trips. Keep receipts.", "a.txt")
        marked(api, "a.txt", replaced_by=NEWER)
        settle, done = library.settle, []

        async def fails_the_second_time(*args):
            done.append(args)
            if len(done) == 2:
                raise BackendUnavailable("vector database")
            return await settle(*args)
        monkeypatch.setattr(library, "settle", fails_the_second_time)
        report = run(api)["reports"][0]
        assert report["hidden"] == ["a"] and "The run stopped" in report["problems"][0]


class TestWhatStopsIt:
    """The document is listed for a person, with the reason."""

    def stays(self, api, *why, name="old.txt"):
        """*name* is listed for each of these reasons, and nothing has happened to it."""
        found = run(api)
        assert name not in {n for n, d in listed(api).items() if d["state"] == "hidden"}
        s = suggested(found)[name]
        assert s["propose"] == "hidden"
        assert [any(words in note for note in s["notes"]) for words in why] == [True] * len(why), s["notes"]
        return s

    def test_a_known_answer_would_be_lost(self, api, known, policy):
        upload(api, "Book your own trips. Keep receipts for seven\nyears.", "old.txt", replace="true")
        marked(api, replaced_by=NEWER)
        known(RECEIPTS, ("How long do I keep receipts?", ("keep receipts", "seven years")))
        s = self.stays(api, 'The question "How long do I keep receipts?" would lose: seven years.')
        assert len(s["notes"]) == 1

    @pytest.mark.parametrize("count, more", [
        (3, []), (4, ["1 more question would lose something too."]),
        (5, ["2 more questions would lose something too."])])
    def test_only_some_of_many_such_questions_are_named(self, api, known, policy, count, more):
        upload(api, "Rule: " + " ".join(f"fact{n}." for n in range(5)), "old.txt", replace="true")
        marked(api, replaced_by=NEWER)
        known(*((f"What is fact{n}?", f"fact{n}") for n in range(count)))
        assert self.stays(api, "fact0", "fact1", "fact2")["notes"][3:] == more

    def test_two_documents_that_hold_the_same_fact_do_not_both_go(self, api, known, policy):
        for name in ("a.txt", "b.txt"):
            upload(api, f"Receipts are kept for seven years, says {name}.", name)
            marked(api, name, replaced_by=NEWER)
        known(RECEIPTS, ("How long do I keep receipts?", "seven years"))
        found = run(api)
        assert found["reports"][0]["hidden"] == ["a", "Travel 2025"]
        assert "seven years" in suggested(found)["b.txt"]["notes"][0]

    def test_a_card_says_what_hiding_only_that_document_does(self, api, known, policy):
        """Each of the two can go as long as the other one stays."""
        for name in ("a.txt", "b.txt"):
            upload(api, f"Receipts are kept for seven years, says {name}.", name)
            change(api, name, state="outdated", replaced_by=NEWER)
        known(RECEIPTS, (HOW_LONG, "seven years"))
        found = suggested(run(api))
        assert [found[name]["notes"][1] for name in ("a.txt", "b.txt")] == [
            "No known answer is lost without it. Questions that test it: 2 of 2."] * 2  # new.txt answers one

    def test_what_may_go_by_itself_is_tried_first(self, api, known, policy):
        for name in ("a.txt", "b.txt"):
            upload(api, f"Receipts are kept for seven years, says {name}.", name)
        change(api, "a.txt", state="outdated", replaced_by=NEWER)
        marked(api, "b.txt", replaced_by=NEWER)
        known(RECEIPTS, ("How long do I keep receipts?", "seven years"))
        assert self.stays(api, "by hand", "would lose: seven years", name="a.txt")
        assert listed(api)["b.txt"]["state"] == "hidden"

    def test_a_document_that_takes_the_place_of_one_that_went(self, api, monkeypatch, known):
        """No question tested it until then, because chat had no place left for it."""
        monkeypatch.setattr(config, "CHAT_PASSAGES", 2)
        upload(api, "The travel desk books all trips.", "new.txt")
        upload(api, "An old memo says seven years.", "a.txt")
        upload(api, "How long do I keep receipts? For seven years.", "b.txt")
        for name in ("a.txt", "b.txt"):
            marked(api, name, replaced_by=NEWER)
        known(("How long do I keep receipts?", "seven years"))
        s = self.stays(api, "would lose: seven years", name="a.txt")
        assert len(s["notes"]) == 1 and listed(api)["b.txt"]["state"] == "hidden"

    def test_it_can_go_too_if_that_costs_nothing(self, api, monkeypatch, known):
        monkeypatch.setattr(config, "CHAT_PASSAGES", 2)
        upload(api, "The travel desk books all trips.", "new.txt")
        upload(api, "Receipts are kept for seven years.", "rules.txt")
        upload(api, "An old memo says seven years.", "a.txt")
        upload(api, f"{HOW_LONG} For seven years.", "b.txt")
        for name in ("a.txt", "b.txt"):
            marked(api, name, replaced_by=NEWER)
        known((HOW_LONG, "seven years"))
        assert run(api)["reports"][0]["hidden"] == ["b", "a"]

    def test_what_a_person_decides_about_does_not_count_as_gone(self, api, monkeypatch, known):
        """Until then the handbook takes places from the current rules, which say the same as both memos."""
        monkeypatch.setattr(config, "CHAT_PASSAGES", 8)
        upload(api, "The travel desk books all trips.", "new.txt")
        upload(api, f"{HOW_LONG} For seven years.", "memo-1.txt")
        upload(api, "Receipts of trips and of office desk supplies: how long? I keep these for seven years.", "memo-2.txt")
        upload(api, "How long do I keep receipts of trips? Ask the desk, which books trips. " * 3, "handbook.txt")
        upload(api, "We keep paper for seven years.", "rules.txt")  # just too far down for chat
        for n in range(7):
            upload(api, f"How long do I keep receipts of a trip? Ask the office in room {n}.", f"office-{n}.txt")
        for name in ("memo-1.txt", "memo-2.txt"):
            marked(api, name, replaced_by=NEWER)
        change(api, "handbook.txt", state="outdated", replaced_by=NEWER)
        known((HOW_LONG, "seven years"))
        assert "memo-2.txt" in suggested(run(api))
        assert listed(api)["memo-1.txt"]["state"] == "hidden" and "seven years" in ask_chat(api, HOW_LONG)

    def test_a_question_tests_it_only_if_it_finds_it_as_things_are(self, api, monkeypatch, known):
        monkeypatch.setattr(config, "CHAT_PASSAGES", 3)
        upload(api, "The travel desk books all trips.", "new.txt")
        upload(api, f"{HOW_LONG} For seven years.", "a.txt")  # takes the only place, and waits for a person
        upload(api, "Receipts: for seven years.", "b.txt")
        upload(api, "Do I keep receipts? For seven years, or longer.", "c.txt")
        change(api, "a.txt", state="outdated", replaced_by=NEWER)
        marked(api, "b.txt", replaced_by=NEWER)
        known((HOW_LONG, "seven years"))
        assert "Receipts: for seven years" not in ask_chat(api, HOW_LONG)
        self.stays(api, "No question tests it", name="b.txt")

    def test_a_document_without_any_part_of_the_answer_can_cost_it(self, api, takes_a_place):
        """No question tests this one, but documents take places from each other."""
        assert suggested(run(api))["old.txt"]["notes"] == [LOST]

    def test_what_chat_does_not_find_is_not_lost(self, api, known, policy):
        known(RECEIPTS, (HOW_LONG, "seven years"))
        report = run(api)["reports"][0]
        assert "1 of 2 questions" in report["problems"][0] and report["hidden"] == ["Travel 2025"]

    def test_but_what_it_finds_by_then_is(self, api, monkeypatch, known):
        monkeypatch.setattr(config, "CHAT_PASSAGES", 2)
        upload(api, "For seven years, says the travel desk.", "new.txt")
        upload(api, "How long do I keep receipts, and where? For seven years.", "a.txt")
        upload(api, "In the attic.", "b.txt")  # only comes up once the other one has gone
        for name in ("a.txt", "b.txt"):
            marked(api, name, replaced_by=NEWER)
        known(("How long do I keep receipts, and where?", ("seven years", "attic")))
        self.stays(api, "would lose: attic.", name="b.txt")
        assert listed(api)["a.txt"]["state"] == "hidden"

    def test_the_only_document_that_answers_would_be_lost(self, api, known, policy):
        """The words of the answer are also in a document about something else."""
        upload(api, "Claims are paid within 24 hours.", "old.txt", replace="true")
        marked(api, replaced_by=NEWER)
        upload(api, "The help desk is open 24 hours.", "desk.txt")
        known(("How fast are claims paid?", "24 hours", "old.txt"))
        s = self.stays(api, 'The question "How fast are claims paid?" would no longer find old.txt.')
        assert len(s["notes"]) == 1

    def test_both_losses_are_named(self, api, known, policy):
        upload(api, "Claims are paid within ten days.", "old.txt", replace="true")
        marked(api, replaced_by=NEWER)
        known(("How fast are claims paid?", "ten days", "old.txt"))
        self.stays(api, "would no longer find old.txt and would lose: ten days.")

    @pytest.mark.parametrize("question", [
        ("When does the office close?", "6 pm"),           # is about something else
        ("Do I keep receipts of my trips?", "7 years"),    # finds it, and it does not say that
        ("Do I keep receipts of my trips?", ""),           # expects nothing
    ])
    def test_no_question_tests_it(self, api, known, policy, question):
        upload(api, "The office closes at 6 pm.", "office.txt")
        known(question)
        s = self.stays(api, "No question tests it")
        assert len(s["notes"]) == 1

    def test_the_report_says_which_answers_are_missing_already(self, api, known, policy):
        known(*((f"Do I keep receipts for trip {n}?", ("keep receipts", f"{n} years")) for n in range(4)),
              ("Who books trips?", "", "gone.txt"), RECEIPTS)
        problem, = run(api)["reports"][0]["problems"]
        assert problem.startswith("5 of 6 questions") and "even now" in problem
        assert "trip 0" in problem and "trip 2" in problem and "trip 3" not in problem

    def test_a_person_marked_it_by_hand(self, api, known, policy):
        """So that whoever wants it found with its label can leave it like that."""
        change(api, state="current")
        change(api, state="outdated", replaced_by=NEWER)
        s = self.stays(api, "by hand")
        assert answer(api, s, "keep").json()["state"] == "outdated"
        assert run(api)["suggestions"] == [] and listed(api)["old.txt"]["state"] == "outdated"

    @pytest.mark.parametrize("name, title, text", [
        ("NIST_SP_800-171_Rev2.txt", "", ""),
        # Its text does not say what it is, and its name does not start with that.
        ("CUI requirements (NIST SP 800-171r2).txt", "CUI", ""),
        ("cui.txt", "CUI requirements, NIST SP 800-171r2", ""),
        ("scan.txt", "", f"NIST SP 800-171r2 {address('SP.800-171r2')}")])  # only its text does
    def test_a_law_still_names_this_edition(self, api, known, name, title, text):
        """A person cleared the note that says so, or it was marked before there was one."""
        upload(api, f"{text} Rules for CUI.", name, "NIST", title=title)
        upload(api, "New rules for CUI.", "NIST_SP_800-171_Rev3.txt", "NIST")
        marked(api, name, "NIST", required_for=None,
               replaced_by={"creator": "NIST", "source": "NIST_SP_800-171_Rev3.txt"})
        known(("What are the rules for CUI?", "rules for CUI"))
        self.stays(api, "CMMC Level 2 still requires NIST SP 800-171 Rev. 2.", name=name)

    def test_with_nothing_to_hide_no_question_is_asked(self, api, known):
        upload(api, OLD)
        known(("When do passwords expire?", "90 days"))
        with patch.object(trial, "ask") as ask:
            assert run(api)["reports"][0]["problems"] == []
        ask.assert_not_called()

    def test_there_are_no_questions(self, api, monkeypatch, policy):
        monkeypatch.setattr(config, "CLEANUP_QUESTIONS", [])
        self.stays(api, "CLEANUP_QUESTIONS")

    def test_the_questions_cannot_be_read(self, api, monkeypatch, policy, tmp_path):
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"id": "a"}')
        monkeypatch.setattr(config, "CLEANUP_QUESTIONS", [str(bad)])
        self.stays(api, "could not be checked")
        problem, = api.get("/api/cleanup").json()["reports"][0]["problems"]
        assert "CLEANUP_QUESTIONS" in problem and "line 1" in problem

    def test_the_questions_cannot_be_asked(self, api, policy):
        upload(api, "Two.", "Travel_v2.txt")
        upload(api, "One.", "Travel_v1.txt")
        with patch("forge.core.embeddings.get_embedding", return_value=None):
            self.stays(api, "could not be checked")
        found = api.get("/api/cleanup").json()
        assert "embedding service" in found["reports"][0]["problems"][0]
        assert suggested(found)["Travel_v1.txt"]["propose"] == "outdated"  # the rest was done

    @pytest.mark.parametrize("auto", [set(), {"mark", "hide"}])
    def test_after_a_failure_the_others_are_not_tried(self, api, monkeypatch, policy, auto):
        monkeypatch.setattr(config, "CLEANUP_AUTO", auto)
        upload(api, "Trips.", "a.txt")
        marked(api, "a.txt", replaced_by=NEWER)
        ask, tried = trial.ask, []

        async def fails_once(question, without=()):
            tried.append(without)
            if len(tried) == 2:
                raise BackendUnavailable("Qdrant could not be reached.")
            return await ask(question, without)

        monkeypatch.setattr(trial, "ask", fails_once)
        found = run(api)
        problem, = found["reports"][0]["problems"]
        assert "The check before hiding stopped" in problem and "Qdrant" in problem
        cards = suggested(found)
        assert len(tried) == 2 and set(cards) == {"a.txt", "old.txt"}
        assert all("could not be checked" in s["notes"][0] for s in cards.values())

    def test_what_replaced_it_is_not_known(self, api, policy):
        change(api, replaced_by=None)
        self.stays(api, "What replaced it is not known.")

    def test_what_replaced_it_is_kept_elsewhere(self, api, policy):
        change(api, replaced_by="The handbook")
        self.stays(api, "What replaced it, The handbook, is not linked to a document in the library.")

    def test_what_replaced_it_is_outdated_itself(self, api, policy):
        change(api, "new.txt", state="outdated")
        self.stays(api, "What replaced it, Travel 2026, is marked as outdated itself.")

    def test_the_last_one_of_a_chain_is_what_counts(self, api, policy):
        upload(api, "The desk books trips. Keep receipts.", "newest.txt")
        marked(api, "new.txt", replaced_by={"creator": "HR", "source": "newest.txt"})
        assert run(api)["reports"][0]["hidden"] == ["Travel 2026", "Travel 2025"]

    @pytest.fixture
    def guide(self, api, known):
        """Two editions, and a guide that names the older one *times* times."""
        def write(times, **fields):
            upload(api, "NIST SP 800-61 Rev. 2. Handle incidents.", "SP_800-61_Rev2.txt", "NIST")
            upload(api, "NIST SP 800-61 Rev. 3. Handle incidents. " + "Not as in SP 800-61 Rev. 2. " * 30,
                   "SP_800-61_Rev3.txt", "NIST")
            marked(api, "SP_800-61_Rev2.txt", "NIST",
                   replaced_by={"creator": "NIST", "source": "SP_800-61_Rev3.txt"})
            upload(api, "See SP 800-61 Rev. 2. " * times, "guide.txt", title="Our Guide", **fields)
            known(("What do I do with incidents?", "handle incidents"))
        return write

    def test_a_current_document_names_this_edition_often(self, api, guide):
        guide(21)
        self.stays(api, "Our Guide names it 21 times", name="SP_800-61_Rev2.txt")

    def test_twenty_times_is_not_often(self, api, guide):
        guide(20)
        assert run(api)["reports"][0]["hidden"] == ["SP_800-61_Rev2"]

    def test_an_outdated_document_does_not_count(self, api, guide):
        guide(21, withdrawn="true")
        assert "SP_800-61_Rev2" in run(api)["reports"][0]["hidden"]

    def test_too_much_would_change_at_once(self, api, monkeypatch, known, policy):
        monkeypatch.setattr(cleanup_run, "_MOST_CHANGES", 1)
        upload(api, FIRST, "FIPS_199-1.txt", "NIST")
        upload(api, SECOND, "FIPS_199-2.txt", "NIST")
        upload(api, "Trips.", "trips.txt")
        change(api, "trips.txt", state="outdated", replaced_by=NEWER)  # which it would not have hidden anyway
        known(RECEIPTS, ("What does FIPS 199 say?", "new text"))
        self.stays(api, "would have changed 2 documents")
        found = api.get("/api/cleanup").json()
        assert (found["reports"][0]["marked"], found["reports"][0]["hidden"]) == (["FIPS_199-1"], [])
        assert "would have changed" not in str(suggested(found)["trips.txt"]["notes"])
        answer(api, suggested(found)["old.txt"], "keep")
        assert run(api)["reports"][0]["hidden"] == ["FIPS_199-1"]

    def test_marking_one_and_hiding_another_are_two_changes(self, api, monkeypatch, known, policy):
        monkeypatch.setattr(cleanup_run, "_MOST_CHANGES", 1)
        upload(api, fips(199, 1, "Old text about seven levels."), "FIPS_199-1.txt", "NIST")
        upload(api, SECOND, "FIPS_199-2.txt", "NIST")
        known(RECEIPTS, ("How many levels does FIPS 199 have?", "seven levels"))  # so that one is only marked
        self.stays(api, "would have changed 2 documents")
        assert api.get("/api/cleanup").json()["reports"][0]["marked"] == ["FIPS_199-1"]

    def test_marking_and_hiding_the_same_document_is_one_change(self, api, monkeypatch, known):
        monkeypatch.setattr(cleanup_run, "_MOST_CHANGES", 1)
        upload(api, FIRST, "FIPS_199-1.txt", "NIST")
        upload(api, SECOND, "FIPS_199-2.txt", "NIST")
        known(("What does FIPS 199 say?", "new text"))
        assert run(api)["reports"][0]["hidden"] == ["FIPS_199-1"]

    @pytest.mark.parametrize("auto", [set(), {"mark", "hide"}])
    def test_something_still_requires_it_so_nobody_is_asked(self, api, monkeypatch, policy, auto):
        monkeypatch.setattr(config, "CLEANUP_AUTO", auto)
        change(api, required_for="Contract 7")
        found = run(api)
        assert found["suggestions"] == [] and found["reports"][0]["required"] == {
            "Travel 2025": "Contract 7"}
        assert listed(api)["old.txt"]["state"] == "outdated"

    def test_two_of_the_same_title_are_both_reported(self, api, policy):
        upload(api, "Trips in Asia.", "asia.txt", title="Travel 2025")
        for name in ("old.txt", "asia.txt"):
            change(api, name, state="outdated", required_for=f"Contract {name}")
        assert run(api)["reports"][0]["required"] == {
            "Travel 2025 (asia.txt, HR)": "Contract asia.txt", "Travel 2025 (old.txt, HR)": "Contract old.txt"}


class TestAPersonsNo:
    @pytest.mark.parametrize("state", ["outdated", "current"])
    def test_what_a_person_brings_back_is_not_hidden_again(self, api, policy, state):
        run(api)
        change(api, state=state)
        found = run(api)
        assert found["suggestions"] == [] and found["reports"][0]["hidden"] == []
        assert listed(api)["old.txt"]["state"] == state

    @pytest.mark.parametrize("state, by, declined", [
        ("outdated", "person", ("hidden",)), ("current", "person", ("hidden",)), ("outdated", "rule", ()),
        ("hidden", "person", ()), ("removed", "person", ())])
    def test_only_bringing_it_back_says_so(self, state, by, declined):
        assert decided("hidden").then(state, by).declined == declined

    def test_what_is_kept_is_not_asked_again(self, api, monkeypatch, policy):
        monkeypatch.setattr(config, "CLEANUP_AUTO", set())
        shown = answer(api, suggested(run(api))["old.txt"], "keep").json()
        assert (shown["state"], shown["decided_by"]) == ("outdated", "person")
        monkeypatch.setattr(config, "CLEANUP_AUTO", {"mark", "hide"})
        found = run(api)
        assert found["suggestions"] == [] and found["reports"][0]["hidden"] == []

    def test_what_was_decided_about_another_text_does_not_answer_it(self, api):
        upload(api, OLD)
        change(api, state="outdated")
        upload(api, "Something else.", replace="true")
        change(api, state="hidden")
        upload(api, OLD, replace="true")
        assert suggested(run(api))["old.txt"]["propose"] == "hidden"

    def test_what_replaced_it_is_corrected_at_the_document(self, api, monkeypatch, policy):
        monkeypatch.setattr(config, "CLEANUP_AUTO", set())
        s = suggested(run(api))["old.txt"]
        assert "PATCH" in answer(api, s, status=400, replaced_by="The handbook").json()["detail"]


class TestWhenThingsHaveChangedSince:
    @pytest.fixture
    def suggestion(self, api, monkeypatch, policy):
        monkeypatch.setattr(config, "CLEANUP_AUTO", set())
        return suggested(run(api))["old.txt"]

    @pytest.mark.parametrize("state", ["gone", "hidden", "outdated"])
    def test_what_replaced_it_does_not_count_any_more(self, api, suggestion, state):
        if state == "gone":
            api.delete("/api/ingest/documents", params=NEWER)
        else:
            change(api, "new.txt", state=state)
        assert "Travel 2026" in answer(api, suggestion, status=409).json()["detail"]
        assert listed(api)["old.txt"]["state"] == "outdated"

    def test_an_answer_to_what_an_old_page_shows_is_refused(self, api, suggestion):
        api.delete("/api/ingest/documents", params=NEWER)
        now = suggested(run(api))["old.txt"]
        assert now["notes"] != suggestion["notes"]
        answer(api, suggestion, status=404)
        assert listed(api)["old.txt"]["state"] == "outdated"

    def test_a_person_who_was_told_can_still_hide_it(self, api, suggestion):
        api.delete("/api/ingest/documents", params=NEWER)
        assert answer(api, suggested(run(api))["old.txt"]).json()["state"] == "hidden"

    def test_something_requires_it_now(self, api, suggestion):
        change(api, required_for="Contract 7")
        assert api.get("/api/cleanup").json()["suggestions"] == []
        answer(api, suggestion, status=409)

    @pytest.mark.parametrize("change_it", [
        lambda api: api.delete("/api/ingest/documents", params={"creator": "HR", "source": "a.txt"}),
        lambda api: upload(api, "Another text.", "a.txt", replace="true"),
        lambda api: change(api, "a.txt", state="hidden")])
    def test_the_other_copy_is_no_copy_any_more(self, api, change_it):
        for name in ("a.txt", "b.txt"):
            upload(api, OLD, name)
        s = suggested(run(api))["b.txt"]
        change_it(api)
        answer(api, s, status=409)
        assert listed(api)["b.txt"]["state"] == "current"


class TestWhileTheQuestionsAreAsked:
    @pytest.mark.parametrize("happens, state", [
        (lambda api: change(api, state="current"), "current"),
        (lambda api: api.delete("/api/ingest/documents", params=NEWER), "outdated")])
    def test_what_a_person_does_counts(self, api, monkeypatch, policy, happens, state):
        ask = trial.ask

        async def meanwhile(question, without=()):
            given = await ask(question, without)
            if without:
                await asyncio.to_thread(happens, api)
            return given

        monkeypatch.setattr(trial, "ask", meanwhile)
        found = run(api)  # and the next one looks at it again
        assert (found["reports"][0]["hidden"], found["reports"][0]["problems"], found["suggestions"]) == ([], [], [])
        assert listed(api)["old.txt"]["state"] == state

    def test_what_was_tried_without_that_one_stays_as_well(self, api, monkeypatch, known):
        """With the guide gone, chat finds the current rules, and nobody needs the memo. The guide stays."""
        monkeypatch.setattr(config, "CHAT_PASSAGES", 2)
        upload(api, "The travel desk books all trips.", "new.txt")
        upload(api, f"{HOW_LONG} Which desk helps with badges? The blue desk.", "guide.txt")
        upload(api, f"{HOW_LONG} For seven years.", "memo.txt")
        upload(api, "Do I keep receipts? Yes.", "yes.txt")
        upload(api, "We keep paper for seven years.", "rules.txt")
        upload(api, "The blue desk helps with badges.", "badges.txt")
        for name in ("guide.txt", "memo.txt"):
            marked(api, name, replaced_by=NEWER)
        known((HOW_LONG, "seven years"), ("Which desk helps with badges?", "blue desk"))
        ask = trial.ask

        async def meanwhile(question, without=()):
            if len(without) == 2:
                await asyncio.to_thread(change, api, "guide.txt", state="current")
            return await ask(question, without)

        monkeypatch.setattr(trial, "ask", meanwhile)
        found = run(api)
        assert found["reports"][0]["hidden"] == [] and "seven years" in ask_chat(api, HOW_LONG)
        assert set(suggested(found)) == {"memo.txt"}

    def test_only_a_question_that_search_finds_it_for_is_asked_again(self, api, monkeypatch, known, policy):
        """For the others nothing can change."""
        monkeypatch.setattr(config, "CHAT_PASSAGES", 1)
        monkeypatch.setattr(config, "SEARCH_CANDIDATE_MULTIPLIER", 1)
        upload(api, "The office closes at 6 pm.", "office.txt")
        known(RECEIPTS, ("When does the office close?", "6 pm"))
        with patch.object(trial, "ask", side_effect=trial.ask) as asked:
            run(api)
        assert [call.args[0].question for call in asked.call_args_list if len(call.args) > 1] == [RECEIPTS[0]]


class TestAccepting:
    """The questions are asked again: what was hidden or kept since the run can change what an answer needs."""

    @pytest.fixture(autouse=True)
    def _only_ask(self, monkeypatch):
        monkeypatch.setattr(config, "CLEANUP_AUTO", set())

    @pytest.fixture
    def both(self, api, known):
        """The cards of two old documents. Both hold the answer, and nothing else does."""
        upload(api, "The travel desk books all trips.", "new.txt")
        for name in ("a.txt", "b.txt"):
            upload(api, f"Receipts are kept for seven years, says {name}.", name)
            marked(api, name, replaced_by=NEWER)
        known((HOW_LONG, "seven years"))
        cards = suggested(run(api))
        assert ["No known answer is lost" in one["notes"][0] for one in cards.values()] == [True, True]
        return cards

    def now_shown(self, api, name):
        return suggested(api.get("/api/cleanup").json())[name]

    @pytest.mark.parametrize("first, second", [("a.txt", "b.txt"), ("b.txt", "a.txt")])
    def test_the_last_one_with_the_answer(self, api, both, first, second):
        answer(api, both[first])
        said = answer(api, both[second], status=409).json()["detail"]
        assert LOST in said and "Nothing was changed" in said
        assert listed(api)[second]["state"] == "outdated" and "seven years" in ask_chat(api, HOW_LONG)

    def test_whoever_knows_can_hide_it_all_the_same(self, api, both):
        answer(api, both["a.txt"])
        answer(api, both["b.txt"], status=409)
        card = self.now_shown(api, "b.txt")
        assert card["notes"] == [LOST]
        assert {**both["b.txt"], "id": "", "notes": []} == {**card, "id": "", "notes": []}
        answer(api, both["b.txt"], status=404)  # an old page does not show that
        assert answer(api, card).json()["state"] == "hidden"

    def test_a_smaller_loss_is_not_what_the_card_says_either(self, api, known, policy):
        upload(api, "Keep receipts for seven years, in a red folder.", "old.txt", replace="true")
        marked(api, replaced_by=NEWER)
        known((HOW_LONG, ("seven years", "red folder")))
        card = suggested(run(api))["old.txt"]
        assert card["notes"] == [f'The question "{HOW_LONG}" would lose: red folder, seven years.']
        upload(api, "Receipts are kept for seven years.", "new.txt", replace="true")
        less = f'The question "{HOW_LONG}" would lose: red folder.'
        said = answer(api, card, status=409).json()["detail"]
        assert "is not what this suggestion said" in said and less in said
        card = self.now_shown(api, "old.txt")
        assert card["notes"] == [less] and answer(api, card).json()["state"] == "hidden"

    @pytest.mark.parametrize("hide_the_guide", [True, False])
    def test_a_card_counts_on_nothing_that_a_person_can_still_keep(self, api, monkeypatch, known, hide_the_guide):
        """The guide takes the place that the current rules would get. Without both, nothing is lost."""
        monkeypatch.setattr(config, "CHAT_PASSAGES", 2)
        upload(api, "The travel desk books all trips.", "new.txt")
        upload(api, f"{HOW_LONG} Ask the desk.", "guide.txt")
        upload(api, f"{HOW_LONG} For seven years.", "memo.txt")
        upload(api, "Do I keep receipts? Yes.", "yes.txt")
        upload(api, "We keep paper for seven years.", "rules.txt")
        for name in ("guide.txt", "memo.txt"):
            change(api, name, state="outdated", replaced_by=NEWER)
        known((HOW_LONG, "seven years"))
        cards = suggested(run(api))
        assert LOST in cards["memo.txt"]["notes"]
        answer(api, cards["guide.txt"], "accept" if hide_the_guide else "keep")
        assert answer(api, cards["memo.txt"]).json()["state"] == "hidden"  # they knew
        assert ("seven years" in ask_chat(api, HOW_LONG)) == hide_the_guide

    def test_what_its_suggestion_names_does_not_stop_it(self, api, known, policy):
        upload(api, "Book your own trips. Keep receipts for seven years.", "old.txt", replace="true")
        marked(api, replaced_by=NEWER)
        known((HOW_LONG, "seven years"))
        card = suggested(run(api))["old.txt"]
        assert card["notes"] == [LOST]
        assert answer(api, card).json()["state"] == "hidden"

    def test_another_loss_is_named_beside_it(self, api, known, policy):
        upload(api, "Keep receipts for seven years, in the attic.", "old.txt", replace="true")
        marked(api, replaced_by=NEWER)
        upload(api, "The attic is for paper.", "attic.txt")
        known((HOW_LONG, "seven years"), ("Where do I keep receipts?", "attic"))
        card = suggested(run(api))["old.txt"]
        assert card["notes"] == [LOST]
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "attic.txt"})
        assert "attic" in answer(api, card, status=409).json()["detail"]
        assert self.now_shown(api, "old.txt")["notes"] == [
            LOST, 'The question "Where do I keep receipts?" would lose: attic.']

    def test_how_many_more_there_are_is_said_once(self, api, known, policy):
        upload(api, "Rule: " + " ".join(f"fact{n}." for n in range(6)), "old.txt", replace="true")
        marked(api, replaced_by=NEWER)
        upload(api, "Some say fact0.", "other.txt")
        known(*((f"What is fact{n}?", f"fact{n}") for n in range(6)))
        card = suggested(run(api))["old.txt"]
        assert card["notes"][3:] == ["2 more questions would lose something too."]
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "other.txt"})
        answer(api, card, status=409)
        now = self.now_shown(api, "old.txt")["notes"]
        assert "fact0" in now[0] and now[3:] == ["3 more questions would lose something too."]

    def test_what_else_the_suggestion_says_stays(self, api, both):
        change(api, "b.txt", state="current")
        change(api, "b.txt", state="outdated", replaced_by=NEWER)
        card = suggested(run(api))["b.txt"]
        by_hand, nothing_lost = card["notes"]
        answer(api, both["a.txt"])
        answer(api, card, status=409)
        assert self.now_shown(api, "b.txt")["notes"] == [by_hand, LOST]

    def test_one_that_no_question_tested(self, api, monkeypatch, known, takes_a_place):
        """An upload since then can be what makes the difference."""
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "lunch.txt"})
        card = suggested(run(api))["old.txt"]
        assert "No question tests it" in card["notes"][0]
        upload(api, "How long is the lunch break?", "lunch.txt")
        answer(api, card, status=409)
        assert self.now_shown(api, "old.txt")["notes"] == [LOST]

    def test_one_that_nobody_checked(self, api, monkeypatch, known, both):
        """The questions were set after the run."""
        questions = config.CLEANUP_QUESTIONS
        monkeypatch.setattr(config, "CLEANUP_QUESTIONS", [])
        cards = suggested(run(api))
        assert "Nobody checked" in cards["b.txt"]["notes"][0]
        monkeypatch.setattr(config, "CLEANUP_QUESTIONS", questions)
        answer(api, cards["a.txt"])
        answer(api, cards["b.txt"], status=409)
        assert self.now_shown(api, "b.txt")["notes"] == [LOST]

    def test_the_second_copy_of_a_document(self, api, known):
        """The text stays, but a question expects this file."""
        for name in ("a.txt", "b.txt"):
            upload(api, OLD, name)
        known(("When do passwords expire?", "90 days", "b.txt"))
        card = suggested(run(api))["b.txt"]
        assert card["found_by"] == "stored twice"
        assert "would no longer find b.txt" in answer(api, card, status=409).json()["detail"]
        assert answer(api, self.now_shown(api, "b.txt")).json()["state"] == "hidden"

    def test_the_questions_cannot_be_asked(self, api, both):
        with patch("forge.core.embeddings.get_embedding", return_value=None):
            said = answer(api, both["a.txt"], status=503).json()["detail"]
        assert "Nothing was changed" in said and "embedding service" in said
        assert listed(api)["a.txt"]["state"] == "outdated"

    def test_the_questions_cannot_be_read(self, api, both, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "CLEANUP_QUESTIONS", [str(tmp_path / "gone.jsonl")])
        said = answer(api, both["a.txt"], status=503).json()["detail"]
        assert "Nothing was changed" in said and "CLEANUP_QUESTIONS" in said
        assert listed(api)["a.txt"]["state"] == "outdated"

    def test_the_list_cannot_be_written(self, api, both):
        answer(api, both["a.txt"])
        with patch("forge.cleanup.suggestions.write_json", side_effect=OSError("No space left on device")):
            assert "Nothing was changed" in answer(api, both["b.txt"], status=503).json()["detail"]
        assert listed(api)["b.txt"]["state"] == "outdated"

    def test_nobody_asks_without_a_reason(self, api, monkeypatch, both):
        """Not to keep a document, and not if there are no questions."""
        with patch.object(trial, "ask") as ask:
            answer(api, both["a.txt"], "keep")
            monkeypatch.setattr(config, "CLEANUP_QUESTIONS", [])
            answer(api, both["b.txt"])
        ask.assert_not_called()

    def test_two_answers_at_the_same_moment(self, api, monkeypatch, both):
        """Each counts on the document that the other one hides."""
        ask = trial.ask

        async def slowly(question, without=()):
            await asyncio.sleep(0.1)
            return await ask(question, without)

        monkeypatch.setattr(trial, "ask", slowly)
        with ThreadPoolExecutor() as pool:
            replies = list(pool.map(lambda card: api.post(
                f"/api/cleanup/suggestions/{card['id']}", json={"answer": "accept"}), both.values()))
        assert sorted(reply.status_code for reply in replies) == [200, 409]
        assert "seven years" in ask_chat(api, HOW_LONG)

    def test_an_answer_while_a_run_hides(self, api, monkeypatch, both):
        """The run counts on the document that the person hides."""
        change(api, "b.txt", state="current")
        change(api, "b.txt", state="outdated", replaced_by=NEWER)
        card = suggested(run(api))["b.txt"]
        monkeypatch.setattr(config, "CLEANUP_AUTO", {"mark", "hide"})
        ask, answers = trial.ask, []
        with ThreadPoolExecutor() as pool:
            async def and_a_person_answers(question, without=()):
                if without and not answers:
                    answers.append(pool.submit(api.post, f"/api/cleanup/suggestions/{card['id']}",
                                               json={"answer": "accept"}))
                    await asyncio.sleep(0.2)
                return await ask(question, without)

            monkeypatch.setattr(trial, "ask", and_a_person_answers)
            assert run(api)["reports"][0]["hidden"] == ["a"]
        assert answers[0].result().status_code == 409
        assert "seven years" in ask_chat(api, HOW_LONG)

    def test_a_run_has_made_a_new_list_in_the_meantime(self, api, both):
        """What the answer changes in the old one must not come back."""
        old, = [s for s in suggestions.load().suggestions if s.source == "b.txt"]
        answer(api, both["b.txt"], "keep")
        listed_now = run(api)
        suggestions.reword(old, ["Something else."])
        assert finished(api) == listed_now


class TestComingBack:
    """Hiding a document leaves a hole once nothing in the library stands in for it."""

    @pytest.fixture(autouse=True)
    def _only_ask(self, monkeypatch):
        monkeypatch.setattr(config, "CLEANUP_AUTO", set())

    def hidden(self, api, name="old.txt"):
        change(api, name, state="hidden")
        assert suggested(run(api)).get(name) is None

    @pytest.mark.parametrize("state", ["gone", "hidden"])
    def test_when_what_replaced_it_has_left(self, api, policy, state):
        self.hidden(api)
        if state == "gone":
            api.delete("/api/ingest/documents", params=NEWER)
        else:
            change(api, "new.txt", state="hidden")
        s = suggested(run(api))["old.txt"]
        assert (s["propose"], s["reason"], s["replaced_by"]["source"]) == ("back", "replaced", "new.txt")
        assert "Travel 2026" in s["evidence"]
        shown = answer(api, s).json()
        assert (shown["state"], shown["decided_by"], shown["reason"]) == ("outdated", "person", "replaced")
        assert "old.txt" not in suggested(run(api))  # so it is not hidden again

    @pytest.mark.parametrize("reason, later, state", [
        ("replaced", (), "outdated"), ("stored twice", (), "current"),
        ("replaced", ("current", "hidden", "removed", "hidden"), "current")])
    def test_it_gets_the_state_that_it_had_before(self, api, reason, later, state):
        """As far as that is known: a record that was lost is made again from the marks."""
        upload(api, OLD)
        entry = decided("hidden", reason=reason,
                        replaced_by=Replacement(title="Gone", creator="HR", source="gone.txt"))
        for step in later:
            entry = entry.then(step, "rule", reason=reason, replaced_by=entry.replaced_by)
        record.put(entry)
        assert answer(api, suggested(run(api))["old.txt"]).json()["state"] == state

    def test_another_one_of_the_chain_will_do(self, api, policy):
        upload(api, "The desk books trips.", "newest.txt")
        change(api, "new.txt", state="hidden", replaced_by={"creator": "HR", "source": "newest.txt"})
        self.hidden(api)

    def test_an_outdated_one_will_do_because_search_still_finds_it(self, api, policy):
        change(api, "new.txt", state="outdated")
        self.hidden(api)

    def test_something_that_is_still_required_is_missed_as_well(self, api, policy):
        change(api, state="hidden", required_for="Contract 7")
        api.delete("/api/ingest/documents", params=NEWER)
        assert suggested(run(api))["old.txt"]["propose"] == "back"

    def test_nobody_said_that_the_library_has_it(self, api, policy):
        change(api, replaced_by="The handbook")
        self.hidden(api)

    @pytest.mark.parametrize("change_it, why", [
        (lambda api: api.delete("/api/ingest/documents", params={"creator": "HR", "source": "a.txt"}),
         "The other copy, a, is not in the library any more."),
        (lambda api: upload(api, "Another text.", "a.txt", replace="true"),
         "The other copy, a, has another text now.")])
    def test_a_copy_is_the_only_one_left(self, api, change_it, why):
        for name in ("a.txt", "b.txt"):
            upload(api, OLD, name)
        answer(api, suggested(run(api))["b.txt"])
        assert run(api)["suggestions"] == []
        change_it(api)
        s = suggested(run(api))["b.txt"]
        assert (s["propose"], s["evidence"], s["evidence_from"]) == ("back", why, "")
        shown = answer(api, s).json()
        assert (shown["state"], shown["reason"], shown["replaced_by"]) == ("current", None, None)
        assert [r["source"] for r in search(api, limit=1)] == ["b.txt"]

    def test_a_person_can_leave_it_hidden(self, api, policy):
        self.hidden(api)
        api.delete("/api/ingest/documents", params=NEWER)
        assert answer(api, suggested(run(api))["old.txt"], "keep").json()["state"] == "hidden"
        assert run(api)["suggestions"] == []


class TestLeavingDocumentsOut:
    def test_search_goes_on_as_if_they_were_not_stored(self, api):
        upload(api, OLD, "a.txt")
        upload(api, OLD, "b.txt")
        upload(api, OLD, "a.txt", creator="NIST")

        def found():
            return {(r["expert"], r["source"]) for r in qdrant_client.search_vectors(vector(OLD))}
        everything = {("HR", "a.txt"), ("HR", "b.txt"), ("NIST", "a.txt")}
        assert found() == everything
        with qdrant_client.leaving_out([("HR", "a.txt")]):
            assert found() == everything - {("HR", "a.txt")}
            with qdrant_client.leaving_out([]):
                assert found() == everything
            assert found() == everything - {("HR", "a.txt")}
        assert found() == everything

    def test_nobody_else_notices_the_check(self, api, database, policy):
        """What a person searches while a document is left out still finds it."""
        given, seen = proxy.chat_context, []

        async def and_search(question):
            context = await given(question)
            found = await asyncio.get_running_loop().run_in_executor(
                None, search, api, "Who books trips?")
            seen.append(({p["source"] for p in context.passages}, {r["source"] for r in found}))
            return context
        with patch.object(proxy, "chat_context", side_effect=and_search):
            run(api)
        assert seen == [({"old.txt", "new.txt"},) * 2, ({"new.txt"}, {"old.txt", "new.txt"}),
                        ({"new.txt"},) * 2]  # and once more when it is hidden


class TestStartUp:
    def test_a_broken_question_set_stops_it(self, monkeypatch, tmp_path):
        from fastapi.testclient import TestClient

        import forge.api.main as main

        path = tmp_path / "questions.jsonl"
        path.write_text('{"id": "a", "question": "Why?"}\n{"id": "b"}')
        monkeypatch.setattr(config, "CLEANUP_QUESTIONS", [str(path)])
        with pytest.raises(RuntimeError, match="CLEANUP_QUESTIONS.*line 2"):
            with TestClient(main.app):
                pass


class TestTheSettingsAreShown:
    def test_with_the_next_run(self, api, monkeypatch, known):
        known(("When?", "now"))
        for name, value in (("CLEANUP_DAY", "wed"), ("CLEANUP_WAIT_DAYS", 9)):
            monkeypatch.setattr(config, name, value)
        jobs = [{"id": "scrape_worker", "next_run": "2027-01-01 02:00:00+00:00"},
                {"id": "cleanup_worker", "next_run": "2027-01-06 03:00:00+00:00"}]
        with patch("forge.workers.scheduler.get_jobs", return_value=jobs):
            found = api.get("/api/cleanup").json()
        assert found["settings"] == {
            "day": "wed", "auto": ["hide", "mark"], "wait_days": 9, "trusted": ["NIST"],
            "questions": ["questions.jsonl"], "model_checks": 0}
        assert found["next_run"] == "2027-01-06 03:00:00+00:00"

    def test_without_a_schedule_there_is_no_next_run(self, api):
        assert api.get("/api/cleanup").json()["next_run"] is None


def test_an_unreadable_record_hides_nothing(api, database, policy):
    (record.FOLDER / "decisions.json").write_text("{")
    before = database.copy()
    assert api.post("/api/cleanup/run").status_code == 202
    from tests.cleanup_api import run_ends
    run_ends()
    assert database.copy() == before


def test_a_person_who_edits_a_mark_made_from_the_notice_keeps_it_from_being_hidden(api, known):
    """It was marked by hand from then on, whatever the upload had gone by."""
    notice = withdrawn("NIST SP 800-999") + " Keep receipts of trips."
    upload(api, notice, "guide.txt", title="Old Guide")
    upload(api, "The travel desk says keep receipts of trips.", "new.txt")
    change(api, "guide.txt", replaced_by={"creator": "HR", "source": "new.txt"})
    known(("Do I keep receipts of trips?", "keep receipts"))

    report = run(api)

    assert listed(api)["guide.txt"]["state"] == "outdated"
    assert "It was marked by hand, so it is not hidden without asking." in suggested(report)["guide.txt"]["notes"]
