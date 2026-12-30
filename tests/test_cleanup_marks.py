"""Stage 1 of the data clean-up: a person's marks, and the record that remembers them.

The marks live in two places. The record of decisions is the truth, and every passage in the
index carries a copy of what search needs.
"""
import asyncio
import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from forge.cleanup import library, record, removal, rules
from forge.cleanup.library import Document, Passage
from forge.cleanup.record import Decision, Replacement
from forge.graph.discovery import find_closest_passages
from forge.ingest.upserter import changing
from tests.cleanup_api import (
    NEW, OLD, answer, ask_chat, change, decided, listed, run, search, suggested, upload, waited,
)
from tests.memory_qdrant import vector
from tests.nist_forms import quoted

NOTICE = (
    "Withdrawn NIST Technical Series Publication\nWarning Notice\n"
    "The attached publication has been withdrawn (archived).\n"
)
REV_2 = NOTICE + "Withdrawn Publication Series/Number NIST SP 800-171r2\nTitle Protecting CUI\n"


class TestMarking:
    def test_a_mark_changes_the_next_search(self, api):
        upload(api, OLD)
        upload(api, NEW, "new.txt")
        assert [r["source"] for r in search(api)] == ["old.txt", "new.txt"]

        change(api, state="outdated")
        assert [(r["source"], r["withdrawn"]) for r in search(api)] == [
            ("new.txt", False), ("old.txt", True)]

    def test_it_is_not_embedded_again(self, api, database):
        upload(api, OLD)
        before = database.copy()
        change(api, state="outdated")
        after = database.copy()
        assert {i: p["vector"] for i, p in after.items()} == {
            i: p["vector"] for i, p in before.items()}
        assert [p["payload"]["text"] for p in after.values()] == [OLD]

    @pytest.mark.asyncio
    async def test_a_hidden_document_is_in_no_answer(self, api, database):
        from forge.mcp import tools

        text = "AC-11 DEVICE LOCK\nControl: secretword " + "Lock it after a while. " * 12
        upload(api, text)
        upload(api, "AC-11 is about locking a device. " * 6, "new.txt", creator="NIST")
        question = "What does AC-11 say about a device lock?"
        assert "secretword" in ask_chat(api, question)  # so the checks below can fail

        change(api, state="hidden")
        assert "secretword" not in ask_chat(api, question)
        found = api.get("/api/search", params={"q": question}).json()
        assert "secretword" not in json.dumps(found)
        assert "secretword" not in await tools.search_experts(question)
        assert "secretword" not in await tools.get_context(question)

    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_experts_are_compared_by_their_current_documents(self, api, state):
        upload(api, OLD)
        upload(api, OLD + " Everywhere.", "new.txt", creator="NIST")
        assert find_closest_passages("HR", "NIST") and find_closest_passages("NIST", "HR")
        change(api, state=state)
        assert find_closest_passages("HR", "NIST") is None
        assert find_closest_passages("NIST", "HR") is None

    def test_a_long_document_is_marked_whole(self, api, database):
        upload(api, "\n\n".join(f"Rule {n}. " + "word " * 90 for n in range(1200)))
        assert len(database.points) > 1000  # more than one page
        change(api, state="hidden")
        assert all(p["payload"]["hidden"] for p in database.points.values())

    def test_undo_puts_back_exactly_what_was_there(self, api, database):
        upload(api, OLD)
        upload(api, NEW, "new.txt")
        before = database.copy()
        change(api, state="outdated", required_for="Contract 7",
               replaced_by={"creator": "HR", "source": "new.txt"})
        change(api, state="hidden")
        assert database.copy() != before
        change(api, state="current")
        assert database.copy() == before

    def test_no_more_is_asked_of_the_database_than_that_needs(self, api, database):
        upload(api, OLD)
        database.calls.clear()
        for state in ("hidden", "current"):
            change(api, state=state)
        assert not any(body.get("with_vector") for _, body in database.calls)
        assert [list(one) for name, body in database.calls if name == "batch" for one in body["operations"]] == [
            ["set_payload"], ["delete_payload"], ["delete_payload"]]

    def test_an_automatic_mark_comes_back_too(self, api, database):
        upload(api, REV_2)
        before = database.copy()
        assert database.marks("old.txt") == [{"withdrawn": True, "required_for": "CMMC Level 2"}]
        change(api, state="hidden")
        assert database.marks("old.txt")[0]["hidden"] is True
        change(api, state="outdated")
        assert database.copy() == before

    def test_only_the_named_fields_change(self, api):
        upload(api, OLD)
        change(api, state="outdated", required_for=" Contract\n 7 ")
        answer = change(api, replaced_by="The handbook of 2027").json()
        assert (answer["state"], answer["required_for"]) == ("outdated", "Contract 7")
        assert answer["replaced_by"] == {
            "title": "The handbook of 2027", "creator": None, "source": None}
        assert change(api, required_for=None).json()["required_for"] is None

    def test_what_still_requires_it_is_added_unless_the_person_says_otherwise(self, api, database):
        name, text = "NIST_SP_800-171_Rev2.txt", "NIST SP 800-171r2 Protecting CUI"
        for state in ("outdated", "hidden"):
            upload(api, text, name, "NIST")
            assert change(api, name, "NIST", state=state).json()["required_for"] == "CMMC Level 2"
            change(api, name, "NIST", required_for=None)
            assert change(api, name, "NIST", state=state).json()["required_for"] is None
            change(api, name, "NIST", state="current")
            assert change(api, name, "NIST", state=state, required_for="").json()["required_for"] is None
            change(api, name, "NIST", state="current")

    def test_one_that_is_kept_has_no_reason_and_nothing_requires_it(self, api):
        name = "NIST_SP_800-171_Rev2.txt"
        upload(api, "NIST SP 800-171r2 Protecting CUI", name, "NIST")
        kept = change(api, name, "NIST", state="current").json()
        assert (kept["state"], kept["reason"], kept["required_for"]) == ("current", None, None)

    @pytest.mark.parametrize("name, text", [
        ("NIST.SP.800-171r2-draft.txt", "Draft NIST Special Publication 800-171 Revision 2 Protecting CUI"),
        ("media-policy.txt", f"Every disk goes to the media desk. {quoted('SP.800-171r2')}"),
        ("NIST 800-171 Rev 2 Self-Assessment 2022.txt", "We meet 41 of 110 requirements."),
        ("NIST SP 800-171A Self-Assessment 2022.txt", "We meet 41 of 110 requirements."),
    ])
    def test_but_not_for_a_draft_of_it_or_a_document_about_it(self, api, name, text):
        upload(api, text, name, "NIST")
        assert change(api, name, "NIST", state="outdated").json()["required_for"] is None
        upload(api, f"{text} And more.", name, "NIST", withdrawn="true")
        entry = listed(api)[name]
        assert (entry["state"], entry["required_for"]) == ("outdated", None)

    def test_the_reason_says_whether_something_replaced_it(self, api):
        upload(api, OLD)
        assert [change(api, **fields).json()["reason"] for fields in (
            {"state": "outdated"}, {"replaced_by": "The handbook"}, {"required_for": "Contract 7"},
            {"replaced_by": None})] == ["no longer applies", "replaced", "replaced", "no longer applies"]
        change(api, reason="draft")
        assert change(api, replaced_by="The handbook").json()["reason"] == "draft"

    def test_a_person_changes_the_copy_that_they_were_looking_at(self, api):
        upload(api, OLD)
        shown = listed(api)["old.txt"]
        upload(api, NEW, replace="true")
        reply = change(api, status=409, state="hidden", stored_at=shown["stored_at"])
        assert "uploaded again or removed since" in reply.json()["detail"]
        assert listed(api)["old.txt"]["state"] == "current"
        now = listed(api)["old.txt"]["stored_at"]
        assert change(api, state="hidden", stored_at=now).json()["state"] == "hidden"
        assert "Nothing to change" in change(api, status=400, stored_at=now).json()["detail"]

    def test_and_only_if_nothing_was_decided_since(self, api):
        """Two people, or two windows, can have the same document open."""
        upload(api, OLD)
        shown = listed(api)["old.txt"]["decided_at"]
        change(api, state="hidden", decided_at=shown)
        reply = change(api, status=409, state="outdated", required_for="Contract 47", decided_at=shown)
        assert "it is hidden" in reply.json()["detail"]
        now = listed(api)["old.txt"]
        assert (now["state"], now["required_for"]) == ("hidden", None)
        assert change(api, state="outdated", decided_at=now["decided_at"]).json()["state"] == "outdated"

    def test_a_document_that_was_removed_since_does_not_come_back_that_way(self, api, database):
        upload(api, OLD)
        shown = listed(api)["old.txt"]
        change(api, state="hidden")
        waited(40)
        answer(api, suggested(run(api))["old.txt"])
        change(api, status=409, state="outdated", stored_at=shown["stored_at"])
        assert not database.points
        assert change(api, state="outdated").json()["state"] == "outdated"  # who knows it can

    def test_what_replaced_it_can_be_a_stored_document(self, api, database):
        upload(api, OLD)
        upload(api, NEW, "new.txt", title="Password Policy 2027")
        answer = change(api, state="outdated", replaced_by={"creator": "HR", "source": "new.txt"})
        assert answer.json()["replaced_by"] == {
            "title": "Password Policy 2027", "creator": "HR", "source": "new.txt"}
        assert database.marks("old.txt") == [{
            "withdrawn": True, "reason": "replaced", "replaced_by": "Password Policy 2027"}]
        assert search(api)[-1]["replaced_by"] == "Password Policy 2027"

    def test_in_a_chain_the_newest_is_named(self, api, database):
        for name in ("one", "two", "three"):
            upload(api, f"Passwords, version {name}.", f"{name}.txt", title=f"Version {name}")
        change(api, "two.txt", state="outdated", replaced_by={"creator": "HR", "source": "three.txt"})
        change(api, "one.txt", state="outdated", replaced_by={"creator": "HR", "source": "two.txt"})
        assert database.marks("one.txt")[0]["replaced_by"] == "Version three"

    def test_what_replaced_an_earlier_text_of_that_does_not_count(self, api, database):
        for name in ("one", "two", "three"):
            upload(api, f"Passwords, version {name}.", f"{name}.txt", title=f"Version {name}")
        change(api, "two.txt", state="outdated", replaced_by={"creator": "HR", "source": "three.txt"})
        upload(api, "Passwords, the version after that.", "two.txt", title="Version two", replace="true")
        change(api, "one.txt", state="outdated", replaced_by={"creator": "HR", "source": "two.txt"})
        assert database.marks("one.txt")[0]["replaced_by"] == "Version two"

    def test_a_name_that_is_no_document_leads_nowhere(self, api, database):
        upload(api, "The first one in the library.", "a.txt", "A")
        upload(api, "What replaced that one.", "b.txt", "A")
        change(api, "a.txt", "A", state="outdated", replaced_by={"creator": "A", "source": "b.txt"})
        upload(api, OLD)
        change(api, state="outdated", replaced_by="The handbook")
        assert database.marks("old.txt")[0]["replaced_by"] == "The handbook"

    def test_a_circle_further_on_ends(self, api, database):
        """The API refuses one, but the record can be changed by hand."""
        for name in ("one", "two", "three"):
            upload(api, f"Passwords, version {name}.", f"{name}.txt", title=f"Version {name}")
        for name, newer in (("two.txt", "three.txt"), ("three.txt", "two.txt")):
            record.put(Decision(**{**dict(library.standing(library.get("HR", name))), "replaced_by": Replacement(
                title=newer, creator="HR", source=newer)}).then("outdated", "person"))
        change(api, "one.txt", state="outdated", replaced_by={"creator": "HR", "source": "two.txt"})
        assert database.marks("one.txt")[0]["replaced_by"] == "three.txt"

    def test_a_chain_goes_on_through_a_removed_document(self, api, database):
        upload(api, "Passwords, version one.", "one.txt")
        upload(api, "Passwords, version two.", "two.txt", title="Version two")
        change(api, "one.txt", state="outdated", replaced_by={"creator": "HR", "source": "two.txt"})
        assert database.marks("one.txt")[0]["replaced_by"] == "Version two"
        two = [i for i, p in database.points.items() if p["payload"]["source"] == "two.txt"]
        database.points.pop(two[0])
        decided("current", "Passwords, its first text.", "two.txt")
        decided("removed", "Passwords, version two.", "two.txt",
                replaced_by=Replacement(title="Version three"))
        upload(api, "Passwords, version one.", "one.txt")
        assert database.marks("one.txt")[0]["replaced_by"] == "Version three"

    def test_two_documents_cannot_replace_each_other(self, api):
        for name in ("one.txt", "two.txt"):
            upload(api, f"Text of {name}.", name)
        change(api, "one.txt", state="outdated", replaced_by={"creator": "HR", "source": "two.txt"})
        answer = change(api, "two.txt", status=409, state="outdated",
                        replaced_by={"creator": "HR", "source": "one.txt"})
        assert "replaced by" in answer.json()["detail"]
        change(api, "one.txt", status=409, replaced_by={"creator": "HR", "source": "one.txt"})
        assert listed(api)["two.txt"]["state"] == "current"

    @pytest.mark.parametrize("fields, status, why", [
        ({}, 400, "Nothing to change"),
        ({"state": None, "reason": None}, 400, "Nothing to change"),
        ({"required_for": "Contract 7"}, 400, "outdated"),
        ({"replaced_by": "The handbook"}, 400, "outdated"),
        ({"state": "current", "required_for": "Contract 7"}, 400, "outdated"),
        ({"state": "outdated", "replaced_by": {"creator": "HR", "source": "no.txt"}}, 400, "no.txt"),
        ({"state": "removed"}, 422, "current"),
        ({"state": "outdated", "required_for": "x" * 101}, 422, "100"),
        ({"state": "outdated", "required_for": "\ud800"}, 422, "string"),
        ({"state": "outdated", "replace_by": "a typo"}, 422, "extra"),
        ({"state": "outdated", "replaced_by": "x" * 301}, 422, "at most 300"),
        ({"state": "outdated", "creator": ""}, 422, "at least 1"),
        ({"state": "outdated", "creator": "x" * 301}, 422, "at most 300"),
        ({"state": "outdated", "source": ""}, 422, "at least 1"),
        ({"state": "outdated", "source": "x" * 2001}, 422, "at most 2000"),
    ])
    def test_a_change_that_makes_no_sense_is_refused(self, api, database, fields, status, why):
        upload(api, OLD)
        before = database.copy()
        body = json.dumps({"creator": "HR", "source": "old.txt", **fields})
        answer = api.patch("/api/documents", content=body,
                           headers={"Content-Type": "application/json"})
        assert (answer.status_code, answer.headers["content-type"]) == (status, "application/json")
        assert why.lower() in json.dumps(answer.json()).lower()
        assert database.copy() == before and not record.load()

    def test_only_published_documents_take_part(self, api, database):
        api.post("/api/ingest/auto-capture", json={
            "messages": [{"role": "user", "content": "Do passwords expire?"}], "source": "talk"})
        assert database.points
        assert listed(api) == {}
        change(api, "talk", "auto-capture", status=404, state="hidden")
        for name, creator in (("never.txt", "HR"), ("a", "B")):  # one letter is a name too
            change(api, name, creator, status=404, state="hidden")


class TestTheList:
    def test_it_shows_state_reason_and_who_decided(self, api):
        upload(api, OLD)
        upload(api, REV_2, "rev2.txt", creator="NIST", title="SP 800-171 Rev. 2")
        change(api, state="outdated", reason="draft")
        found = listed(api)
        assert found["old.txt"] | {"decided_at": "", "stored_at": ""} == {
            "creator": "HR", "source": "old.txt", "title": "old", "source_type": "document",
            "passages": 1, "left_behind": 0, "stored_at": "", "state": "outdated",
            "reason": "draft", "replaced_by": None, "required_for": None, "decided_by": "person",
            "decided_at": "", "found_by": "", "evidence": "", "evidence_from": "", "also_at": [],
            "backup": None}
        rev_2 = found["rev2.txt"]
        assert (rev_2["state"], rev_2["reason"], rev_2["required_for"], rev_2["decided_by"]) == (
            "outdated", "withdrawn", "CMMC Level 2", "upload")

    def test_a_mark_made_from_the_notice_says_what_it_went_by(self, api):
        upload(api, REV_2, "rev2.txt", creator="NIST", title="SP 800-171 Rev. 2")
        upload(api, OLD)
        change(api, state="outdated")
        found = listed(api)
        rev_2 = found["rev2.txt"]
        assert (rev_2["decided_by"], rev_2["found_by"], rev_2["evidence_from"]) == (
            "upload", "withdrawal notice", "SP 800-171 Rev. 2")
        assert "has been withdrawn" in rev_2["evidence"]
        assert (found["old.txt"]["found_by"], found["old.txt"]["evidence"]) == ("", "")  # marked by a person

    def test_removed_documents_are_in_it(self, api):
        decided("removed", title="Old Policy")
        entry = listed(api)["old.txt"]
        assert (entry["state"], entry["title"], entry["passages"], entry["left_behind"]) == (
            "removed", "Old Policy", 0, 0)

    def test_it_is_by_creator_and_file_with_the_removed_ones_in_between(self, api):
        decided("removed", name="b.txt")
        for name, creator in (("c.txt", "HR"), ("d.txt", "Audit"), ("a.txt", "HR")):
            upload(api, f"The text of {name}.", name, creator)
        assert list(listed(api)) == ["d.txt", "a.txt", "b.txt", "c.txt"]

    def test_one_that_was_deleted_without_asking_the_clean_up_is_not_in_it(self, api):
        upload(api, OLD)
        change(api, state="hidden")
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "old.txt"})
        assert listed(api) == {}

    def test_a_name_that_has_another_text_now_is_in_it_once(self, api):
        decided("removed")
        upload(api, NEW)
        found = api.get("/api/documents").json()["documents"]
        assert [(d["source"], d["state"]) for d in found] == [("old.txt", "current")]

    def test_it_says_when_the_database_is_down(self, api, database):
        database.refuse = {"scroll"}
        assert api.get("/api/documents").status_code == 503


class TestLoadingAgain:
    def test_the_same_text_keeps_its_mark_and_the_reply_says_so(self, api, database):
        assert upload(api, OLD).json()["note"] is None
        change(api, state="outdated")
        marked = database.marks("old.txt")
        answer = upload(api, OLD).json()
        assert (answer["state"], answer["withdrawn"]) == ("outdated", True)
        assert "still applies" in answer["note"]
        assert database.marks("old.txt") == marked

    def test_and_that_changes_nothing_in_the_record(self, api):
        upload(api, OLD)
        change(api, state="outdated")
        with patch("forge.cleanup.record.write_json") as written:
            upload(api, OLD)
        written.assert_not_called()

    def test_a_mark_without_a_reason_says_no_more(self, api, database):
        decided("outdated")
        upload(api, OLD)
        assert database.marks("old.txt") == [{"withdrawn": True}]

    @pytest.mark.parametrize("latest, said", [("outdated", "is marked as outdated"), ("current", None)])
    def test_the_reply_is_about_the_latest_of_its_earlier_texts(self, api, latest, said):
        upload(api, OLD)
        change(api, state="hidden")
        upload(api, NEW, replace="true")
        change(api, state=latest)
        assert upload(api, "Passwords never expire.", replace="true").json()["note"] == (
            said and f"The earlier text of this document {said}. This text is different, so that does "
                     f"not apply to it.")

    def test_a_different_text_starts_as_current_and_the_reply_says_so(self, api, database):
        upload(api, OLD)
        change(api, state="hidden")
        answer = upload(api, NEW, replace="true").json()
        assert (answer["state"], answer["withdrawn"]) == ("current", False)
        assert "earlier text" in answer["note"] and "hidden" in answer["note"]
        assert database.marks("old.txt") == [{}]
        assert listed(api)["old.txt"]["state"] == "current"

    def test_going_back_to_the_earlier_text_brings_its_mark_back(self, api):
        upload(api, OLD)
        change(api, state="outdated")
        upload(api, NEW, replace="true")
        change(api, state="hidden")
        assert upload(api, OLD, replace="true").json()["state"] == "outdated"
        assert upload(api, NEW, replace="true").json()["state"] == "hidden"

    def test_a_person_who_keeps_a_withdrawn_document_is_not_overruled(self, api, database):
        upload(api, REV_2)
        change(api, state="current")
        assert upload(api, REV_2).json()["state"] == "current"
        assert database.marks("old.txt") == [{}]

    def test_the_uploaders_own_mark_is_remembered(self, api):
        upload(api, OLD, withdrawn="true")
        assert listed(api)["old.txt"]["decided_by"] == "person"
        assert upload(api, OLD).json()["state"] == "outdated"
        assert upload(api, OLD, withdrawn="false").json()["state"] == "current"
        assert upload(api, OLD).json()["state"] == "current"

    @pytest.mark.parametrize("withdrawn, reason, required_for", [
        ("true", "withdrawn", "CMMC Level 2"), ("false", None, None)])
    def test_the_uploaders_own_mark_is_recorded_with_what_follows_from_it(
            self, api, withdrawn, reason, required_for):
        upload(api, "Protecting CUI.", "cui.txt", "NIST", title="NIST SP 800-171 Rev. 2", withdrawn=withdrawn)
        said, = record.load().values()
        assert (said.title, said.decided_by, said.reason, said.required_for) == (
            "NIST SP 800-171 Rev. 2", "person", reason, required_for)

    def test_an_uploader_who_says_that_it_is_current_ends_all_that_was_said(self, api):
        upload(api, OLD)
        change(api, state="outdated", reason="draft", required_for="Contract 7", replaced_by="The handbook")
        assert upload(api, OLD, withdrawn="false").json()["note"] is None  # nothing had to come back
        entry = listed(api)["old.txt"]
        assert [entry[name] for name in ("state", "reason", "required_for", "replaced_by")] == [
            "current", None, None, None]

    @pytest.mark.parametrize("answers", [["true"], ["false", "true"]])
    def test_the_uploaders_own_mark_says_what_still_requires_it(self, api, database, answers):
        for withdrawn in answers:
            upload(api, "NIST Special Publication 800-171 Revision 2 Protecting CUI",
                   "NIST_SP_800-171_Rev2.txt", "NIST", withdrawn=withdrawn)
        assert database.marks("NIST_SP_800-171_Rev2.txt") == [
            {"withdrawn": True, "required_for": "CMMC Level 2"}]

    @pytest.mark.parametrize("earlier, withdrawn", [(None, "true"), ("hidden", "false")])
    def test_the_uploaders_own_mark_is_not_recorded_if_nothing_was_stored(
            self, api, database, earlier, withdrawn):
        if earlier:
            upload(api, OLD)
            change(api, state=earlier)
        before = dict(record.load())
        database.refuse = {"upsert"}
        answer = upload(api, OLD, withdrawn=withdrawn)
        assert answer.status_code == 502 and "Nothing was stored" in answer.json()["detail"]
        assert record.load() == before

    def test_an_answer_that_cannot_be_recorded_is_said_to_be(self, api, database):
        with patch("forge.cleanup.record.write_json", side_effect=OSError(28, "No space left")):
            answer = upload(api, OLD, withdrawn="true")
        detail = answer.json()["detail"]
        assert answer.status_code == 503 and "was stored" in detail and "No space left" in detail
        assert database.marks("old.txt") == [{"withdrawn": True}]
        assert upload(api, OLD, withdrawn="true").status_code == 200
        assert listed(api)["old.txt"]["decided_by"] == "person"

    def test_a_script_that_marks_a_document_again_does_not_bring_it_back(self, api):
        upload(api, OLD, withdrawn="true")
        change(api, state="hidden")
        assert upload(api, OLD, withdrawn="true").json()["state"] == "hidden"

    @pytest.mark.parametrize("newer, by", [
        (None, ""), (Replacement(title="The handbook"), ", replaced by The handbook")])
    def test_a_removed_text_is_refused(self, api, database, newer, by):
        decided("removed", reason="replaced", replaced_by=newer)
        answer = upload(api, OLD)
        assert answer.status_code == 409 and answer.json()["detail"] == (
            f"Nothing was stored: this text was removed from the library on 2026-11-02{by}. "
            f"Upload it with restore=true to bring it back.")
        assert not database.points
        assert upload(api, OLD, withdrawn="false").status_code == 409
        assert upload(api, NEW).status_code == 200  # another text is another matter

    def test_restore_stores_it_and_lifts_the_decision(self, api, database):
        decided("removed", reason="replaced")
        assert upload(api, OLD, restore="true").json()["state"] == "current"
        assert database.marks("old.txt") == [{}]
        assert upload(api, OLD).json()["state"] == "current"

    def test_a_withdrawn_document_is_restored_with_its_mark(self, api):
        text = " ".join(REV_2.split())
        decided("removed", text)
        answer = upload(api, text, restore="true").json()
        assert answer["state"] == "outdated"

    def test_restore_brings_a_hidden_text_back_too(self, api):
        upload(api, OLD)
        on = change(api, state="hidden").json()["decided_at"][:10]
        answer = upload(api, OLD, restore="true").json()
        assert (answer["state"], answer["note"]) == (
            "current", f"This text was hidden on {on} and can be found again.")
        assert [r["withdrawn"] for r in search(api)] == [False]
        assert upload(api, OLD).json()["state"] == "current"
        change(api, state="outdated")  # which is in the library, so there is nothing to bring back
        assert upload(api, OLD, restore="true").json()["state"] == "outdated"

    @pytest.mark.parametrize("was, reason", [("draft", "draft"), (None, "withdrawn")])
    def test_what_was_said_about_it_is_kept_if_it_comes_back_as_outdated(self, api, was, reason):
        decided("removed", reason=was, required_for="Contract 7")
        assert upload(api, OLD, restore="true", withdrawn="true").json()["state"] == "outdated"
        entry = listed(api)["old.txt"]
        assert (entry["reason"], entry["required_for"]) == (reason, "Contract 7")

    def test_nothing_is_stored_if_nobody_can_tell_what_replaced_it(self, api, database):
        upload(api, OLD)
        upload(api, NEW, "new.txt")
        change(api, state="outdated", replaced_by={"creator": "HR", "source": "new.txt"})
        before = database.copy()
        database.refuse = {"scroll"}
        answer = upload(api, OLD)
        assert answer.status_code == 503 and answer.json()["detail"].startswith("Nothing was stored. ")
        assert "vector database" in answer.json()["detail"] and database.copy() == before

    def test_after_a_rebuild_every_decision_holds(self, api, database):
        files = {"old.txt": OLD, "new.txt": NEW, "rev2.txt": REV_2, "gone.txt": "Gone for good.",
                 "kept.txt": NOTICE + "Kept."}
        decided("removed", files["gone.txt"], "gone.txt")
        for name, text in files.items():
            upload(api, text, name)
        change(api, "old.txt", state="hidden", replaced_by={"creator": "HR", "source": "new.txt"})
        change(api, "rev2.txt", state="outdated", required_for="Contract 7")
        change(api, "kept.txt", state="current")
        marks = {name: database.marks(name) for name in files}
        assert marks["gone.txt"] == []

        database.points.clear()
        for name, text in files.items():
            upload(api, text, name)
        assert {name: database.marks(name) for name in files} == marks


class TestStillRequired:
    @pytest.fixture
    def both(self, api):
        upload(api, OLD)
        upload(api, NEW, "new.txt")

        def states(question):
            return {r["source"]: (r["withdrawn"], r.get("required_for"))
                    for r in search(api, question)}["old.txt"]
        return states

    def test_it_is_current_in_questions_about_that_and_no_others(self, api, both):
        change(api, state="outdated", required_for="Contract 7")
        assert both("Do passwords expire under contract 7?") == (True, "Contract 7")
        for question in ("Do passwords expire?", "Do passwords expire under contract 70?",
                         "Does Subcontract 7 make passwords expire?", "Passwords at Level 2?"):
            assert both(question) == (True, None), question

    @pytest.mark.parametrize("question", [
        "Do passwords expire at Level 2?", "Do passwords expire for L2?",
        "What does IA.L2-3.5.7 say about passwords?"])
    def test_level_2_is_recognised_as_people_write_it(self, api, both, question):
        change(api, state="outdated", required_for="cmmc level 2")
        assert both(question) == (True, "CMMC Level 2")

    def test_it_is_looked_for_even_when_other_documents_are_closer(self, api, database):
        for n in range(40):
            upload(api, f"Contract 7 passwords passwords, note {n}.", f"n{n}.txt", withdrawn="true")
        upload(api, "Accounts lock after three tries.", "rule.txt")
        change(api, "rule.txt", state="outdated", required_for="Contract 7")
        assert "rule.txt" in {r["source"] for r in search(api, "Contract 7 passwords?", limit=3)}

    def test_the_model_is_told_what_the_labels_mean(self, api):
        upload(api, OLD, title="Old Policy")
        upload(api, NEW, "new.txt", title='New "Policy"')
        change(api, state="outdated", replaced_by={"creator": "HR", "source": "new.txt"},
               required_for="Contract 7")
        sent = ask_chat(api, "Do passwords expire?")
        assert "status=\"OUTDATED, REPLACED BY New 'Policy'\"" in sent
        assert "status starts with OUTDATED" in sent and "WITHDRAWN DOCUMENT" not in sent

        sent = ask_chat(api, "Do passwords expire every 90 days under Contract 7?")
        assert 'status="REQUIRED FOR CONTRACT 7"' in sent
        assert "status starts with REQUIRED FOR" in sent and "OUTDATED" not in sent
        assert "32 CFR 170" not in sent  # that is about CMMC Level 2

    @pytest.mark.parametrize("where, level_2, contract", [
        ("", False, False), (" at Level 2", True, False), (" under Contract 7", False, True),
        (" at Level 2 under Contract 7", True, True)])
    def test_what_a_requirement_means_is_only_said_where_it_applies(self, api, where, level_2, contract):
        for name, text, needs in ("old.txt", OLD, "CMMC Level 2"), ("seven.txt", f"{OLD} Or 80.", "Contract 7"):
            upload(api, text, name)
            change(api, name, state="outdated", required_for=needs)
        upload(api, NEW, "new.txt")
        sent = ask_chat(api, f"Do passwords expire every 90 days{where}?")
        assert ("32 CFR 170" in sent, "status starts with REQUIRED FOR" in sent) == (level_2, contract)
        assert "status starts with OUTDATED" in sent or level_2 and contract

    def test_a_document_is_not_said_to_be_withdrawn_when_nobody_said_so(self, api):
        upload(api, OLD)
        change(api, state="outdated")
        assert 'status="OUTDATED DOCUMENT"' in ask_chat(api, "Do passwords expire?")
        change(api, reason="withdrawn")
        assert 'status="WITHDRAWN DOCUMENT"' in ask_chat(api, "Do passwords expire?")


class TestPassagesOfAnEarlierUpload:
    """A changed file uploaded without `replace` leaves passages of its old text behind."""

    def test_a_mark_covers_them_and_undo_puts_them_back(self, api, database):
        upload(api, OLD)
        upload(api, NEW)
        before = database.copy()
        entry = listed(api)["old.txt"]
        assert (entry["passages"], entry["left_behind"]) == (1, 1)
        change(api, state="hidden")
        assert search(api) == []
        change(api, state="outdated")
        assert [r["withdrawn"] for r in search(api)] == [True, True]
        change(api, state="current")
        assert database.copy() == before

    @pytest.mark.parametrize("own", ["outdated", "hidden"])
    def test_their_own_mark_survives(self, api, database, own):
        upload(api, OLD)
        change(api, state=own)
        upload(api, NEW)
        before = database.copy()
        for state in ("outdated", "hidden", "outdated", "current"):
            change(api, state=state)
            if own == "hidden":
                assert OLD not in [r["text"] for r in search(api)]
        assert database.copy() == before

    def test_what_an_upload_in_between_gave_them_becomes_their_own(self, api, database):
        upload(api, OLD)
        upload(api, NEW)
        change(api, state="outdated")
        upload(api, "Passwords never expire.")
        for state in ("hidden", "current"):
            change(api, state=state)
        assert [marks.get("withdrawn") for marks in database.marks("old.txt")] == [True, True, None]

    def test_what_requires_them_is_said_once_and_in_order(self):
        left = tuple(Passage(str(place), "A rule.", {"required_for": f"Contract {n}"} if n else {})
                     for place, n in enumerate((4, 2, 0, 3, 1, 2)))
        document = Document("HR", "old.txt", "old", "document", "", (), left)
        assert document.left_behind_required_for == "Contract 1, Contract 2, Contract 3, Contract 4"

    def test_they_follow_a_mark_that_is_remembered(self, api, database):
        upload(api, OLD)
        change(api, state="hidden")
        upload(api, NEW, replace="true")
        assert upload(api, OLD).json()["older_passages"] == 1  # the text of NEW stays
        assert search(api) == []
        change(api, state="current")
        assert database.marks("old.txt") == [{}, {}]

    def test_an_upload_that_lifts_the_mark_lifts_it_from_them_too(self, api, database):
        upload(api, OLD)
        upload(api, NEW)
        change(api, state="hidden")
        assert upload(api, NEW, withdrawn="false").json()["state"] == "current"
        assert database.marks("old.txt") == [{}, {}]

    def test_they_follow_an_upload_that_could_not_look_them_up(self, api, database):
        upload(api, OLD)
        database.refuse_once = ["scroll"]
        answer = upload(api, NEW, withdrawn="true").json()
        assert (answer["state"], answer["older_passages"]) == ("outdated", None)
        assert [r["withdrawn"] for r in search(api)] == [True, True]
        database.refuse_once = ["scroll"]
        assert upload(api, NEW, withdrawn="false").json()["state"] == "current"
        assert database.marks("old.txt") == [{}, {}]
        database.refuse_once = ["scroll"]
        assert upload(api, REV_2).json()["state"] == "outdated"  # which nobody had to say
        assert [marks["withdrawn"] for marks in database.marks("old.txt")] == [True, True, True]

    def test_what_still_requires_them_holds_when_the_newer_text_is_marked(self, api, database):
        """Both editions were uploaded under one file name."""
        upload(api, REV_2)
        upload(api, "NIST SP 800-171r3 Protecting CUI")
        change(api, state="outdated", reason="draft")
        required = {"withdrawn": True, "required_for": "CMMC Level 2"}
        assert database.marks("old.txt") == [required, {"withdrawn": True, "reason": "draft"}]
        change(api, state="hidden")  # is about everything under this name
        assert all(marks["hidden"] for marks in database.marks("old.txt"))
        change(api, state="current")
        assert database.marks("old.txt") == [required, {}]

    def test_the_newest_text_is_the_newest_also_when_the_clocks_go_back(self, api):
        for text, at in ((OLD, "2026-11-01T01:50:00-04:00"), (NEW, "2026-11-01T01:10:00-05:00")):
            with patch("forge.ingest.upserter.now_iso", return_value=at):
                upload(api, text)
        document = library.get("HR", "old.txt")
        assert ([p.text for p in document.passages], [p.text for p in document.left_behind]) == ([NEW], [OLD])

    def test_an_upload_says_when_they_could_not_follow_and_asking_again_helps(self, api, database):
        upload(api, OLD)
        change(api, state="hidden")
        upload(api, NEW, replace="true")
        database.refuse = {"batch"}
        answer = upload(api, OLD)
        assert answer.status_code == 503 and "was stored" in answer.json()["detail"]
        assert [r["text"] for r in search(api)] == [NEW]
        database.refuse = set()
        assert upload(api, OLD).status_code == 200
        assert search(api) == []

    @pytest.mark.parametrize("state, how", [
        ("outdated", {"withdrawn": "false"}), ("hidden", {"withdrawn": "false"}), ("hidden", {"restore": "true"})])
    def test_asking_again_also_finishes_lifting_a_mark(self, api, database, state, how):
        upload(api, OLD)
        upload(api, NEW)
        change(api, state=state)
        database.refuse = {"batch"}
        assert upload(api, NEW, **how).status_code == 503
        assert database.marks("old.txt") != [{}, {}]
        database.refuse = set()
        assert upload(api, NEW, **how).json()["state"] == "current"
        assert database.marks("old.txt") == [{}, {}]


class TestTheRecord:
    def test_it_is_a_file_that_people_can_read(self, api):
        upload(api, OLD)
        change(api, state="outdated", replaced_by="The handbook of 2027")
        stored = json.loads((record.FOLDER / "decisions.json").read_text())
        entry = stored["decisions"][0]
        assert (entry["source"], entry["history"][-1]["state"], entry["history"][-1]["by"]) == (
            "old.txt", "outdated", "person")

    def test_every_change_is_kept_with_its_time(self, api):
        upload(api, REV_2)
        change(api, state="hidden")
        change(api, state="outdated")
        steps = list(record.load().values())[0].history
        assert [(s.state, s.by) for s in steps] == [
            ("outdated", "upload"), ("hidden", "person"), ("outdated", "person")]
        assert all(s.at for s in steps)

    @pytest.mark.parametrize("content", [
        "", "{", "[]", '{"decisions": 3}', '{"decisions": [{"source": "old.txt"}]}',
        '{"decisions": [{"creator": "HR", "source": "a.txt", "fingerprint": "1", "history": []}]}',
        '{"decisions": [], "note": "added by hand"}', b"\xff\xfe"])
    def test_unreadable_it_stops_marking_and_nothing_else(self, api, database, content):
        upload(api, OLD)
        path = record.FOLDER / "decisions.json"
        path.parent.mkdir()
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
        before = database.copy()

        answer = change(api, status=503, state="hidden")
        assert "decisions.json" in answer.json()["detail"] and str(path) not in answer.json()["detail"]
        assert api.get("/api/documents").status_code == 503
        assert database.copy() == before
        assert path.read_bytes() == (content if isinstance(content, bytes) else content.encode())
        assert [r["source"] for r in search(api, "Do passwords expire at Level 2?")] == ["old.txt"]
        answer = upload(api, NEW, "new.txt", withdrawn="true")
        assert answer.status_code == 200 and "decisions.json" in answer.json()["note"]
        assert database.marks("new.txt") == [{"withdrawn": True}]
        assert upload(api, NEW, "third.txt", restore="true").status_code == 503
        assert not database.marks("third.txt")

    def test_it_is_read_once_while_it_stays_the_same(self):
        decided()
        assert record.load()
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            assert record.load()

    def test_half_a_character_is_refused(self):
        """It could be written, and then nobody could read the file."""
        with pytest.raises(ValidationError):
            decided(title="\ud83d")

    def test_nothing_that_was_said_about_an_outdated_document_holds_for_a_current_one(self):
        said = decided("outdated", reason="replaced", replaced_by=Replacement(title="B"), found_by="model",
                       required_for="Contract 7", evidence="B replaces it.", evidence_from="B",
                       also_at=("https://b.example.com",), page_only=True)
        now, before = said.then("current", "person"), decided("current")
        assert now.model_dump(exclude={"history"}) == before.model_dump(exclude={"history"})
        assert [step.state for step in now.history] == ["outdated", "current"]

    def test_a_decision_about_a_file_is_never_one_about_its_address(self, api, database):
        """What is left of a removed file goes by that removal, which was about another text."""
        upload(api, OLD)
        for point in database.points.values():
            point["payload"]["ingested_at"] = "2026-11-01T10:00:00+00:00"
        decided("removed", NEW)  # a day later
        assert "is hidden now" in run(api)["reports"][0]["problems"][0]
        entry = record.find("HR", "old.txt", record.fingerprint([OLD]))
        assert (entry.state, entry.page_only) == ("hidden", False)

    def test_only_an_outdated_document_is_looked_for_because_something_requires_it(self):
        decided("hidden", required_for="Contract 7")
        assert record.requirements() == set()
        decided("outdated", required_for="Contract 7")
        assert record.requirements() == {"Contract 7"}

    def test_an_error_while_it_is_read_passes(self, api):
        """Too many open files, for example. The file itself is fine."""
        upload(api, OLD)
        change(api, state="hidden")
        record._cache = None
        with patch.object(Path, "read_bytes", side_effect=OSError(24, "Too many open files")):
            assert "Too many open files" in api.get("/api/documents").json()["detail"]
        assert listed(api)["old.txt"]["state"] == upload(api, OLD).json()["state"] == "hidden"

    def test_a_folder_that_cannot_be_entered_stops_marking_and_nothing_else(
            self, api, monkeypatch, tmp_path):
        (tmp_path / "file").write_text("")
        monkeypatch.setattr(record, "FOLDER", tmp_path / "file" / "cleanup")
        answer = upload(api, OLD)
        assert answer.status_code == 200 and "decisions.json" in answer.json()["note"]
        assert [r["source"] for r in search(api)] == ["old.txt"]
        assert api.get("/api/documents").status_code == 503
        change(api, status=503, state="hidden")

    def test_a_record_that_is_missing_beside_backups_was_lost(self, api, database):
        """It said what was removed, so it does not count as an empty one."""
        backups = record.FOLDER / "backups"
        backups.mkdir(parents=True)
        (backups / "2026-11-02T100000-0123456789ab.jsonl.gz").write_bytes(b"")
        answer = upload(api, OLD)
        assert answer.status_code == 200 and "missing" in answer.json()["note"]
        assert "missing" in change(api, status=503, state="hidden").json()["detail"]
        with pytest.raises(record.RecordUnavailable, match="missing"):
            record.start()  # what a removal begins with
        assert not (record.FOLDER / "decisions.json").exists()
        backups.rename(record.FOLDER / "old backups")  # on purpose
        change(api, state="hidden")

    def test_search_knows_what_still_requires_a_document_without_it(self, api):
        upload(api, OLD)
        upload(api, NEW, "new.txt")
        change(api, state="outdated", required_for="Contract 7")
        (record.FOLDER / "decisions.json").write_text("{")
        found = {r["source"]: r.get("required_for")
                 for r in search(api, "Do passwords expire under Contract 7?")}
        assert found == {"old.txt": "Contract 7", "new.txt": None}

    def test_an_index_that_cannot_be_changed_is_reported_and_put_right_by_asking_again(
            self, api, database):
        upload(api, OLD)
        database.refuse = {"batch"}
        answer = change(api, status=503, state="hidden")
        assert "recorded" in answer.json()["detail"]
        assert listed(api)["old.txt"]["state"] == "hidden"
        assert database.marks("old.txt") == [{}]
        database.refuse = set()
        change(api, state="hidden")
        assert database.marks("old.txt")[0]["hidden"] is True

    def test_nothing_changes_when_it_cannot_be_saved(self, api, database):
        upload(api, OLD)
        before = database.copy()
        with patch("forge.cleanup.record.write_json", side_effect=OSError(28, "No space left")):
            answer = change(api, status=503, state="hidden")
        assert "No space left" in answer.json()["detail"]
        assert database.copy() == before

    def test_changes_made_at_the_same_time_are_all_kept(self):
        threads = [threading.Thread(target=decided, kwargs={"name": f"{n}.txt"}) for n in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        record._cache = None
        assert len(record.load()) == 20

    @pytest.mark.parametrize("write", [
        lambda first: record.put(first), lambda first: record.amend(first, title="A"), lambda first: record.start()])
    def test_so_each_waits_until_the_one_before_is_written(self, write):
        writes = threading.Thread(target=write, args=[decided()])
        with record._lock:
            writes.start()
            writes.join(0.2)
            assert writes.is_alive()
        writes.join(10)
        assert not writes.is_alive()

    def test_a_file_put_back_by_hand_is_noticed(self):
        decided(name="a.txt")
        path = record.FOLDER / "decisions.json"
        backup = path.read_text()
        decided(name="b.txt")
        assert [d.source for d in record.load().values()] == ["a.txt", "b.txt"]
        path.write_text(backup)
        assert [d.source for d in record.load().values()] == ["a.txt"]


@pytest.mark.parametrize("change_it", [
    lambda: library.settle("HR", "old.txt", lambda _, decision: decision.then("outdated", "person")),
    lambda: removal.change("HR", "old.txt", lambda _, decision: decision.then("outdated", "person")),
    lambda: removal.remove("HR", "old.txt", lambda _, decision: decision.then("removed", "person"),
                           record.fingerprint([NEW])),
    lambda: removal.answer_left_behind(rules.find(library.load())[0], True),
    lambda: library.put_right(library.load(), {}, []),
])
@pytest.mark.asyncio
async def test_whatever_changes_a_document_waits_for_an_upload_of_it(api, database, change_it):
    upload(api, OLD)
    upload(api, NEW)
    for payload in database.payloads("old.txt"):
        payload["withdrawn"] = True  # which nobody has recorded
    before = database.copy()
    async with changing("HR", "old.txt"):
        waits = asyncio.ensure_future(change_it())
        await asyncio.sleep(0.2)
        assert not waits.done() and database.copy() == before and not record.load()
    await waits
    assert record.load()


@pytest.mark.asyncio
async def test_a_removal_that_was_not_finished_waits_for_that_too(api, database):
    upload(api, OLD)
    kept = database.copy()
    await removal.remove("HR", "old.txt", lambda _, decision: decision.then("removed", "person"),
                         record.fingerprint([OLD]))
    database.points = kept
    async with changing("HR", "old.txt"):
        waits = asyncio.ensure_future(removal.finish(library.load()))
        await asyncio.sleep(0.2)
        assert not waits.done() and database.points
    assert (await waits)[0] == 1 and not database.points


@pytest.mark.asyncio
async def test_an_upload_and_a_mark_at_the_same_moment_do_not_mix(api, database):
    from fastapi import UploadFile
    from io import BytesIO

    from forge.api.routes.cleanup import DocumentChange, change_document
    from forge.api.routes.ingest import upload_document

    upload(api, "\n\n".join(f"Rule {n}. " + "word " * 90 for n in range(30)))
    changed = "\n\n".join(f"Rule {n}, changed. " + "word " * 90 for n in range(30))
    halfway = asyncio.Event()

    async def slowly(texts):
        halfway.set()
        await asyncio.sleep(0.05)
        return [vector(text) for text in texts]

    with patch("forge.core.embeddings.get_embeddings_batch", side_effect=slowly):
        uploading = asyncio.ensure_future(upload_document(
            file=UploadFile(BytesIO(changed.encode()), filename="old.txt"),
            creator="HR", title="", withdrawn=None, replace=True, restore=False))
        await halfway.wait()
        await change_document(DocumentChange(creator="HR", source="old.txt", state="hidden"))
        await uploading
    # The mark waited, so it is about the new text and every passage carries it.
    assert {json.dumps(m, sort_keys=True) for m in database.marks("old.txt")} == {
        '{"hidden": true, "reason": "no longer applies", "withdrawn": true}'}
    assert all("changed" in p["text"] or "Rule" not in p["text"] for p in database.payloads("old.txt"))


class TestATextThatWasStoredInPart:
    """The embedding service failed for one passage. The reply said so."""

    RULES = "\n\n".join(f"Rule {n}. " + " ".join(f"word{n}{i}" for i in range(60)) for n in range(6))

    def upload_part(self, api, fails=3, **fields) -> str:
        async def embed(texts):
            return [None if n == fails else vector(text) for n, text in enumerate(texts)]
        with patch("forge.core.embeddings.get_embeddings_batch", side_effect=embed):
            answer = upload(api, self.RULES, **fields).json()
        assert answer["failed"] == 1
        return answer["state"]

    @pytest.mark.parametrize("state", ["outdated", "hidden"])
    def test_what_was_decided_about_it_holds_for_the_whole_text(self, api, database, state):
        self.upload_part(api)
        change(api, state=state)
        marks = database.marks("old.txt")[0]
        answer = upload(api, self.RULES).json()
        assert (answer["state"], answer["failed"]) == (state, 0)
        assert database.marks("old.txt") == [marks] * (len(database.points))
        assert len(record.load()) == 1

    def test_a_passage_from_before_still_belongs_to_it(self, api, database):
        upload(api, self.RULES)
        change(api, state="hidden")
        self.upload_part(api)
        entry = listed(api)["old.txt"]
        assert (entry["state"], entry["passages"], entry["left_behind"]) == ("hidden", len(database.points), 0)
        change(api, state="current")
        assert database.marks("old.txt") == [{}] * len(database.points)
        assert library.get("HR", "old.txt").text == " ".join(self.RULES.split())

    @pytest.mark.parametrize("fails", [0, 3])
    def test_a_passage_from_before_says_nothing_about_it(self, api, database, fails):
        """A wrong file under this name was hidden, and what it had left behind went with it."""
        upload(api, self.RULES)
        upload(api, OLD)
        change(api, state="hidden")
        assert self.upload_part(api, fails) == "current"
        for _ in range(2):
            assert listed(api)["old.txt"]["state"] == "current"
            assert {json.dumps(marks) for marks in database.marks("old.txt") if not marks.get("hidden")} == {"{}"}
            assert [p["text"] for p in database.payloads("old.txt") if p.get("hidden")] == [OLD]
            run(api)
        assert upload(api, self.RULES).json()["state"] == "current"

    def test_a_mark_that_the_upload_lifts_goes_from_all_of_it(self, api, database):
        upload(api, self.RULES)
        change(api, state="hidden")
        assert self.upload_part(api, withdrawn="false") == "current"
        assert database.marks("old.txt") == [{}] * len(database.points)

    def test_and_one_that_it_sets_goes_to_all_of_it_also_under_a_name_that_is_cut(self, api, database):
        name = "all the rules " * 200 + ".txt"
        upload(api, self.RULES, name)
        assert self.upload_part(api, name=name, withdrawn="true") == "outdated"
        assert database.marks(name[:2000]) == [{"withdrawn": True}] * len(database.points)
