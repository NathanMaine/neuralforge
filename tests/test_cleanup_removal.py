"""Stage 3 of the data clean-up, removing: the backup, the way back, and what stops halfway."""
import asyncio
import gzip
import json
import os
import threading
from unittest.mock import patch

import pytest

from forge import config
from forge.cleanup import library, record, removal, rules
from forge.ingest.upserter import ingest_chunks
from tests.cleanup_api import (
    NEW, OLD, answer, change, decided, finished, listed, run, search, suggested, upload, waited,
)
from tests.memory_qdrant import vector
from tests.nist_forms import fips

REV_2 = ("Withdrawn NIST Technical Series Publication\nThis publication has been withdrawn.\n"
         "Withdrawn Publication Series/Number NIST SP 800-171r2\nTitle Protecting CUI\n")
LONG = "\n\n".join(f"Trip rule {n}. " + "Book it early. " * 30 for n in range(5))
# Each is a passage of its own, however many follow it.
CONTROLS = [f"AC-{n} RULE {n}\nControl: " + "Lock the screen. " * 12 for n in (1, 2, 3)]
NEWER = {"creator": "HR", "source": "new.txt"}


def run_while_a_removal_stops(api, database, suggestion) -> dict:
    """The report of a run during which a person accepts *suggestion* and the database goes away."""
    finish = removal.finish

    async def and_then(documents):
        found = await finish(documents)
        database.refuse = {"delete"}
        reply = await asyncio.to_thread(answer, api, suggestion, "accept", 503)
        assert "next clean-up run" in reply.json()["detail"]
        database.refuse = set()
        return found
    with patch.object(removal, "finish", side_effect=and_then):
        return run(api)["reports"][0]


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    for name, value in (("CLEANUP_AUTO", set()), ("CLEANUP_TRUSTED", set()),
                        ("CLEANUP_MODEL_CHECKS", 0), ("CLEANUP_WAIT_DAYS", 30),
                        ("CLEANUP_QUESTIONS", [])):
        monkeypatch.setattr(config, name, value)


@pytest.fixture
def stages(api, database):
    """A document that was replaced and has been hidden for a month, and the library at each stage."""
    upload(api, LONG, title="Travel 2025")
    upload(api, "The travel desk books all trips.", "new.txt", title="Travel 2026")
    found = {"current": database.copy()}
    assert len(database.payloads("old.txt")) > 3
    change(api, state="outdated", replaced_by=NEWER)
    found["outdated"] = database.copy()
    change(api, state="hidden")
    found["hidden"] = database.copy()
    waited(30)
    return found


def offered(api) -> dict:
    return suggested(run(api))["old.txt"]


def files() -> list:
    folder = record.FOLDER / "backups"
    return sorted(folder.iterdir()) if folder.exists() else []


class TestTheOffer:
    def test_it_comes_after_the_waiting_time(self, api, monkeypatch, stages):
        monkeypatch.setattr(config, "CLEANUP_WAIT_DAYS", 31)
        assert run(api)["suggestions"] == []
        waited(1)
        s = offered(api)
        assert (s["propose"], s["reason"], s["replaced_by"]["source"]) == ("removed", "replaced", "new.txt")
        day = record.about("HR", "old.txt")[-1].decided_at[:10]
        assert s["notes"] == [f"Hidden since {day}. Removing it deletes its {len(stages['hidden']) - 1} passages "
                              f"from the database and keeps a backup."]

    def test_a_change_to_a_hidden_document_does_not_start_it_again(self, api, stages):
        change(api, reason="draft")
        assert offered(api)["propose"] == "removed"

    def test_a_document_that_came_back_in_between_waits_again(self, api, stages):
        change(api, state="outdated")
        change(api, state="hidden")
        assert run(api)["suggestions"] == []

    def test_no_setting_removes_anything_by_itself(self, api, database, monkeypatch, stages):
        monkeypatch.setattr(config, "CLEANUP_AUTO", {"mark", "hide"})
        waited(1000)
        assert offered(api)["propose"] == "removed"
        assert database.copy() == stages["hidden"] and not files()

    def test_what_is_kept_is_not_asked_again(self, api, database, stages):
        assert answer(api, offered(api), "keep").json()["state"] == "hidden"
        assert run(api)["suggestions"] == [] and database.copy() == stages["hidden"]

    def test_not_while_something_requires_it(self, api, stages):
        change(api, required_for="Contract 7")
        assert run(api)["suggestions"] == []

    def test_not_when_nothing_stands_in_for_it(self, api, stages):
        api.delete("/api/ingest/documents", params=NEWER)
        s = offered(api)
        assert s["propose"] == "back"
        answer(api, s, "keep")
        s = offered(api)  # now the person knows, and is told again
        assert s["propose"] == "removed" and "Travel 2026" in s["notes"][1]

    def test_it_says_who_still_names_the_edition(self, api):
        upload(api, "NIST SP 800-61 Rev. 2. Handle incidents.", "SP_800-61_Rev2.txt", "NIST")
        upload(api, "See SP 800-61 Rev. 2. " * 21, "guide.txt", title="Our Guide")
        change(api, "SP_800-61_Rev2.txt", "NIST", state="hidden", replaced_by="Rev. 3")
        waited(30)
        s = suggested(run(api))["SP_800-61_Rev2.txt"]
        assert "deletes its 1 passage from the database" in s["notes"][0]
        assert any("Our Guide names it 21 times" in note for note in s["notes"])

    def test_a_mark_that_only_the_index_has_waits_from_the_day_that_shows_it(self, api, database, stages):
        """An older copy of the record was put back, and it does not know when this was hidden."""
        for point in database.points.values():
            point["payload"]["ingested_at"] = "2026-01-01T00:00:00"
        (record.FOLDER / "decisions.json").write_text('{"decisions": []}')
        for _ in range(2):
            assert run(api)["suggestions"] == [] and listed(api)["old.txt"]["state"] == "hidden"
        waited(30)
        assert "Hidden since" in offered(api)["notes"][0]

    def test_it_says_what_still_requires_the_passages_that_go_with_it(self, api):
        upload(api, REV_2, "800-171.txt", "NIST")
        upload(api, "NIST SP 800-171r3 Protecting CUI", "800-171.txt", "NIST")
        change(api, "800-171.txt", "NIST", state="hidden", replaced_by="Rev. 4")
        waited(30)
        s = suggested(run(api))["800-171.txt"]
        assert s["propose"] == "removed" and any("CMMC Level 2" in note for note in s["notes"])

    def test_a_date_that_nobody_can_read_counts_as_today(self, api, monkeypatch, stages):
        monkeypatch.setattr(config, "CLEANUP_WAIT_DAYS", 1)
        decision = record.about("HR", "old.txt")[-1]
        steps = tuple(step.model_copy(update={"at": "last month"}) for step in decision.history)
        record.put(decision.model_copy(update={"history": steps}))
        found = run(api)
        assert found["suggestions"] == [] and found["reports"][0]["problems"] == []


class TestRemoving:
    def test_a_backup_is_kept_and_everything_else_stays(self, api, database, stages):
        upload(api, OLD, "old.txt", creator="NIST")  # the same name, but another document
        shown = answer(api, offered(api)).json()
        assert (shown["state"], shown["decided_by"], shown["reason"], shown["passages"]) == (
            "removed", "person", "replaced", 0)
        assert {p["payload"]["creator"] for p in database.points.values()
                if p["payload"]["source"] == "old.txt"} == {"NIST"}
        assert len(database.payloads("new.txt")) == 1

        path, = files()
        assert path.name == shown["backup"] and path.name.endswith(".jsonl.gz")
        first, *points = [json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8")]
        assert (first["creator"], first["source"], first["passages"]) == ("HR", "old.txt", len(points))
        gone = {i: p for i, p in stages["hidden"].items() if p["payload"]["source"] == "old.txt"}
        assert {p["id"]: {"vector": p["vector"], "payload": p["payload"]} for p in points} == gone

        entry = next(d for d in api.get("/api/documents").json()["documents"] if d["state"] == "removed")
        assert (entry["title"], entry["backup"]) == ("Travel 2025", path.name)
        assert api.get("/api/cleanup").json()["suggestions"] == [] == run(api)["suggestions"]
        assert "restore=true" in upload(api, LONG).json()["detail"]

    def test_passages_of_earlier_uploads_go_with_it(self, api, database):
        upload(api, OLD)
        upload(api, NEW)
        before = database.copy()
        change(api, state="hidden")
        waited(30)
        only, = run(api)["suggestions"]  # nobody is asked about a part of what goes
        assert only["propose"] == "removed" and "2 passages" in only["notes"][0]
        answer(api, only)
        assert not database.points

        path, = files()
        whole = path.read_bytes()
        lines = gzip.decompress(whole).splitlines()
        path.write_bytes(gzip.compress(b"\n".join(line for line in lines if OLD.encode() not in line)))
        assert "damaged" in change(api, status=503, state="current").json()["detail"]
        path.write_bytes(whole)
        change(api, state="current")
        assert database.copy() == before

    def test_if_the_document_stays_they_can_still_go(self, api):
        upload(api, OLD)
        upload(api, NEW)
        change(api, state="hidden")
        waited(30)
        answer(api, offered(api), "keep")
        assert offered(api)["propose"] == "leftovers"

    def test_the_list_begins_with_what_is_most_urgent(self, api, stages):
        upload(api, OLD, "twice.txt")
        upload(api, OLD, "again.txt")
        upload(api, "One.", "Plan_v1.txt")
        upload(api, "Two.", "Plan_v2.txt")
        upload(api, "Three.", "Plan_v2.txt")
        for name in ("lost.txt", "found.txt"):
            upload(api, f"Where is it? {name}", name)
        change(api, "lost.txt", state="hidden", replaced_by={"creator": "HR", "source": "found.txt"})
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "found.txt"})
        assert [(s["propose"], s["source"]) for s in run(api)["suggestions"]] == [
            ("back", "lost.txt"), ("outdated", "Plan_v1.txt"), ("hidden", "again.txt"),
            ("removed", "old.txt"), ("leftovers", "Plan_v2.txt")]

    @pytest.mark.parametrize("breaks", ["gzip.GzipFile", "os.fsync", "os.replace"])
    def test_nothing_goes_when_the_backup_cannot_be_written(self, api, database, stages, breaks):
        s = offered(api)
        with patch(f"forge.cleanup.removal.{breaks}", side_effect=OSError(28, "No space left")):
            detail = answer(api, s, status=503).json()["detail"]
        assert "Nothing was changed" in detail and "No space left" in detail
        assert database.copy() == stages["hidden"] and listed(api)["old.txt"]["state"] == "hidden"
        assert not files()  # not even half of one
        answer(api, s)

    def test_the_whole_backup_is_on_the_disk_before_anything_goes(self, api, database, stages):
        s, sync, seen = offered(api), os.fsync, []

        def and_look(file):
            seen.append((os.fstat(file).st_size, len(database.payloads("old.txt"))))
            sync(file)
        with patch("os.fsync", side_effect=and_look):
            answer(api, s)
        assert seen[0] == (files()[0].stat().st_size, len(stages["hidden"]) - 1)

    def test_nothing_goes_when_the_backup_reads_back_differently(self, api, database, stages):
        s = offered(api)
        read = removal._read
        with patch.object(removal, "_read", side_effect=lambda name: read(name)[1:]):
            assert "backup" in answer(api, s, status=503).json()["detail"]
        assert database.copy() == stages["hidden"] and listed(api)["old.txt"]["state"] == "hidden"
        assert not files()

    def test_nothing_goes_when_it_cannot_be_recorded(self, api, database, stages):
        s = offered(api)
        with patch("forge.cleanup.record.write_json", side_effect=OSError(28, "No space left")):
            answer(api, s, status=503)
        assert database.copy() == stages["hidden"] and listed(api)["old.txt"]["state"] == "hidden"
        assert not files()  # a full disk does not get fuller with every try

    def test_when_what_replaced_it_has_gone_since(self, api, database, stages):
        s = offered(api)
        api.delete("/api/ingest/documents", params=NEWER)
        assert "Travel 2026" in answer(api, s, status=409).json()["detail"]
        assert len(database.points) == len(stages["hidden"]) - 1

    def test_when_more_would_go_than_the_list_said(self, api, database, stages):
        """The file name was used for another text, and then for the first one again."""
        s = offered(api)
        for text in ("The only copy of another text.", LONG):
            upload(api, text)
        before = database.copy()
        assert "earlier upload" in answer(api, s, status=409).json()["detail"]
        assert database.copy() == before
        now = offered(api)
        assert f"{len(stages['hidden'])} passages" in now["notes"][0]  # one more
        answer(api, now)

    def test_when_it_was_hidden_again_since(self, api, database, stages):
        s = offered(api)
        change(api, state="outdated")
        change(api, state="hidden")
        assert "30 days" in answer(api, s, status=409).json()["detail"]
        assert database.payloads("old.txt")

    def test_when_something_has_come_that_speaks_against_it(self, api, database):
        name = "SP_800-61_Rev2.txt"
        upload(api, "NIST SP 800-61 Rev. 2. Handle incidents.", name, "NIST")
        change(api, name, "NIST", state="hidden", replaced_by="Rev. 3")
        waited(30)
        s = suggested(run(api))[name]
        upload(api, "See SP 800-61 Rev. 2. " * 21, "guide.txt", title="Our Guide")
        assert "Our Guide names it 21 times" in answer(api, s, status=409).json()["detail"]
        assert database.payloads(name)
        answer(api, suggested(run(api))[name])  # now the person has been told
        assert not database.payloads(name)

    @pytest.mark.parametrize("first", [OLD, NEW])
    def test_a_script_that_uploads_every_file_again_brings_nothing_back(self, api, database, first):
        for text in (OLD, NEW):
            upload(api, text)
        change(api, state="hidden")
        waited(30)
        answer(api, offered(api))
        for text in (first, OLD, NEW):
            detail = upload(api, text).json()["detail"]
            assert "restore=true" in detail and "removed" in detail
        assert not database.points
        assert upload(api, first, restore="true").json()["state"] == "current"
        database.points.clear()  # the index is built again
        assert upload(api, first).json()["state"] == "current"

    @pytest.mark.parametrize("name, creator", [("copy.txt", "HR"), ("old.txt", "NIST")])
    def test_under_another_name_it_is_another_document(self, api, stages, name, creator):
        answer(api, offered(api))
        assert upload(api, LONG, name, creator).json()["state"] == "current"

    @pytest.mark.parametrize("states", [["outdated"], ["hidden"], ["outdated", "current"]])
    @pytest.mark.parametrize("goes", ["with the newer text", "by itself"])
    def test_nor_if_the_older_text_was_decided_about_before(self, api, database, states, goes):
        upload(api, OLD)
        for state in states:
            change(api, state=state)
        upload(api, NEW)
        if goes == "with the newer text":
            change(api, state="hidden")
            waited(30)
        s = offered(api)
        assert s["propose"] == ("removed" if goes == "with the newer text" else "leftovers")
        answer(api, s)
        before = database.copy()
        assert upload(api, OLD).status_code == 409
        assert database.copy() == before
        assert upload(api, OLD, restore="true").json()["state"] == "current"
        assert upload(api, OLD).json()["state"] == "current"  # which was decided later

    @pytest.mark.parametrize("stored", ["whole", "in part", "by an earlier version", "in the newer text"])
    def test_an_older_text_is_known_however_it_was_stored(self, api, database, stored):
        async def embed(texts):
            return [None if n == 1 and stored == "in part" else vector(text) for n, text in enumerate(texts)]
        older, newer = "\n\n".join(CONTROLS[:2]), "\n\n".join(CONTROLS)
        with patch("forge.core.embeddings.get_embeddings_batch", side_effect=embed):
            upload(api, older)
        upload(api, newer if stored == "in the newer text" else NEW)
        if stored == "by an earlier version":  # which did not say what text a passage belongs to
            for point in database.points.values():
                del point["payload"]["fingerprint"]
        change(api, state="hidden")
        waited(30)
        answer(api, offered(api))
        assert upload(api, older).status_code == 409

    def test_nor_when_the_database_does_not_answer_at_once(self, api, database):
        for text in (OLD, NEW):
            upload(api, text)
        change(api, state="hidden")
        waited(30)
        answer(api, offered(api))
        for text in (OLD, NEW):
            database.refuse_once = ["scroll"]
            assert upload(api, text).status_code == 409

    def test_a_new_text_is_another_one_even_if_it_takes_back_a_change(self, api):
        def policy(version, days):
            return "\n".join([f"Password policy, version {version}", *(
                f"{n}. Rule {n} of this policy applies to everybody, also to guests." for n in range(30)),
                f"Passwords expire every {days} days."])
        upload(api, policy("1.0", 90))
        upload(api, policy("1.1", 60))
        answer(api, offered(api))  # what 1.0 left behind: its first and its last passage
        assert upload(api, policy("1.0", 90)).status_code == 409
        assert upload(api, policy("1.1", 90)).json()["state"] == "current"

    def test_what_an_earlier_version_stored_is_known_by_what_is_missing(self, api, database):
        """It did not say what text a passage belongs to, and the two texts have one in common."""
        older, newer = "\n\n".join(CONTROLS[:2]), "\n\n".join((CONTROLS[0], CONTROLS[2]))
        for text in (older, newer):
            upload(api, text)
        for point in database.points.values():
            del point["payload"]["fingerprint"]
        s = offered(api)
        assert s["propose"] == "leftovers"
        answer(api, s)
        before = database.copy()
        assert upload(api, older).status_code == 409 and database.copy() == before
        assert upload(api, newer).status_code == 200

    def test_without_its_backup_nobody_knows_that_the_older_text_was_removed(self, api, database):
        for text in (OLD, NEW):
            upload(api, text)
        change(api, state="hidden")
        waited(30)
        answer(api, offered(api))
        files()[0].unlink()
        assert upload(api, NEW).status_code == 409
        assert upload(api, OLD).status_code == 200

    def test_a_text_that_was_stored_in_part_is_removed_whole(self, api, database):
        async def embed(texts):
            return [None if "Trip rule 3" in text else vector(text) for text in texts]
        with patch("forge.core.embeddings.get_embeddings_batch", side_effect=embed):
            assert upload(api, LONG).json()["failed"] == 1
        before = database.copy()
        change(api, state="hidden")
        waited(30)
        answer(api, offered(api))
        assert upload(api, LONG).status_code == 409
        change(api, state="current")
        assert database.copy() == before

    def test_when_the_text_has_changed_since(self, api, database, stages):
        s = offered(api)
        upload(api, "Another text.", replace="true")
        change(api, state="hidden")  # and nobody has approved removing this one
        assert "text" in answer(api, s, status=409).json()["detail"]
        assert database.payloads("old.txt")


class TestStoppingHalfway:
    @pytest.fixture(params=["this version", "an earlier version"])
    def stages(self, request, database, stages):
        """An earlier version of the program did not store whose text a passage is from."""
        if request.param == "an earlier version":
            for points in database.points, *stages.values():
                for point in points.values():
                    del point["payload"]["fingerprint"]
        return stages

    @pytest.fixture
    def stopped(self, api, database, stages):
        """The database went away after the removal was recorded."""
        s = offered(api)
        database.refuse = {"delete"}
        assert "next clean-up run" in answer(api, s, status=503).json()["detail"]
        database.refuse = set()
        assert database.copy() == stages["hidden"] and search(api, "trip rule")[0]["source"] == "new.txt"
        assert listed(api)["old.txt"]["state"] == "removed"

    @pytest.mark.parametrize("gone_already", [0, 2])
    def test_the_next_run_finishes_it(self, api, database, stopped, gone_already):
        left = [i for i, p in database.points.items() if p["payload"]["source"] == "old.txt"]
        for point_id in left[:gone_already]:
            del database.points[point_id]
        report = run(api)["reports"][0]
        assert not database.payloads("old.txt") and database.payloads("new.txt")
        assert (report["put_right"], report["documents"], report["listed"]) == (1, 1, 0)
        assert report["problems"] == []
        assert len(record.load()) == 1  # what was left did not count as another text
        assert run(api)["reports"][0]["put_right"] == 0

    @pytest.mark.parametrize("gone_already", [0, 2])
    def test_it_can_be_undone_instead(self, api, database, stages, stopped, gone_already):
        left = [i for i, p in database.points.items() if p["payload"]["source"] == "old.txt"]
        for point_id in left[:gone_already]:
            del database.points[point_id]
        change(api, state="current")
        assert database.copy() == stages["current"]
        run(api)
        assert database.copy() == stages["current"]

    def test_a_removal_that_stops_during_a_run_is_left_to_the_next_one(self, api, database, stages):
        assert run_while_a_removal_stops(api, database, offered(api))["problems"] == []
        entry = listed(api)["old.txt"]
        assert (entry["state"], entry["backup"]) == ("removed", files()[0].name)
        assert run(api)["reports"][0]["put_right"] == 1
        assert not database.payloads("old.txt")

    def test_nor_one_that_began_before_it(self, api, database, stages):
        """Its backup took a while, so the run had looked for unfinished removals before this one was recorded."""
        s, writing, looked, said = offered(api), threading.Event(), threading.Event(), []
        write, finish = removal._write, removal.finish

        def takes_a_while(*args):
            writing.set()
            assert looked.wait(10)
            return write(*args)

        async def and_then(documents):
            found = await finish(documents)
            database.refuse = {"delete"}
            looked.set()
            await asyncio.to_thread(person.join, 10)
            database.refuse = set()
            return found
        person = threading.Thread(target=lambda: said.append(answer(api, s, status=503).json()["detail"]))
        with patch.object(removal, "_write", side_effect=takes_a_while), \
             patch.object(removal, "finish", side_effect=and_then):
            person.start()
            assert writing.wait(10)
            report = run(api)["reports"][0]
        assert "next clean-up run" in said[0]
        assert (report["put_right"], report["problems"], listed(api)["old.txt"]["state"]) == (0, [], "removed")
        assert run(api)["reports"][0]["put_right"] == 1
        assert not database.payloads("old.txt")

    def test_nor_one_that_stops_while_the_run_marks_others(self, api, database, monkeypatch, stages):
        for name, value in (("CLEANUP_AUTO", {"mark"}), ("CLEANUP_TRUSTED", {"NIST"})):
            monkeypatch.setattr(config, name, value)
        s, find = offered(api), rules.find
        for edition, replaces in (1, None), (2, 1):
            upload(api, fips(191, edition, "Text.", replaces), f"FIPS_191-{edition}.txt", "NIST")

        def and_then(documents):
            found = find(documents)
            database.refuse = {"delete"}
            answer(api, s, status=503)
            database.refuse = set()
            return found
        with patch.object(rules, "find", side_effect=and_then):
            report = run(api)["reports"][0]
        assert (report["marked"], report["problems"]) == (["FIPS_191-1"], [])
        assert listed(api)["old.txt"]["state"] == "removed"

    def test_without_its_backup_nothing_is_deleted(self, api, database, stages, stopped):
        path, = files()
        path.unlink()
        problem, result = run(api)["reports"][0]["problems"]
        assert "Travel 2025" in problem and path.name in problem
        assert "Travel 2025" in result and "hidden now" in result
        assert database.copy() == stages["hidden"] and listed(api)["old.txt"]["state"] == "hidden"
        assert run(api)["reports"][0]["problems"] == []

    @pytest.fixture
    def half(self, database, stopped):
        """Some of its passages are deleted already."""
        for point_id in [i for i, p in database.points.items() if p["payload"]["source"] == "old.txt"][:2]:
            del database.points[point_id]
        return database.copy()

    def test_what_is_left_is_hidden_and_the_report_says_that_it_is_not_all(self, api, database, half):
        files()[0].unlink()
        problem, result = run(api)["reports"][0]["problems"]
        assert "was not finished" in problem and "hidden now" in result and "passages are missing" in result
        assert database.copy() == half and listed(api)["old.txt"]["state"] == "hidden"
        assert run(api)["reports"][0]["problems"] == []
        # Uploading the removed text does not bring it back. Whether this is a part of it, only this version knows.
        known = all("fingerprint" in payload for payload in database.payloads("old.txt"))
        again = upload(api, LONG)
        assert again.json()["state"] == "hidden" if known else again.status_code == 409
        run(api)
        assert "trip rule" not in str(search(api, "trip rule")).lower()

    @pytest.mark.parametrize("state", ["current", "outdated", "hidden"])
    def test_a_decision_about_what_is_left_is_about_no_more_than_that(self, api, database, half, state):
        files()[0].unlink()  # it was damaged
        known = all("fingerprint" in payload for payload in database.payloads("old.txt"))
        change(api, state=state)
        again = upload(api, LONG)
        assert again.json()["state"] == state if known else "was removed" in again.json()["detail"]
        run(api)
        assert listed(api)["old.txt"]["state"] == state
        if not known:
            assert upload(api, LONG, restore="true").json()["state"] == "current"

    @pytest.mark.parametrize("found_again", [False, True])
    def test_it_waits_while_its_backup_cannot_be_read(self, api, database, monkeypatch, half, found_again):
        for name, value in (("CLEANUP_AUTO", {"mark"}), ("CLEANUP_TRUSTED", {"NIST"})):
            monkeypatch.setattr(config, name, value)
        for edition, replaces in (1, None), (2, 1):  # so that there is something to mark
            upload(api, fips(191, edition, "Text.", replaces), f"FIPS_191-{edition}.txt", "NIST")
        if found_again:  # a copy of the index from before it was hidden
            for payload in database.payloads("old.txt"):
                del payload["hidden"]
            assert "old.txt" in {r["source"] for r in search(api, "trip rule")}
        path, left = files()[0], len(database.payloads("old.txt"))
        good = path.read_bytes()
        path.write_bytes(good[:-20])
        for marked in (["FIPS_191-1"], []):
            found = run(api)
            problem, = found["reports"][0]["problems"]
            assert "Travel 2025 was not finished" in problem and path.name in problem and "stays hidden" in problem
            assert found["reports"][0]["marked"] == marked and "old.txt" not in suggested(found)
            entry = listed(api)["old.txt"]
            assert (entry["state"], entry["decided_by"], entry["backup"]) == ("removed", "person", path.name)
            assert len(database.payloads("old.txt")) == left
            assert "old.txt" not in {r["source"] for r in search(api, "trip rule")}
        before = database.copy()
        assert path.name in change(api, state="current", status=503).json()["detail"]  # that would be a part of it
        assert database.copy() == before
        path.write_bytes(good)
        report = run(api)["reports"][0]
        assert (report["problems"], report["put_right"]) == ([], 1) and not database.payloads("old.txt")
        change(api, state="current")
        assert len(database.payloads("old.txt")) == left + 2

    @pytest.fixture(params=["this version", "an earlier version"])
    def two_uploads(self, request, api, database):
        """The removal of a document with passages of an earlier upload stopped before anything was deleted."""
        upload(api, LONG, withdrawn="false")
        upload(api, NEW)
        if request.param == "an earlier version":
            for point in database.points.values():
                del point["payload"]["fingerprint"]
        change(api, state="hidden")
        waited(30)
        s = offered(api)
        database.refuse = {"delete"}
        answer(api, s, status=503)
        database.refuse = set()

    def test_what_is_left_can_be_from_an_earlier_upload(self, api, database, two_uploads):
        """That went with the document, whatever was decided about it before."""
        for point_id in [i for i, p in database.points.items() if p["payload"]["text"] == NEW]:
            del database.points[point_id]
        left, path = set(database.points), files()[0]
        good = path.read_bytes()
        path.write_bytes(good[:-20])
        for _ in range(2):
            found = run(api)
            problem, = found["reports"][0]["problems"]
            assert "was not finished" in problem and "stays hidden" in problem and found["suggestions"] == []
            assert listed(api)["old.txt"]["state"] == "removed" and set(database.points) == left
            assert search(api, "trip rule") == []
        path.write_bytes(good)
        assert run(api)["reports"][0]["problems"] == [] and not database.points

    def test_what_is_left_of_that_is_asked_about_if_the_document_is_whole(self, api, database, two_uploads):
        for point_id in [i for i, p in database.points.items() if p["payload"]["text"] != NEW][:2]:
            del database.points[point_id]
        before = database.copy()
        files()[0].write_bytes(b"")
        found = run(api)
        problem, result = found["reports"][0]["problems"]
        assert "was not finished" in problem and "hidden now" in result and "missing" not in result
        assert suggested(found)["old.txt"]["propose"] == "leftovers"
        assert database.copy() == before and search(api, "trip rule") == []

    def test_while_it_waits_nobody_is_asked_about_what_goes_with_it(self, api, database):
        upload(api, NEW)
        upload(api, LONG)
        change(api, state="hidden")
        waited(30)
        s = offered(api)
        database.refuse = {"delete"}
        answer(api, s, status=503)
        database.refuse = set()
        for point_id in [i for i, p in database.points.items() if p["payload"]["text"] != NEW][:2]:
            del database.points[point_id]
        files()[0].write_bytes(b"")
        found = run(api)
        assert "stays hidden" in found["reports"][0]["problems"][0] and found["suggestions"] == []
        assert listed(api)["old.txt"]["left_behind"] == 1

    @pytest.mark.parametrize("readable", [True, False])
    def test_once_something_else_was_decided_the_list_asks_about_the_rest(self, api, database, half, readable):
        """Nobody has approved deleting it after that."""
        if not readable:
            files()[0].write_bytes(b"")
        upload(api, NEW, withdrawn="false")
        before = database.copy()
        found = run(api)
        assert found["reports"][0]["problems"] == [] and database.copy() == before
        assert suggested(found)["old.txt"]["propose"] == "leftovers"
        assert "trip rule" not in str(search(api, "trip rule")).lower()

    def test_a_backup_that_cannot_be_read_is_mentioned_if_the_name_has_another_text(self, api, database, half):
        files()[0].write_bytes(b"")
        upload(api, NEW)
        found = run(api)
        problem, = found["reports"][0]["problems"]
        assert "Travel 2025 was not finished" in problem and suggested(found)["old.txt"]["propose"] == "leftovers"

    def test_a_backup_that_cannot_be_read_does_not_matter_while_everything_is_there(self, api, database, stopped):
        files()[0].write_bytes(b"")
        problem, result = run(api)["reports"][0]["problems"]
        assert "was not finished" in problem and "hidden now" in result and "missing" not in result
        change(api, state="current")
        assert search(api, "trip rule")[0]["source"] == "old.txt"

    @pytest.mark.parametrize("deleted", [True, False])
    def test_what_happens_to_the_backup_later_is_no_problem(self, api, database, stages, deleted):
        answer(api, offered(api))
        upload(api, NEW)
        if deleted:
            files()[0].unlink()
        else:
            files()[0].write_bytes(b"")
        before = database.copy()
        report = run(api)["reports"][0]
        assert (report["problems"], report["put_right"]) == ([], 0) and database.copy() == before

    def test_only_what_counts_as_removed_is_deleted(self, api, database, stages):
        answer(api, offered(api))
        change(api, state="hidden")
        entry = record.about("HR", "old.txt")[-1]
        record.put(entry.model_copy(update={"backup": files()[0].name}))  # by hand
        assert run(api)["reports"][0]["put_right"] == 0
        assert database.copy() == stages["hidden"]

    def test_what_came_back_in_the_meantime_is_not_deleted(self, api, database, stages):
        answer(api, offered(api))
        entry = record.about("HR", "old.txt")[-1]
        change(api, state="current")
        assert removal._finish(entry) is False and database.copy() == stages["current"]

    def test_a_copy_of_the_index_from_before_does_not_bring_it_back(self, api, database, stages):
        answer(api, offered(api))
        database.points = stages["current"]
        run(api)
        assert not database.payloads("old.txt") and database.payloads("new.txt")

    def test_that_a_removed_text_is_there_again_is_said_also_if_the_run_stops(self, api, database, stages):
        answer(api, offered(api))
        database.points = json.loads(json.dumps(stages["current"]))
        for point in database.points.values():
            point["payload"]["ingested_at"] = "2030-01-01T00:00:00+00:00"  # not what the backup holds
        database.refuse = {"batch"}
        again, stopped = run(api)["reports"][0]["problems"]
        assert "Travel 2025 had been removed" in again and "The run stopped" in stopped
        database.refuse = set()
        run(api)
        assert listed(api)["old.txt"]["state"] == "hidden" and database.payloads("old.txt")[0]["hidden"]

    def test_a_text_that_was_stored_again_is_hidden_and_not_deleted(self, api, database, stages):
        answer(api, offered(api))
        path = record.FOLDER / "decisions.json"
        decisions = path.read_text()
        path.write_text("{")
        assert upload(api, LONG).status_code == 200  # nobody could tell that it was removed
        path.write_text(decisions)
        assert search(api, "trip rule")[0]["source"] == "old.txt"
        report = run(api)["reports"][0]
        assert report["put_right"] == 1 and "hidden now" in report["problems"][0]
        entry = listed(api)["old.txt"]
        assert (entry["state"], entry["decided_by"], entry["backup"]) == ("hidden", "rule", None)
        assert database.payloads("old.txt") and search(api, "trip rule")[0]["source"] == "new.txt"
        waited(30)
        assert offered(api)["propose"] == "removed"

    def test_another_text_under_the_same_name_is_left_alone(self, api, database, stages):
        answer(api, offered(api))
        upload(api, LONG + "\n\nA new rule. " + "Book it late. " * 30)  # it begins with the same passages
        before = database.copy()
        found = run(api)
        assert database.copy() == before
        assert suggested(found)["old.txt"]["found_by"] == "earlier decision"


class TestRestoring:
    @pytest.fixture
    def removed(self, api, database, stages):
        answer(api, offered(api))
        assert not database.payloads("old.txt")
        return listed(api)["old.txt"]["backup"]

    @pytest.mark.parametrize("state", ["current", "outdated", "hidden"])
    def test_it_comes_back_exactly_as_it_was(self, api, database, stages, removed, state):
        shown = change(api, state=state).json()
        assert database.copy() == stages[state]
        assert (shown["state"], shown["decided_by"], shown["backup"]) == (state, "person", None)
        assert shown["reason"] == (None if state == "current" else "replaced")
        assert [f.name for f in files()] == [removed]  # only a person deletes that
        assert run(api)["suggestions"] == []  # and nobody asks to hide it again
        assert upload(api, LONG).json()["state"] == state

    @pytest.mark.parametrize("other", [lambda v: v[::-1], lambda v: [*v, 0.0]])
    def test_with_another_model_its_text_is_embedded_again(self, api, database, removed, other):
        async def other_model(texts):
            return [other(vector(text)) for text in texts]
        with patch("forge.core.embeddings.get_embeddings_batch", side_effect=other_model):
            change(api, state="outdated")
        points = [p for p in database.points.values() if p["payload"]["source"] == "old.txt"]
        texts = [p["payload"]["text"] for p in sorted(points, key=lambda p: p["payload"]["chunk_index"])]
        assert record.fingerprint(texts) == record.about("HR", "old.txt")[-1].fingerprint
        assert all(p["vector"] == other(vector(f"old\n{p['payload']['text']}")) for p in points)
        assert {json.dumps(m) for m in database.marks("old.txt")} == {json.dumps(
            {"withdrawn": True, "reason": "replaced", "replaced_by": "Travel 2026"})}

    def test_an_article_is_embedded_again_without_a_name(self, api, database):
        address = "https://blog.example.com/on-passwords"
        asyncio.run(ingest_chunks([OLD], "Blog", "On passwords", address, "blog"))
        change(api, address, "Blog", state="hidden")
        waited(30)
        answer(api, suggested(run(api))[address])

        async def other_model(texts):
            return [vector(text)[::-1] for text in texts]
        with patch("forge.core.embeddings.get_embeddings_batch", side_effect=other_model):
            change(api, address, "Blog", state="current")
        point, = database.points.values()
        assert point["vector"] == vector(OLD)[::-1]

    @pytest.mark.parametrize("title", ["Travel 2025", "", "old_file"])
    def test_the_same_model_is_recognised_whatever_name_was_embedded(self, api, database, title):
        upload(api, OLD, "my_old.txt", title=title)
        before = database.copy()
        change(api, "my_old.txt", state="hidden")
        waited(30)
        answer(api, suggested(run(api))["my_old.txt"])
        change(api, "my_old.txt", state="current")
        assert database.copy() == before

    def test_not_without_the_embedding_service(self, api, database, removed):
        async def none(texts):
            return [None for _ in texts]
        before = database.copy()
        with patch("forge.core.embeddings.get_embeddings_batch", side_effect=none):
            assert "embedding service" in change(api, status=503, state="current").json()["detail"]
        assert database.copy() == before and listed(api)["old.txt"]["state"] == "removed"

    def test_not_when_the_database_does_not_take_it(self, api, database, removed):
        database.refuse = {"upsert"}
        assert "Nothing was changed" in change(api, status=503, state="current").json()["detail"]
        assert listed(api)["old.txt"]["state"] == "removed"

    def test_half_of_it_does_not_stay(self, api, database, stages, removed):
        put = database.put

        def only_some(path, json=None, **more):
            answered = put(path, {"points": json["points"][:2]}, **more)
            answered.status_code = 500
            return answered
        with patch("forge.core.qdrant_client._put", side_effect=only_some):
            assert "Nothing was changed" in change(api, status=503, state="current").json()["detail"]
        assert not database.payloads("old.txt")
        change(api, state="current")
        assert database.copy() == stages["current"]

    @pytest.fixture
    def after_writing(self, database):
        """Makes the database refuse some things once the passages are written back."""
        def refuse(*operations):
            put = database.put

            def and_then(path, **more):
                answered = put(path, **more)
                database.refuse = set(operations)
                return answered
            return patch("forge.core.qdrant_client._put", side_effect=and_then)
        return refuse

    def test_it_comes_back_whole_or_not_at_all(self, api, database, removed, after_writing):
        before = database.copy()
        with after_writing("scroll"):
            assert "Nothing was changed" in change(api, status=503, state="current").json()["detail"]
        assert database.copy() == before
        database.refuse = set()
        with patch("forge.cleanup.record.write_json", side_effect=OSError(28, "No space left")):
            assert "Nothing was changed" in change(api, status=503, state="current").json()["detail"]
        assert database.copy() == before and listed(api)["old.txt"]["state"] == "removed"

    def test_if_even_that_fails_the_reply_says_so_and_the_next_run_takes_it_back(
            self, api, database, removed, after_writing):
        with after_writing("scroll", "delete"):
            detail = change(api, status=503, state="current").json()["detail"]
        assert "Nothing was changed" not in detail and "still removed" in detail
        assert database.payloads("old.txt")
        database.refuse = set()
        assert search(api, "trip rule")[0]["source"] == "new.txt"
        run(api)
        assert not database.payloads("old.txt")

    @pytest.mark.parametrize("fails", ["embed", "upsert"])
    def test_an_upload_that_fails_leaves_it_removed(self, api, database, removed, fails):
        async def none(texts):
            return [None for _ in texts]
        if fails == "upsert":
            database.refuse = {"upsert"}
            answered = upload(api, LONG, restore="true")
        else:
            with patch("forge.core.embeddings.get_embeddings_batch", side_effect=none):
                answered = upload(api, LONG, restore="true")
        assert answered.status_code == 502 and "Nothing was stored" in answered.json()["detail"]
        database.refuse = set()
        entry = listed(api)["old.txt"]
        assert (entry["state"], entry["backup"]) == ("removed", removed)
        assert upload(api, LONG).status_code == 409
        change(api, state="current")

    def test_an_upload_that_cannot_be_recorded_is_hidden_by_the_next_run(self, api, database, removed):
        with patch("forge.cleanup.record.write_json", side_effect=OSError(28, "No space left")):
            detail = upload(api, LONG, restore="true").json()["detail"]
        assert "was stored" in detail and "No space left" in detail
        run(api)
        assert listed(api)["old.txt"]["state"] == "hidden"
        assert "Upload it again in the same way" in detail
        assert upload(api, LONG, restore="true").json()["state"] == "current"

    @pytest.mark.parametrize("damage", [
        lambda path: path.unlink(),
        lambda path: path.write_bytes(path.read_bytes()[:-20]),
        lambda path: path.write_bytes(b"not packed"),
        lambda path: path.write_bytes(gzip.compress(b"")),
        lambda path: path.write_bytes(gzip.compress(b"\xff\xfe")),
        lambda path: path.write_bytes(gzip.compress(b'{"creator": "HR"}')),
        lambda path: path.write_bytes(gzip.compress(b"[]")),
        lambda path: path.write_bytes(b"\x1f\x8b\x08" + bytes(7) + b"\xff" * 99),  # packed, and then broken
        lambda path: path.write_bytes(gzip.compress(  # one passage is missing
            b"\n".join(gzip.decompress(path.read_bytes()).splitlines()[:-1]))),
        lambda path: path.write_bytes(gzip.compress(
            gzip.decompress(path.read_bytes()).replace(b"early", b"later", 1)))])
    def test_a_damaged_backup_is_said_to_be(self, api, database, removed, damage):
        damage(files()[0])
        before = database.copy()
        detail = change(api, status=503, state="current").json()["detail"]
        assert removed in detail and "Nothing was changed" in detail
        assert database.copy() == before and listed(api)["old.txt"]["state"] == "removed"

    def test_nor_does_another_document_come_out_of_it(self, api, database, removed):
        """The file was replaced by the backup of that one."""
        upload(api, OLD, "other.txt")
        change(api, "other.txt", state="hidden")
        waited(30)
        other = answer(api, suggested(run(api))["other.txt"]).json()["backup"]
        folder, before = record.FOLDER / "backups", database.copy()
        (folder / removed).write_bytes((folder / other).read_bytes())
        assert removed in change(api, status=503, state="current").json()["detail"]
        assert database.copy() == before

    @pytest.mark.parametrize("changed", [
        lambda first, second: [],
        lambda first, second: [first, {**second, "payload": {**second["payload"], "source": "new.txt"}}],
        lambda first, second: [{**first, "payload": {"text": "A rule."}}],
        lambda first, second: [first, {**second, "payload": {**second["payload"], "chunk_index": "1"}}]])
    def test_nor_what_somebody_made_of_it(self, api, database, removed, changed):
        """And they made the checksum fit."""
        first, *points = map(json.loads, gzip.decompress(files()[0].read_bytes()).splitlines())
        lines = [json.dumps(point).encode() + b"\n" for point in changed(*points[:2])]
        first["sha256"] = removal._sha256(lines)
        files()[0].write_bytes(gzip.compress(b"".join([json.dumps(first).encode() + b"\n", *lines])))
        before = database.copy()
        assert "damaged" in change(api, status=503, state="current").json()["detail"]
        assert database.copy() == before

    def test_the_state_has_to_be_given(self, api, database, removed):
        assert "state" in change(api, status=409, required_for="Contract 7").json()["detail"]
        assert not database.payloads("old.txt")

    def test_what_makes_no_sense_is_refused_before_anything_is_stored(self, api, database, stages):
        upload(api, "Travel as you like.", "older.txt")
        change(api, "older.txt", state="outdated", replaced_by={"creator": "HR", "source": "old.txt"})
        answer(api, offered(api))
        database.calls.clear()
        change(api, status=409, state="outdated", replaced_by={"creator": "HR", "source": "older.txt"})
        change(api, status=400, state="current", required_for="Contract 7")
        assert "upsert" not in dict(database.calls)

    def test_when_the_name_has_another_text_now(self, api, database, removed):
        upload(api, NEW)
        change(api, state="outdated")  # is about that text
        assert database.marks("old.txt")[0]["withdrawn"] is True
        detail = change(api, status=409, state="current", backup=removed).json()["detail"]
        assert "Another text" in detail
        assert [p["text"] for p in database.payloads("old.txt")] == [NEW]
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "old.txt"})
        change(api, state="current", backup=removed)
        assert len(database.payloads("old.txt")) > 3

    def test_a_text_that_is_there_again_is_left_as_it_is(self, api, database, removed):
        path = record.FOLDER / "decisions.json"
        decisions = path.read_text()
        path.write_text("{")
        upload(api, LONG)  # nobody could tell that it was removed
        path.write_text(decisions)
        before = database.copy()
        assert change(api, state="current", backup=removed).json()["state"] == "current"
        assert database.copy() == before

    @pytest.mark.parametrize("backup", ["no.jsonl.gz", "../decisions.json", ""])
    def test_only_a_backup_of_this_document_will_do(self, api, removed, backup):
        change(api, status=404, state="current", backup=backup)
        change(api, "new.txt", status=404, state="current", backup=removed)

    def test_whoever_is_too_late_with_that_is_told(self, api, removed):
        change(api, state="outdated", backup=removed)
        detail = change(api, status=404, state="current", backup=removed).json()["detail"]
        assert "brought it back since" in detail
        assert listed(api)["old.txt"]["state"] == "outdated"

    def test_without_a_backup_the_file_has_to_be_uploaded(self, api, removed):
        decision = record.about("HR", "old.txt")[-1]
        record.put(decision.model_copy(update={"backup": None}))
        assert "restore=true" in change(api, status=404, state="current").json()["detail"]

    def test_without_a_name_the_latest_backup_is_meant(self, api, database, removed):
        upload(api, OLD)
        change(api, state="hidden")
        waited(30)
        answer(api, offered(api))
        change(api, state="current")
        assert [p["text"] for p in database.payloads("old.txt")] == [OLD]

    def test_that_is_about_removed_texts_only(self, api, database, stages, removed):
        upload(api, OLD)
        change(api, state="outdated")
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "old.txt"})
        change(api, state="current")
        assert database.copy() == stages["current"]

    @pytest.mark.parametrize("one, other, same", [
        ([2.0, 0.0], [4.0, 0.0], 1.0), ([0.0, 3.0], [0.0, 0.5], 1.0), ([1.0, 0.0], [0.0, 1.0], 0.0),
        ([0.0, 0.0], [1.0, 0.0], 0.0)])
    def test_only_the_direction_of_a_vector_tells_the_model(self, one, other, same):
        assert removal._alike(one, other) == same

    @pytest.fixture
    def two(self, api, removed):
        """Another text was removed under the same name since. The two backups, the earlier one first."""
        upload(api, OLD)
        change(api, state="hidden", reason="draft")
        waited(30)
        answer(api, offered(api))
        return removed, listed(api)["old.txt"]["backup"]

    @pytest.mark.parametrize("state", ["current", "outdated", "hidden"])
    def test_an_earlier_text_can_come_back_and_the_later_one_stays_removed(self, api, database, stages, two, state):
        earlier, later = two
        shown = change(api, state=state, backup=earlier).json()
        assert (shown["state"], shown["reason"]) == (state, None if state == "current" else "replaced")  # no draft
        for _ in range(2):
            assert "was removed" in upload(api, OLD).json()["detail"]
            assert database.copy() == stages[state] and run(api)["reports"][0]["problems"] == []
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "old.txt"})
        change(api, state="current", backup=later)
        assert [p["text"] for p in database.payloads("old.txt")] == [OLD]

    @pytest.mark.parametrize("newer_text", [False, True])
    def test_the_list_has_each_text_that_can_come_back(self, api, database, two, newer_text):
        if newer_text:
            upload(api, NEW)
        entry = record.about("HR", "old.txt")[0]  # and nothing says where this one could come from
        record.put(entry.model_copy(update={"fingerprint": "f" * 64, "backup": None}))
        for d in [d for d in record.about("HR", "old.txt") if d.backup]:
            record.put(d)
        found = api.get("/api/documents").json()
        assert [d["backup"] for d in found["documents"] if d["source"] == "old.txt"] == [None if newer_text else two[1]]
        assert [d["backup"] for d in found["removed_passages"]] == list(two if newer_text else two[:1])
        assert all((d["state"], d["source"]) == ("removed", "old.txt") for d in found["removed_passages"])

    def test_one_that_is_stored_again_all_the_same_is_there_once(self, api, database, stages, removed):
        database.points.update(stages["hidden"])  # an old copy of the database is put back
        found = api.get("/api/documents").json()
        assert [d["backup"] for d in found["documents"] if d["source"] == "old.txt"] == [removed]
        assert found["removed_passages"] == []

    @pytest.mark.parametrize("since", ["current", "hidden", "removed"])
    def test_what_was_decided_about_by_itself_since_does_not_come_along(self, api, database, since):
        """An older text went with this one, and then somebody needed it for a while."""
        def remove() -> str:
            change(api, state="hidden")
            waited(31)
            return answer(api, offered(api)).json()["backup"]
        upload(api, OLD)
        upload(api, NEW)
        both = remove()
        upload(api, OLD, restore="true")
        if since == "removed":
            remove()
        else:
            change(api, state=since)
            api.delete("/api/ingest/documents", params={"creator": "HR", "source": "old.txt"})
        change(api, state="current", backup=both)
        assert [p["text"] for p in database.payloads("old.txt")] == [NEW]
        assert listed(api)["old.txt"]["left_behind"] == 0 and not run(api)["suggestions"]
        assert record.find("HR", "old.txt", record.fingerprint([OLD])).state == since

    def test_whoever_brings_it_back_says_what_they_saw_of_that_text(self, api, database, stages, two):
        earlier, later = (next(d for d in record.about("HR", "old.txt") if d.backup == name) for name in two)
        before = database.copy()
        change(api, status=409, state="current", backup=earlier.backup, decided_at=later.decided_at)
        assert database.copy() == before
        change(api, state="current", backup=earlier.backup, decided_at=earlier.decided_at)
        assert database.copy() == stages["current"]

    def test_nothing_of_it_stays_if_it_would_replace_itself_by_now(self, api, database, removed):
        before = database.copy()
        with patch("forge.cleanup.library.settle_now", side_effect=library.InACircle("It replaces itself.")):
            change(api, status=409, state="outdated")
        assert database.copy() == before and listed(api)["old.txt"]["state"] == "removed"

    @pytest.mark.parametrize("named", [True, False])
    def test_without_a_usable_backup_a_change_is_about_the_text_of_today(
            self, api, database, removed, named):
        files()[0].unlink()
        if not named:
            decision = record.about("HR", "old.txt")[-1]
            record.put(decision.model_copy(update={"backup": None}))
        upload(api, NEW)
        change(api, state="outdated")
        assert [p["text"] for p in database.payloads("old.txt")] == [NEW]
        assert database.marks("old.txt")[0]["withdrawn"] is True

    def test_nor_does_a_damaged_one_stand_in_the_way_of_a_text_that_was_stored_in_part(
            self, api, database, removed):
        files()[0].write_bytes(b"")

        async def embed(texts):
            return [None, *map(vector, texts[1:])]
        with patch("forge.core.embeddings.get_embeddings_batch", side_effect=embed):
            assert upload(api, "\n\n".join(CONTROLS)).json()["failed"] == 1
        change(api, state="outdated")
        assert [marks["withdrawn"] for marks in database.marks("old.txt")] == [True, True]

    def test_a_backup_that_is_asked_for_has_to_be_there(self, api, database, removed):
        files()[0].unlink()
        upload(api, NEW)
        before = database.copy()
        detail = change(api, status=503, state="outdated", backup=removed).json()["detail"]
        assert removed in detail and "No such file" in detail
        assert database.copy() == before

    def test_uploading_it_again_brings_it_back_too(self, api, removed):
        assert upload(api, LONG, restore="true").json()["state"] == "current"
        entry = listed(api)["old.txt"]
        assert (entry["state"], entry["backup"]) == ("current", None)


class TestWhatAnEarlierUploadLeftBehind:
    @pytest.fixture
    def suggestion(self, api, database):
        upload(api, OLD)
        upload(api, NEW, title="Passwords")
        self.before = database.copy()
        return offered(api)

    def removed(self, api):
        return api.get("/api/documents").json()["removed_passages"]

    def test_it_goes_and_the_document_stays(self, api, database, suggestion):
        assert (suggestion["propose"], suggestion["found_by"]) == ("leftovers", "left behind")
        shown = answer(api, suggestion).json()
        assert [p["text"] for p in database.payloads("old.txt")] == [NEW]
        assert listed(api)["old.txt"]["state"] == "current" and listed(api)["old.txt"]["left_behind"] == 0
        assert self.removed(api) == [shown]
        assert (shown["title"], shown["found_by"], shown["evidence"], shown["backup"]) == (
            "Passwords", "left behind", suggestion["evidence"], files()[0].name)
        assert api.get("/api/cleanup").json()["suggestions"] == [] == run(api)["suggestions"]

    def test_it_is_listed_apart_from_removed_documents(self, api, suggestion):
        answer(api, suggestion)
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "old.txt"})
        decided("removed", name="plan.txt")
        assert list(listed(api)) == ["plan.txt"]
        assert [entry["source"] for entry in self.removed(api)] == ["old.txt"]

    def test_it_can_be_put_back(self, api, database, suggestion):
        backup = answer(api, suggestion).json()["backup"]
        change(api, state="current", backup=backup)
        assert database.copy() == self.before and self.removed(api) == []
        assert run(api)["suggestions"] == []  # a person wanted it back

    def test_so_can_what_two_uploads_left_behind(self, api, database, suggestion):
        upload(api, "Passwords are gone.")
        before = database.copy()
        change(api, state="current", backup=answer(api, offered(api)).json()["backup"])
        assert database.copy() == before

    def test_a_passage_that_the_text_of_today_has_too_stays_as_it_is(self, api, database):
        upload(api, "\n\n".join(CONTROLS[:2]))
        upload(api, CONTROLS[2])
        backup = answer(api, offered(api)).json()["backup"]
        upload(api, "\n\n".join((CONTROLS[0], CONTROLS[2])))
        before = database.copy()
        change(api, state="current", backup=backup)
        after = database.copy()
        assert len(after) == len(before) + 1 and {point_id: after[point_id] for point_id in before} == before

    def test_it_follows_what_was_decided_since(self, api, database, suggestion):
        backup = answer(api, suggestion).json()["backup"]
        change(api, state="hidden")
        change(api, state="current", backup=backup)
        assert search(api) == [] and len(database.payloads("old.txt")) == 2
        change(api, state="current")
        assert database.copy() == self.before

    def test_when_it_is_the_current_text_by_now(self, api, database, suggestion):
        backup = answer(api, suggestion).json()["backup"]
        upload(api, OLD, restore="true")
        before = database.copy()
        change(api, state="current", backup=backup)
        assert database.copy() == before and self.removed(api) == []

    def test_not_if_that_text_was_decided_about_since(self, api, database, suggestion):
        backup = answer(api, suggestion).json()["backup"]
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "old.txt"})
        upload(api, OLD, restore="true")
        change(api, state="hidden")
        waited(31)
        answer(api, offered(api))
        upload(api, NEW)
        before = database.copy()
        assert "decided about" in change(api, status=409, state="current", backup=backup).json()["detail"]
        assert database.copy() == before and backup in [d["backup"] for d in self.removed(api)]

    def test_it_comes_back_beside_its_document_or_not_at_all(self, api, database, suggestion):
        backup = answer(api, suggestion).json()["backup"]
        change(api, status=409, state="outdated", backup=backup)
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "old.txt"})
        assert "not in the library" in change(
            api, status=409, state="current", backup=backup).json()["detail"]
        assert not database.points

    def test_with_another_model_it_stays_the_older_text(self, api, database, suggestion):
        backup = answer(api, suggestion).json()["backup"]

        async def other_model(texts):
            return [vector(text)[::-1] for text in texts]
        with patch("forge.core.embeddings.get_embeddings_batch", side_effect=other_model):
            change(api, state="current", backup=backup)
        assert [p["text"] for p in database.payloads("old.txt")] == [OLD, NEW]
        assert {i: p["payload"] for i, p in database.points.items()} == {
            i: p["payload"] for i, p in self.before.items()}

    def test_what_is_kept_is_asked_again_only_for_another_text(self, api, database, suggestion):
        answer(api, suggestion, "keep")
        answer(api, suggestion, status=409)  # on a page that was loaded before
        assert database.copy() == self.before
        assert api.get("/api/cleanup").json()["suggestions"] == [] == run(api)["suggestions"]
        upload(api, "Passwords are gone.")
        s = offered(api)
        assert s["propose"] == "leftovers" and s["evidence"].startswith("2 passages")

    def test_nor_for_the_same_passages_in_another_order(self, api, database, suggestion):
        last = "Passwords are gone."
        upload(api, last)
        answer(api, offered(api), "keep")
        for text in (OLD, last):  # now NEW is older than OLD
            upload(api, text)
        assert [p.text for p in library.get("HR", "old.txt").left_behind] == [NEW, OLD]
        assert run(api)["suggestions"] == []

    @pytest.mark.parametrize("what", ["accept", "keep"])
    def test_something_else_is_left_behind_now(self, api, database, suggestion, what):
        upload(api, "Passwords are gone.")
        before = database.copy()
        answer(api, suggestion, what, status=409)
        api.delete("/api/ingest/documents", params={"creator": "HR", "source": "old.txt"})
        answer(api, suggestion, what, status=404)
        assert not record.load() and len(before) == 3

    def test_when_it_stops_halfway_the_next_run_finishes(self, api, database, suggestion):
        database.refuse = {"delete"}
        answer(api, suggestion, status=503)
        database.refuse = set()
        assert database.copy() == self.before
        assert run(api)["reports"][0]["put_right"] == 1
        assert [p["text"] for p in database.payloads("old.txt")] == [NEW]

    @pytest.fixture
    def half(self, api, database):
        """The removal of several passages stopped after two, and its backup cannot be read now."""
        upload(api, LONG)
        upload(api, NEW)
        s = offered(api)
        database.refuse = {"delete"}
        answer(api, s, status=503)
        database.refuse = set()
        for point_id in [i for i, p in database.points.items() if p["payload"]["text"] != NEW][:2]:
            del database.points[point_id]
        path, = files()
        good = path.read_bytes()
        path.write_bytes(good[:-20])
        return lambda: path.write_bytes(good)

    def test_what_is_left_of_it_waits_for_the_backup_or_an_answer(self, api, database, half):
        before = database.copy()
        for _ in range(2):
            found = run(api)
            problem, = found["reports"][0]["problems"]
            assert "was not finished" in problem and files()[0].name in problem
            s = suggested(found)["old.txt"]
            assert s["propose"] == "leftovers" and s["evidence"].startswith(f"{len(before) - 1} passages")
            assert database.copy() == before
        half()
        report = run(api)["reports"][0]
        assert (report["put_right"], report["problems"]) == (1, [])
        assert [p["text"] for p in database.payloads("old.txt")] == [NEW]

    @pytest.mark.parametrize("what", ["keep", "accept"])
    def test_an_answer_about_the_rest_holds_when_the_backup_can_be_read_again(self, api, database, half, what):
        rest = database.copy()
        answer(api, offered(api), what)
        before = database.copy()
        assert (before == rest) == (what == "keep") and (len(before) == 1) == (what == "accept")
        assert len(files()) == (1 if what == "keep" else 2)
        for repair in (lambda: None), half:
            repair()
            found = run(api)
            assert (found["reports"][0]["problems"], found["suggestions"]) == ([], [])
            assert database.copy() == before

    def test_a_damaged_backup_does_not_matter_once_it_is_finished(self, api, database, suggestion):
        answer(api, suggestion)
        files()[0].write_bytes(b"")
        upload(api, "Passwords are gone.")  # the document of that time is left behind now
        found = run(api)
        assert found["reports"][0]["problems"] == []
        assert suggested(found)["old.txt"]["propose"] == "leftovers"

    def test_when_that_happens_during_a_run_it_is_left_to_the_next_one(self, api, database, suggestion):
        assert run_while_a_removal_stops(api, database, suggestion)["problems"] == []
        assert database.copy() == self.before and len(self.removed(api)) == 1
        assert run(api)["reports"][0]["put_right"] == 1
        assert [p["text"] for p in database.payloads("old.txt")] == [NEW]

    def test_the_same_text_can_be_left_behind_again(self, api, database, suggestion):
        answer(api, suggestion)
        assert upload(api, OLD).status_code == 409  # a script does not bring it back
        upload(api, OLD, restore="true")     # and now NEW is left behind
        answer(api, offered(api))
        upload(api, NEW, restore="true")     # and now OLD again
        s = offered(api)
        assert s["propose"] == "leftovers"
        answer(api, s)
        assert [p["text"] for p in database.payloads("old.txt")] == [NEW]
        assert run(api)["suggestions"] == []

    @pytest.mark.parametrize("fails", ["scroll", "record"])
    def test_it_comes_back_with_its_decision_or_not_at_all(self, api, database, suggestion, fails):
        backup = answer(api, suggestion).json()["backup"]
        before, put = database.copy(), database.put

        def and_then(path, **more):
            answered = put(path, **more)
            database.refuse = {fails}
            return answered
        write = record.write_json if fails == "scroll" else OSError(28, "No space left")
        with patch("forge.core.qdrant_client._put", side_effect=and_then), \
             patch("forge.cleanup.record.write_json", side_effect=write):
            detail = change(api, status=503, state="current", backup=backup).json()["detail"]
        database.refuse = set()
        assert "Nothing was changed" in detail
        assert database.copy() == before and len(self.removed(api)) == 1

    def test_it_says_what_still_requires_it(self, api, database):
        """Both editions were uploaded under one file name."""
        upload(api, REV_2, "800-171.txt", "NIST")
        upload(api, "NIST SP 800-171r3 Protecting CUI", "800-171.txt", "NIST")
        s = suggested(run(api))["800-171.txt"]
        assert s["propose"] == "leftovers" and "CMMC Level 2" in s["notes"][0]

    def test_a_decision_about_it_is_none_about_the_document(self, api, suggestion):
        answer(api, suggestion)
        assert upload(api, NEW).json()["note"] is None
        assert finished(api)["suggestions"] == [] == run(api)["suggestions"]
