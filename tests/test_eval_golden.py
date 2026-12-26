"""Golden question harness: question sets, checks against the files, scoring and reports."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from forge.eval import golden

_SET = Path(__file__).resolve().parent.parent / "eval" / "compliance_questions.jsonl"


def _q(**over):
    base = {"id": "q1", "question": "What is the deadline?", "expected_sources": ["clause.txt"],
            "expected_facts": ["72 hours"]}
    return golden.Question.model_validate({**base, **over})


def _write(tmp_path, *lines):
    path = tmp_path / "set.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _line(**over):
    return _q(**over).model_dump_json()


class TestLoadSet:
    def test_reads_json_lines_and_skips_blank_and_comment_lines(self, tmp_path):
        path = _write(tmp_path, "# a comment", "", _line(), _line(id="q2"))

        assert [q.id for q in golden.load_set(path)] == ["q1", "q2"]

    @pytest.mark.parametrize("bad, needle", [
        ("{not json", "line 1"),
        (json.dumps({"id": "q1", "question": " "}), "blank"),
        (json.dumps({"id": "q1", "question": "x", "expected_fact": ["a"]}), "line 1"),
    ])
    def test_a_bad_line_is_named(self, tmp_path, bad, needle):
        with pytest.raises(ValueError, match=needle):
            golden.load_set(_write(tmp_path, bad))

    def test_duplicate_ids_and_empty_sets_are_refused(self, tmp_path):
        with pytest.raises(ValueError, match="duplicate"):
            golden.load_set(_write(tmp_path, _line(), _line()))
        with pytest.raises(ValueError, match="no questions"):
            golden.load_set(_write(tmp_path, "# nothing"))


@pytest.mark.parametrize("text, fact, found", [
    ("within 72 hours of discovery", "72 hours", True),
    ("within 172 hours", "72 hours", False),
    ("a score of 110 points", "11", False),
    ("Multi\u2010factor  authentication", "multi-factor authentication", True),
    ("Clear, Purge, and Destroy", "purge | degauss", True),
    # Markdown emphasis in an answer is not part of the words.
    ("There are **three** security control baselines", "three security control baselines", True),
    ("It has `17` __requirement__ families", "17 requirement families", True),
    ("write to web_ptsmh@navy.mil", "web_ptsmh@navy.mil", True),
    # A figure inside another figure or a document number is a different figure.
    ("validated to FIPS-203", "-203", False),
    ("see pages 201-203", "-203", False),
    ("the score can fall to -203.", "-203", True),
    ("more than 10,000 records", "10", False),
    ("within 1.5 days", "5 days", False),
    ("section 3.1.12 applies", "3.1.1", False),
    ("in phase 1.", "phase 1", True),
])
def test_facts_match_whole_words_however_they_are_punctuated(text, fact, found):
    assert golden.has(golden.norm(text), fact) is found


class TestVerify:
    def _folder(self, tmp_path):
        (tmp_path / "05_Clauses").mkdir()
        (tmp_path / "05_Clauses" / "clause.txt").write_text("Report within 72 hours.", encoding="utf-8")
        (tmp_path / "old.txt").write_text("Report within 96 hours.", encoding="utf-8")
        return str(tmp_path)

    def test_a_source_is_found_by_its_file_name_in_any_folder(self, tmp_path):
        assert golden.verify_set([_q()], self._folder(tmp_path)) == []

    @pytest.mark.parametrize("over, needle", [
        ({"expected_facts": ["24 hours"]}, "not found in any expected source"),
        ({"expected_sources": ["missing.txt"]}, "not found in the knowledge folder"),
        ({"expected_sources": [], "expected_facts": ["72 hours"]}, "need expected_sources"),
        ({"forbidden_facts": ["96 hours"]}, "needs forbidden_sources"),
        ({"forbidden_sources": ["old.txt"], "forbidden_facts": ["72 hours"]}, "also in an expected source"),
    ])
    def test_a_wrong_expectation_cannot_hide_behind_a_pass(self, tmp_path, over, needle):
        problems = golden.verify_set([_q(**over)], self._folder(tmp_path))

        assert any(needle in p for p in problems), problems

    def test_two_files_with_the_same_name_are_refused(self, tmp_path):
        folder = self._folder(tmp_path)
        (tmp_path / "clause.txt").write_text("72 hours", encoding="utf-8")

        assert any("more than one" in p for p in golden.verify_set([_q()], folder))


def _hit(source, text):
    return {"source": source, "text": text}


class TestScoring:
    def test_search_finds_the_rank_and_the_missing_facts(self):
        score = golden.score_search(_q(), [_hit("other.pdf", "x"), _hit("clause.txt", "72 hours")], k=8)

        assert score["hit"] and score["rank"] == 2 and score["facts_missing"] == []

    def test_search_counts_only_the_top_k(self):
        score = golden.score_search(_q(), [_hit("other.pdf", "x"), _hit("clause.txt", "72 hours")], k=1)

        assert not score["hit"] and score["facts_missing"] == ["72 hours"]

    def test_an_answer_that_states_an_old_figure_is_caught(self):
        q = _q(forbidden_sources=["old.txt"], forbidden_facts=["96 hours"])

        assert golden.score_answer(q, "You have 96 hours.")["forbidden_facts"] == ["96 hours"]
        labelled = golden.score_answer(q, "It is 72 hours. It was previously 96 hours.")
        assert labelled["forbidden_facts"] == [] and labelled["forbidden_labelled"] == ["96 hours"]

    def test_an_old_marker_counts_only_for_its_own_sentence(self):
        q = _q(forbidden_sources=["old.txt"], forbidden_facts=["14 families"])

        stated = golden.score_answer(q, "The older handbook is long. There are 14 families.")
        abbreviated = golden.score_answer(q, "Previously, under Rev. 2, there were 14 families.")

        assert stated["forbidden_facts"] == ["14 families"]
        assert abbreviated["forbidden_facts"] == [] and abbreviated["forbidden_labelled"] == ["14 families"]


class TestRun:
    def test_summarizes_search_and_chat_by_category(self):
        questions = [_q(), _q(id="q2", category="control")]

        report = golden.run(
            questions, mode="all", k=8,
            search=lambda question, k: [_hit("clause.txt", "72 hours")],
            chat=lambda question: {"answer": "Within 72 hours."},
        )

        assert report["summary"]["search"]["hit_rate"] == 1.0
        assert report["summary"]["search"]["by_category"]["control"]["questions"] == 1
        assert report["summary"]["chat"]["fact_rate"] == 1.0
        assert golden.exit_code(report, fail_under=0.9) == 0

    def test_a_failed_request_is_reported_and_fails_the_run(self):
        def boom(question, k):
            raise RuntimeError("down")

        report = golden.run([_q()], mode="search", search=boom)

        assert report["summary"]["search"]["errors"] == 1
        assert "down" in golden.format_report(report)
        assert golden.exit_code(report, None) == 1


class TestSummaries:
    def _report(self, questions, results, answers=None):
        answers = answers or {}
        return golden.run(questions, mode="all", k=8, search=lambda question, k: results[question],
                          chat=lambda question: {"answer": answers.get(question, "no idea")})

    def test_rates_count_what_was_found_and_what_was_wrong(self):
        forbid = {"forbidden_sources": ["old.txt"], "forbidden_facts": ["96 hours"]}
        questions = [_q(question="a", **forbid), _q(id="q2", question="b", category="control", **forbid)]

        report = self._report(
            questions,
            {"a": [_hit("clause.txt", "72 hours")], "b": [_hit("old.txt", "96 hours"), _hit("clause.txt", "x")]},
            {"a": "72 hours", "b": "96 hours"})
        search, chat = report["summary"]["search"], report["summary"]["chat"]

        assert (search["hit_rate"], search["fact_rate"], search["mrr"], search["forbidden_rate"]) == (
            1.0, 0.5, 0.75, 0.5)
        assert search["by_category"]["control"]["fact_rate"] == 0.0
        assert (chat["fact_rate"], chat["forbidden_fact_rate"]) == (0.5, 0.5)
        missed = self._report([_q(question="c", category="version")], {"c": [_hit("other.pdf", "x")]})
        assert missed["summary"]["search"]["by_category"]["version"]["hit_rate"] == 0.0
        assert chat["by_category"]["control"]["fact_rate"] == 0.0

    def test_a_question_that_expects_no_facts_or_sources_is_left_out_of_that_rate(self):
        questions = [_q(question="a"), golden.Question(id="q2", question="b")]

        search = self._report(questions, {"a": [_hit("clause.txt", "nothing")], "b": []})["summary"]["search"]

        assert (search["hit_rate"], search["fact_rate"], search["mrr"]) == (1.0, 0.0, 1.0)
        assert search["by_category"]["lookup"] == {"questions": 2, "hit_rate": 1.0, "fact_rate": 0.0}

    def test_a_failed_request_does_not_count_as_free_of_old_material(self):
        def boom(*args):
            raise RuntimeError("down")

        q = _q(forbidden_sources=["old.txt"], forbidden_facts=["96 hours"])
        summary = golden.run([q], mode="all", search=boom, chat=boom)["summary"]

        assert summary["search"]["forbidden_rate"] is None
        assert summary["chat"]["forbidden_fact_rate"] is None

    def test_a_right_document_rate_under_the_floor_fails_the_run(self):
        report = golden.run([_q()], mode="search", search=lambda question, k: [_hit("other.pdf", "x")])

        assert golden.exit_code(report, fail_under=0.5) == 1
        assert golden.exit_code(report, fail_under=None) == 0


class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, *args):
        return json.dumps(self.payload).encode()


def test_an_answer_given_without_retrieval_is_an_error(monkeypatch):
    payload = {"choices": [{"message": {"content": "72 hours"}}],
               "neuralforge_provenance": {"retrieval_error": "embedding service unavailable"}}
    monkeypatch.setattr(golden._OPENER, "open", lambda request, timeout: _Reply(payload))
    _, chat = golden.make_callers("http://127.0.0.1:8090", timeout=5)

    report = golden.run([_q()], mode="chat", chat=chat)

    assert report["summary"]["chat"]["errors"] == 1
    assert "embedding service unavailable" in report["results"][0]["chat"]["error"]


@pytest.mark.parametrize("key", ["secret-value\r", "secret-value\r\n", "secret\nvalue"])
def test_the_api_key_never_reaches_a_report(monkeypatch, key):
    seen = []
    monkeypatch.setenv("NEURALFORGE_API_KEY", key)

    def refuse_bad_headers(request, timeout):
        value = request.get_header("X-api-key")
        if value != value.strip() or "\n" in value:
            raise ValueError(f"Invalid header value {value!r}")
        seen.append(value)
        return _Reply({"results": []})

    monkeypatch.setattr(golden._OPENER, "open", refuse_bad_headers)
    search, _ = golden.make_callers("http://127.0.0.1:8090", timeout=5)

    report = golden.run([_q()], mode="search", search=search)

    assert "secret" not in json.dumps(report) and "secret" not in golden.format_report(report)


def test_a_redirect_is_not_followed():
    assert any(isinstance(h, golden._NoRedirect) for h in golden._OPENER.handlers)
    assert golden._NoRedirect().redirect_request(None, None, 302, "Found", {}, "http://elsewhere") is None


@pytest.mark.parametrize("options", [["--mode", "chat", "--fail-under", "0.9"], ["--out", "no/such/dir/r.json"]])
def test_options_that_cannot_work_are_refused_before_any_question(tmp_path, monkeypatch, options):
    asked = []
    monkeypatch.setattr(golden._OPENER, "open", lambda request, timeout: asked.append(request))
    path = _write(tmp_path, _line())

    with pytest.raises(SystemExit) as stop:
        golden.main(["run", "--set", path, *options])

    assert stop.value.code == 2 and asked == []


@pytest.mark.parametrize("mode,given", [("search", "chat"), ("chat", "search"), ("all", "search")])
def test_a_mode_without_its_caller_is_refused_before_any_question(mode, given):
    asked = []
    questions = [golden.Question(id="a", question="what?")]

    with pytest.raises(ValueError, match="needs a"):
        golden.run(questions, mode=mode, **{given: lambda *args: asked.append(args)})

    assert asked == []


def test_requests_carry_the_api_key(monkeypatch):
    seen = []

    class _Reply:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, *args):
            return json.dumps({"results": [], "choices": [{"message": {"content": "ok"}}]}).encode()

    monkeypatch.setenv("NEURALFORGE_API_KEY", "k" * 32)
    monkeypatch.setattr(golden._OPENER, "open", lambda request, timeout: seen.append(request) or _Reply())
    search, chat = golden.make_callers("http://127.0.0.1:8090/", timeout=5)

    search("what?", 3)
    chat("what?")

    assert [r.full_url.split("?")[0] for r in seen] == [
        "http://127.0.0.1:8090/api/search", "http://127.0.0.1:8090/v1/chat/completions"]
    assert all(r.get_header("X-api-key") == "k" * 32 for r in seen)
    # Two runs of one set must be comparable, so answers are asked for without sampling.
    assert json.loads(seen[1].data)["temperature"] == 0


def test_the_committed_question_set_loads_and_covers_each_kind():
    questions = golden.load_set(str(_SET))

    assert len(questions) >= 50
    assert {q.category for q in questions} == {"lookup", "control", "version", "decision"}
    assert all(q.expected_sources and q.expected_facts for q in questions)


_CHAT_REPLY = {
    "model": "test-model-8b",
    "choices": [{"message": {"content": "Within 72 hours."}}],
    "usage": {"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 1000},
    "neuralforge_provenance": {"passages": [
        {"source": "clause.txt", "title": "t", "chunk_index": 3, "score": 0.8, "withdrawn": False}]},
}
_HEALTH = {"status": "healthy", "version": "9.9.9", "services": {"guardrails": {"enabled": True}}}


@pytest.fixture
def server(monkeypatch):
    """A running instance; collects the requests it was sent."""
    seen = []

    def answer(request, timeout):
        seen.append(request)
        return _Reply(_HEALTH if request.full_url.endswith("/health") else _CHAT_REPLY)

    monkeypatch.delenv("NEURALFORGE_API_KEY", raising=False)
    monkeypatch.setattr(golden._OPENER, "open", answer)
    return seen


def _run_chat(tmp_path, *options):
    out = tmp_path / "report.json"
    path = _write(tmp_path, _line(), _line(id="q2"))
    code = golden.main(["run", "--set", path, "--mode", "chat", "--out", str(out), *options])
    return code, json.loads(out.read_text()) if out.exists() else None


class TestWhatARunRecords:
    def test_a_report_says_what_was_measured(self, tmp_path, server):
        _, report = _run_chat(tmp_path, "--note", "image abc123")

        setup = report["setup"]
        digest = hashlib.sha256((tmp_path / "set.jsonl").read_bytes()).hexdigest()
        assert (setup["set"], setup["set_sha256"]) == ("set.jsonl", digest)
        assert setup["server"] == _HEALTH
        assert setup["models"] == ["test-model-8b"]
        assert setup["note"] == "image abc123"
        assert setup["retrieval"] is True
        assert datetime.fromisoformat(setup["started"]).tzinfo is not None

    def test_a_report_counts_the_tokens(self, tmp_path, server):
        _, report = _run_chat(tmp_path)

        summary = report["summary"]["chat"]
        assert (summary["prompt_tokens"], summary["completion_tokens"]) == (1800, 200)

    def test_each_answer_keeps_the_passages_it_was_given(self, tmp_path, server):
        _, report = _run_chat(tmp_path)

        assert report["results"][0]["chat"]["passages"] == _CHAT_REPLY["neuralforge_provenance"]["passages"]

    def test_a_server_that_cannot_describe_itself_does_not_stop_the_run(self, tmp_path, monkeypatch):
        def answer(request, timeout):
            if request.full_url.endswith("/health"):
                raise OSError("no route")
            return _Reply(_CHAT_REPLY)

        monkeypatch.setattr(golden._OPENER, "open", answer)
        code, report = _run_chat(tmp_path)

        assert code == 0 and report["setup"]["server"] == {"error": "OSError: no route"}

    def test_neither_the_folder_nor_the_address_is_recorded(self, tmp_path, server):
        _, report = _run_chat(tmp_path, "--base-url", "http://192.0.2.7:8090")

        assert str(tmp_path) not in json.dumps(report) and "192.0.2.7" not in json.dumps(report)

    def test_a_folder_as_the_report_is_refused_before_any_question(self, tmp_path, server):
        with pytest.raises(SystemExit) as stop:
            golden.main(["run", "--set", _write(tmp_path, _line()), "--out", str(tmp_path)])
        assert stop.value.code == 2 and server == []


class TestWithoutRetrieval:
    def test_the_model_is_asked_directly(self, tmp_path, server):
        _, report = _run_chat(tmp_path, "--no-retrieval")

        chats = [r for r in server if r.full_url.endswith("/completions")]
        assert [r.get_header("X-neuralforge-bypass") for r in chats] == ["true", "true"]
        assert report["setup"]["retrieval"] is False

    def test_retrieval_is_used_otherwise(self, tmp_path, server):
        _run_chat(tmp_path)

        assert not any(r.has_header("X-neuralforge-bypass") for r in server)

    @pytest.mark.parametrize("mode", ["search", "all"])
    def test_it_makes_no_sense_for_search(self, tmp_path, server, mode):
        with pytest.raises(SystemExit) as stop:
            golden.main(["run", "--set", _write(tmp_path, _line()), "--mode", mode, "--no-retrieval"])
        assert stop.value.code == 2 and server == []


class TestPlainRetrieval:
    """The baseline a retrieval platform has to beat: nearest passages, one prompt."""

    @pytest.fixture
    def servers(self, monkeypatch, server):
        asked = {}

        async def embed(text):
            asked["embedded"] = text
            return [0.1]

        def nearest(vector, limit):
            asked["limit"] = limit
            return [{"title": "Old rule", "text": "Within 24 hours.", "source": "old.txt", "score": 0.9,
                     "expert": "DoD", "chunk_index": 1, "withdrawn": True}]

        async def model(messages, **options):
            asked.update(messages=messages, options=options)
            return asked.get("reply", {**_CHAT_REPLY, "neuralforge_provenance": None})

        monkeypatch.setattr("forge.core.embeddings.get_embedding", embed)
        monkeypatch.setattr("forge.core.qdrant_client.search_vectors", nearest)
        monkeypatch.setattr("forge.core.nim_client.chat_completion", model)
        return asked

    def test_the_nearest_passages_go_to_the_model_as_they_are(self, tmp_path, servers):
        code, report = _run_chat(tmp_path, "--plain", "20")

        (message,) = servers["messages"]
        assert message["role"] == "user"
        assert "Within 24 hours." in message["content"] and "What is the deadline?" in message["content"]
        assert "withdrawn" not in message["content"].lower()
        assert (servers["embedded"], servers["limit"]) == ("What is the deadline?", 20)
        assert servers["options"] == {"max_tokens": 1000, "temperature": 0}
        assert code == 0 and report["setup"]["plain"] == 20
        answer = report["results"][0]["chat"]
        assert (answer["answer"], answer["model"]) == ("Within 72 hours.", "test-model-8b")
        assert [p["source"] for p in answer["passages"]] == ["old.txt"]
        assert "text" not in answer["passages"][0]

    def test_the_platforms_chat_is_not_involved(self, tmp_path, server, servers):
        _run_chat(tmp_path, "--plain", "20")
        assert not any(r.full_url.endswith("/completions") for r in server)

    def test_a_model_that_fails_is_an_error(self, tmp_path, servers):
        servers["reply"] = None
        code, report = _run_chat(tmp_path, "--plain", "20")
        assert code == 1 and "no answer" in report["results"][0]["chat"]["error"]

    @pytest.mark.parametrize("target, reply, error", [
        ("embeddings.get_embedding", None, "embedding"),
        ("qdrant_client.search_vectors", [], "no passages"),
        ("nim_client.chat_completion", {"choices": [{"message": {"content": ""}}]}, "empty"),
    ])
    def test_a_run_that_measured_something_else_is_an_error(self, tmp_path, servers, monkeypatch,
                                                            target, reply, error):
        fake = Mock(return_value=reply) if "qdrant" in target else AsyncMock(return_value=reply)
        monkeypatch.setattr(f"forge.core.{target}", fake)
        code, report = _run_chat(tmp_path, "--plain", "20")
        assert code == 1 and error in report["results"][0]["chat"]["error"]

    @pytest.mark.parametrize("options", [["--mode", "search", "--plain", "20"],
                                         ["--mode", "chat", "--plain", "0"],
                                         ["--mode", "chat", "--plain", "20", "--no-retrieval"]])
    def test_options_that_cannot_work_together_are_refused(self, tmp_path, server, options):
        with pytest.raises(SystemExit) as stop:
            golden.main(["run", "--set", _write(tmp_path, _line()), *options])
        assert stop.value.code == 2 and server == []


class TestChatFloor:
    @pytest.mark.parametrize("floor, code", [("0.5", 0), ("1", 0)])
    def test_answers_above_the_floor_pass(self, tmp_path, server, floor, code):
        assert _run_chat(tmp_path, "--min-facts", floor)[0] == code

    def test_answers_below_the_floor_fail_the_run(self, tmp_path, monkeypatch):
        reply = {**_CHAT_REPLY, "choices": [{"message": {"content": "I am not sure."}}]}
        monkeypatch.setattr(golden._OPENER, "open", lambda request, timeout: _Reply(reply))
        assert _run_chat(tmp_path, "--min-facts", "0.5")[0] == 1
        assert _run_chat(tmp_path)[0] == 0

    def test_it_needs_chat(self, tmp_path, server):
        with pytest.raises(SystemExit) as stop:
            golden.main(["run", "--set", _write(tmp_path, _line()), "--min-facts", "0.5"])
        assert stop.value.code == 2 and server == []
