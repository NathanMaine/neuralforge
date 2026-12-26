"""Golden questions: questions with known answers, to measure what the platform retrieves and says.

A question set is a JSON Lines file, one question per line (``#`` lines and blank lines are
skipped).  Each question names the files that answer it and what the answer must contain::

    {"id": "sp88-methods", "category": "version", "question": "Which document ...?",
     "expected_sources": ["NIST_SP_800-88_Rev2.pdf"], "expected_facts": ["cryptographic erase"],
     "forbidden_sources": ["NIST_SP_800-88_Rev1_WITHDRAWN_Sep2025.pdf"]}

``verify`` checks a set against the documents themselves (every file exists and every fact is
really in it), so a wrong expectation cannot hide behind a pass.  ``run`` asks a running instance
and scores the replies by exact text matching, with no model judging.  Modes:

* ``search``: the top passages from ``/api/search`` (is the right document there, and the fact?)
* ``chat``: the answer from ``/v1/chat/completions`` (is the fact in it?)

Usage: ``python -m forge.eval.golden verify|run --set eval/compliance_questions.jsonl ...``

Adapted from the harness in NathanMaine/2nd-brain-for-work-enviroment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

Category = Literal["lookup", "control", "version", "decision"]

# A fact may list other wordings of the same claim: "clear | sanitize" matches either.
ALTERNATIVES = " | "


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled key would otherwise expect nothing

    id: str
    question: str
    category: Category = "lookup"
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    forbidden_sources: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("id", "question")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()

    @field_validator("expected_sources", "expected_facts", "forbidden_sources", "forbidden_facts")
    @classmethod
    def _no_blank_items(cls, items):
        if any(not alt.strip() for item in items for alt in item.split(ALTERNATIVES)):
            raise ValueError("list items and fact alternatives must not be blank")
        return items


def load_set(path: str) -> list[Question]:
    """Read a question set; any bad line raises ``ValueError`` naming its line number."""
    questions: list[Question] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                q = Question.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as exc:
                reason = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
                raise ValueError(f"{path}: line {number}: {reason}") from exc
            if q.id in seen:
                raise ValueError(f"{path}: line {number}: duplicate id {q.id}")
            seen.add(q.id)
            questions.append(q)
    if not questions:
        raise ValueError(f"{path}: no questions")
    return questions


# ----- matching -----

_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
_QUOTES = {ord(c): "'" for c in "\u2018\u2019\u201a"} | {ord(c): '"' for c in "\u201c\u201d\u201e"}


# Markdown emphasis and code marks.  A single "_" stays: file names and addresses hold it.
_EMPHASIS = re.compile(r"\*+|`+|(?<!\w)__|__(?!\w)")


def norm(text: str) -> str:
    """Lower-case, without emphasis marks, with dashes, quotes and white space made uniform."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES)
    return " ".join(_EMPHASIS.sub("", text).split()).casefold()


def has(text: str, fact: str) -> bool:
    """Whether the normalised *text* contains *fact* as whole words and whole figures.

    ``10`` is not in ``100`` or ``10,000``, and ``-203`` is not in ``FIPS-203``.
    """
    if ALTERNATIVES in fact:
        return any(has(text, alternative) for alternative in fact.split(ALTERNATIVES))
    f = norm(fact)
    before = r"(?<!\w)" if f[:1].isalnum() else ""
    after = r"(?!\w)" if f[-1:].isalnum() else ""
    if f[:1].isdigit():
        before += r"(?<!\d[.,])"
    elif f[:1] == "-" and f[1:2].isdigit():
        before = r"(?<![\w-])"  # a minus sign, not the hyphen of a range or a document number
    if f[-1:].isdigit():
        after += r"(?![.,]\d)"
    return bool(f) and re.search(before + re.escape(f) + after, text) is not None


# ----- checking a set against the files -----

def _read(files: dict[str, list[Path]], name: str, cache: dict) -> tuple[str | None, str | None]:
    """(normalised text, problem) for the one file called *name*; cached."""
    if name in cache:
        return cache[name]
    found = files.get(name, [])
    if not found:
        cache[name] = (None, f"{name} not found in the knowledge folder")
    elif len(found) > 1:
        cache[name] = (None, f"{name}: more than one file has this name, so a search hit is ambiguous")
    else:
        try:
            from forge.ingest.document_loader import load_document
            cache[name] = (norm(load_document(str(found[0]))["text"]), None)
        except Exception as exc:  # noqa: BLE001 - any unreadable file is reported, not fatal
            cache[name] = (None, f"could not read {name}: {type(exc).__name__}: {exc}")
    return cache[name]


def verify_set(questions: list[Question], knowledge_dir: str) -> list[str]:
    """Problems found in *questions* when checked against the files; empty when the set is sound."""
    files: dict[str, list[Path]] = {}
    for path in Path(knowledge_dir).rglob("*"):
        if path.is_file():
            files.setdefault(path.name, []).append(path)
    problems: list[str] = []
    cache: dict = {}

    def texts(qid, names):
        found = []
        for name in names:
            text, problem = _read(files, name, cache)
            if problem:
                problems.append(f"{qid}: {problem}")
            else:
                found.append(text)
        return found

    for q in questions:
        expected, forbidden = texts(q.id, q.expected_sources), texts(q.id, q.forbidden_sources)
        for both in sorted(set(q.expected_sources) & set(q.forbidden_sources)):
            problems.append(f"{q.id}: {both} is both expected and forbidden")
        if q.expected_facts and not q.expected_sources:
            problems.append(f"{q.id}: expected_facts need expected_sources so they can be checked")
        for fact in q.expected_facts if expected else []:
            if not any(has(t, fact) for t in expected):
                problems.append(f"{q.id}: fact {fact!r} not found in any expected source")
        for fact in q.forbidden_facts:
            if not q.forbidden_sources:
                problems.append(f"{q.id}: forbidden fact {fact!r} needs forbidden_sources to be checked")
            elif forbidden and not any(has(t, fact) for t in forbidden):
                problems.append(f"{q.id}: forbidden fact {fact!r} is not in any forbidden source")
            if any(has(t, fact) for t in expected):
                problems.append(f"{q.id}: forbidden fact {fact!r} is also in an expected source")
    return problems


# ----- scoring -----

def score_search(q: Question, results: list[dict], k: int) -> dict:
    top = results[:k]
    sources = [r.get("source", "") for r in top]
    rank = next((i for i, s in enumerate(sources, 1) if s in q.expected_sources), None)
    text = norm(" ".join(r.get("text", "") for r in top))
    return {
        "hit": rank is not None,
        "rank": rank,
        "facts_missing": [f for f in q.expected_facts if not has(text, f)],
        "forbidden_sources": [s for s in dict.fromkeys(sources) if s in q.forbidden_sources],
        "sources": list(dict.fromkeys(sources)),
    }


# Words that say a figure is history, not the answer.
_OLD_MARKER = re.compile(
    r"\b(supersed\w*|earlier|previous(?:ly)?|prior|older|old|former(?:ly)?|replaced|withdrawn|outdated|"
    r"obsolete|no longer|used to|historical(?:ly)?|history)\b")
_SENTENCES = re.compile(r"(?<=[.!?;])(?<![Rr]ev\.)(?<!e\.g\.)(?<!i\.e\.)\s+")


def split_forbidden(text: str, facts: list[str]) -> tuple[list[str], list[str]]:
    """(stated as current, quoted but named as old) among *facts* in the answer *text*.

    A fact counts as stated unless every sentence holding it names it as old.
    """
    sentences = [s for line in text.splitlines() for s in _SENTENCES.split(line)]
    stated: list[str] = []
    labelled: list[str] = []
    for fact in facts:
        where = [s for s in sentences if has(norm(s), fact)]
        if where:
            (labelled if all(_OLD_MARKER.search(norm(s)) for s in where) else stated).append(fact)
    return stated, labelled


def score_answer(q: Question, answer: str) -> dict:
    body = norm(answer)
    stated, labelled = split_forbidden(answer, q.forbidden_facts)
    return {
        "facts_missing": [f for f in q.expected_facts if not has(body, f)],
        "forbidden_facts": stated,
        "forbidden_labelled": labelled,
        "answer": answer,
    }


# ----- running -----

def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def _hit_rate(rows: list[tuple[Question, dict]]) -> float | None:
    sourced = [s for q, s in rows if q.expected_sources]
    return _rate(sum(s["hit"] for s in sourced), len(sourced))


def _fact_rate(rows: list[tuple[Question, dict]]) -> float | None:
    facts = [s for q, s in rows if q.expected_facts]
    return _rate(sum(not s["facts_missing"] for s in facts), len(facts))


def _summarize_search(rows: list[tuple[Question, dict]]) -> dict:
    # A failed request returned nothing, which says nothing about old documents.
    forbid = [s for q, s in rows if q.forbidden_sources and "error" not in s]
    sourced = [s for q, s in rows if q.expected_sources]
    by_category = {}
    for category in dict.fromkeys(q.category for q, _ in rows):
        sub = [(q, s) for q, s in rows if q.category == category]
        by_category[category] = {"questions": len(sub), "hit_rate": _hit_rate(sub), "fact_rate": _fact_rate(sub)}
    return {
        "questions": len(rows),
        "errors": sum("error" in s for _, s in rows),
        "hit_rate": _hit_rate(rows),
        "fact_rate": _fact_rate(rows),
        "mrr": round(sum(1 / s["rank"] for s in sourced if s["rank"]) / len(sourced), 3) if sourced else None,
        "forbidden_questions": len(forbid),
        "forbidden_rate": _rate(sum(bool(s["forbidden_sources"]) for s in forbid), len(forbid)),
        "by_category": by_category,
    }


def _summarize_answers(rows: list[tuple[Question, dict]]) -> dict:
    forbid = [s for q, s in rows if q.forbidden_facts and "error" not in s]
    by_category = {}
    for category in dict.fromkeys(q.category for q, _ in rows):
        sub = [(q, s) for q, s in rows if q.category == category]
        by_category[category] = {"questions": len(sub), "fact_rate": _fact_rate(sub)}
    return {
        "questions": len(rows),
        "errors": sum("error" in s for _, s in rows),
        "fact_rate": _fact_rate(rows),
        "forbidden_questions": len(forbid),
        "forbidden_fact_rate": _rate(sum(bool(s["forbidden_facts"]) for s in forbid), len(forbid)),
        **{kind: sum((s.get("usage") or {}).get(kind) or 0 for _, s in rows)
           for kind in ("prompt_tokens", "completion_tokens")},
        "by_category": by_category,
    }


def run(questions: list[Question], mode: str = "search", k: int = 8,
        search: Callable | None = None, chat: Callable | None = None) -> dict:
    """Ask every question and score the replies. *mode*: search, chat or all.

    *chat* returns the ``answer`` and anything else worth keeping with it.
    """
    modes = ["search", "chat"] if mode == "all" else [mode]
    ask: dict[str, Callable] = {}
    for name, caller in (("search", search), ("chat", chat)):
        if name in modes:
            if caller is None:
                raise ValueError(f"mode {mode!r} needs a {name} function")
            ask[name] = caller
    results: list[dict] = [{"id": q.id, "category": q.category} for q in questions]
    rows: dict[str, list] = {m: [] for m in modes}
    for q, result in zip(questions, results):
        for name in modes:
            started = time.time()
            try:
                if name == "search":
                    score = score_search(q, ask[name](q.question, k), k)
                else:
                    reply = ask[name](q.question)
                    score = {**score_answer(q, reply["answer"]), **reply}
            except Exception as exc:  # noqa: BLE001 - the error is recorded in this question's result
                score = {"error": f"{type(exc).__name__}: {exc}", "hit": False, "rank": None,
                         "facts_missing": list(q.expected_facts), "forbidden_sources": [],
                         "forbidden_facts": [], "forbidden_labelled": [], "sources": [], "answer": ""}
            score["seconds"] = round(time.time() - started, 1)
            result[name] = score
            rows[name].append((q, score))
    summarize = {"search": _summarize_search, "chat": _summarize_answers}
    return {"mode": mode, "k": k, "summary": {m: summarize[m](rows[m]) for m in modes}, "results": results}


def _pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def format_report(report: dict) -> str:
    lines = []
    s = report["summary"].get("search")
    if s:
        lines.append(
            f"search (top {report['k']}, {s['questions']} questions, {s['errors']} errors): right document "
            f"{_pct(s['hit_rate'])}, all facts present {_pct(s['fact_rate'])}, MRR {s['mrr']}, old document "
            f"also returned {_pct(s['forbidden_rate'])} of {s['forbidden_questions']} that forbid one")
        lines += [f"  {c}: right document {_pct(v['hit_rate'])}, facts {_pct(v['fact_rate'])} ({v['questions']})"
                  for c, v in s["by_category"].items()]
    a = report["summary"].get("chat")
    if a:
        lines.append(
            f"chat ({a['questions']} questions, {a['errors']} errors): all facts present {_pct(a['fact_rate'])}, "
            f"old figure stated {_pct(a['forbidden_fact_rate'])} of {a['forbidden_questions']} that forbid one")
        lines += [f"  {c}: facts {_pct(v['fact_rate'])} ({v['questions']})" for c, v in a["by_category"].items()]
    misses = []
    for r in report["results"]:
        for name in ("search", "chat"):
            x = r.get(name)
            if x is None:
                continue
            why = [x["error"]] if x.get("error") else []
            why += ["right document not returned"] if name == "search" and not x["hit"] else []
            why += [f"fact missing: {f}" for f in x["facts_missing"]]
            why += [f"old document returned: {f}" for f in x.get("forbidden_sources", [])]
            why += [f"old figure stated: {f}" for f in x.get("forbidden_facts", [])]
            if why:
                misses.append(f"  MISS {name} {r['id']}: " + "; ".join(why))
    return "\n".join(lines + (["", "Misses:"] + misses if misses else ["", "No misses."]))


def exit_code(report: dict, fail_under: float | None, min_facts: float | None = None) -> int:
    """0 clean, 1 errors or a rate under its floor, 2 if the options cannot work.

    *fail_under* is for the right-document rate of search, *min_facts* for the
    share of chat answers that hold every fact.
    """
    summary = report["summary"]
    if fail_under is not None and "search" not in summary:
        return 2
    if any(part["errors"] for part in summary.values()):
        return 1
    if fail_under is not None and (summary["search"]["hit_rate"] or 0) < fail_under:
        return 1
    if min_facts is not None and (summary["chat"]["fact_rate"] or 0) < min_facts:
        return 1
    return 0


# ----- talking to a running instance -----

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so the API key is never sent to a host other than the one given."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _request(url: str, timeout: float, body: dict | None = None, headers: dict | None = None):
    headers = {"Content-Type": "application/json", **(headers or {})}
    key = os.environ.get("NEURALFORGE_API_KEY", "").strip()
    if key:
        if not (key.isascii() and key.isprintable()):
            # The HTTP library would quote the value in its error, and errors go into the report.
            raise RuntimeError("NEURALFORGE_API_KEY holds characters that cannot be sent in a header")
        headers["X-API-Key"] = key
    data = json.dumps(body).encode() if body is not None else None
    with _OPENER.open(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as reply:
        return json.load(reply)


def describe_server(base_url: str, timeout: float) -> dict:
    """What the instance says about itself: version and the state of its services."""
    try:
        return _request(f"{base_url.rstrip('/')}/health", timeout)
    except Exception as exc:  # noqa: BLE001 - the report says it is unknown
        return {"error": f"{type(exc).__name__}: {exc}"}


def make_callers(base_url: str, timeout: float, retrieval: bool = True):
    """Functions that ask a running instance. Without *retrieval* chat goes straight to the model."""
    base = base_url.rstrip("/")
    direct = {} if retrieval else {"X-NeuralForge-Bypass": "true"}

    def search(question: str, k: int) -> list[dict]:
        query = urllib.parse.urlencode({"q": question, "limit": k, "layers": 0})
        return _request(f"{base}/api/search?{query}", timeout)["results"]

    def chat(question: str) -> dict:
        reply = _request(f"{base}/v1/chat/completions", timeout,
                         body={"messages": [{"role": "user", "content": question}], "max_tokens": 1000,
                               "temperature": 0}, headers=direct)
        provenance = reply.get("neuralforge_provenance") or {}
        if provenance.get("retrieval_error"):
            raise RuntimeError(f"answered without retrieval: {provenance['retrieval_error']}")
        content = reply["choices"][0]["message"].get("content")
        if not content:
            raise RuntimeError("the model returned an empty answer")
        return {"answer": content, "model": reply.get("model"), "usage": reply.get("usage"),
                "passages": provenance.get("passages", [])}

    return search, chat


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m forge.eval.golden", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("verify", help="check a question set against the documents")
    r = sub.add_parser("run", help="ask a running instance and score the replies")
    for p in (v, r):
        p.add_argument("--set", required=True, help="question set (JSON Lines)")
    v.add_argument("--knowledge-dir", required=True, help="folder holding the documents, searched by file name")
    r.add_argument("--base-url", default="http://127.0.0.1:8090")
    r.add_argument("--mode", choices=["search", "chat", "all"], default="search")
    r.add_argument("-k", type=int, default=8, help="passages that count in search mode (default 8)")
    r.add_argument("--timeout", type=float, default=300.0, help="seconds per request")
    r.add_argument("--out", help="write the full report as JSON here")
    r.add_argument("--fail-under", type=float, help="exit 1 if the right-document rate is below this (0 to 1)")
    r.add_argument("--min-facts", type=float,
                   help="exit 1 if fewer chat answers than this hold every fact (0 to 1)")
    r.add_argument("--no-retrieval", action="store_true",
                   help="ask the model directly, without documents or guardrails, as a baseline")
    r.add_argument("--plain", type=int, metavar="K",
                   help="as a baseline, give the model the K nearest passages and nothing else; "
                        "run it where the API runs")
    r.add_argument("--note", default="", help="kept in the report: what cannot be seen from here, such as the image")
    args = parser.parse_args(argv)
    if args.command == "run":
        if not 1 <= args.k <= 100:
            parser.error("-k must be between 1 and 100")
        if args.fail_under is not None and args.mode == "chat":
            parser.error("--fail-under needs --mode search or all")
        if args.min_facts is not None and args.mode == "search":
            parser.error("--min-facts needs --mode chat or all")
        if args.no_retrieval and args.mode != "chat":
            parser.error("--no-retrieval needs --mode chat")
        if args.plain is not None and (args.mode != "chat" or args.no_retrieval):
            parser.error("--plain needs --mode chat, without --no-retrieval")
        if args.plain is not None and not 1 <= args.plain <= 100:
            parser.error("--plain must be between 1 and 100")
        if args.out and not Path(args.out).resolve().parent.is_dir():
            parser.error(f"--out: no folder {Path(args.out).parent}")
        if args.out and Path(args.out).is_dir():
            parser.error(f"--out: {args.out} is a folder, name a file in it")

    try:
        questions = load_set(args.set)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.command == "verify":
        problems = verify_set(questions, args.knowledge_dir)
        for problem in problems:
            print(problem)
        print(f"{len(questions)} questions, {len(problems)} problems")
        return 1 if problems else 0

    # Not the address: a report may be shared.
    setup = {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "set": Path(args.set).name,
        "set_sha256": hashlib.sha256(Path(args.set).read_bytes()).hexdigest(),
        "retrieval": not args.no_retrieval,
        "plain": args.plain,
        "note": args.note,
        "server": describe_server(args.base_url, args.timeout),
    }
    search, chat = make_callers(args.base_url, args.timeout, retrieval=not args.no_retrieval)
    if args.plain:
        from forge.eval import plain  # needs the servers' addresses, which the other modes do not
        chat = plain.caller(args.plain)
    report = {"setup": setup, **run(questions, mode=args.mode, k=args.k, search=search, chat=chat)}
    setup["models"] = sorted({r["chat"]["model"] for r in report["results"]
                              if r.get("chat", {}).get("model")})
    print(format_report(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return exit_code(report, args.fail_under, args.min_facts)


if __name__ == "__main__":
    sys.exit(main())
