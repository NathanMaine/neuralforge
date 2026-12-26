"""Blind grading: compare chat answers from several evaluation runs without knowing whose they are.

``build`` takes the reports of ``forge.eval.golden run --mode chat`` and writes ``DIR/blind.json``,
in which each question's answers are labelled A, B, C... in shuffled order.  Which label is which
system goes to ``--map``, which belongs where the grader cannot read it.  The grader, a person or
another model, follows ``eval/GRADING.md`` and writes ``DIR/verdicts.json``.  ``score`` adds up.

Usage::

    python -m forge.eval.blind build --set QUESTIONS --out DIR --map FILE name=report.json ...
    python -m forge.eval.blind score --dir DIR --map FILE
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import string
import sys
from collections import Counter
from pathlib import Path

from forge.eval.golden import load_set

# Text that would tell the grader which system answered.
_GIVEAWAYS = re.compile(r"\s*\[NeuralForge could not verify[^\]]*\]|\s*</?think>")
_VERDICTS = ("wrong", "partial", "correct")  # worst first


def build(set_path: str, reports: dict[str, str], seed: int) -> tuple[list[dict], dict[str, dict]]:
    """The sheet for the grader, and which system each label stands for."""
    if len(reports) > len(string.ascii_uppercase):
        raise ValueError(f"at most {len(string.ascii_uppercase)} reports can be compared")
    answers = {}
    for name, path in reports.items():
        results = json.loads(Path(path).read_text(encoding="utf-8"))["results"]
        answers[name] = {r["id"]: r["chat"].get("answer") for r in results}
    shuffle = random.Random(seed).shuffle
    sheet, mapping = [], {}
    for q in load_set(set_path):
        names = list(reports)
        shuffle(names)
        mapping[q.id] = dict(zip(string.ascii_uppercase, names))
        entry = {"id": q.id, "category": q.category, "question": q.question,
                 "reference_facts": q.expected_facts, "outdated_claims": q.forbidden_facts,
                 "reference_documents": q.expected_sources}
        for label, name in mapping[q.id].items():
            answer = answers[name].get(q.id)
            if not answer:
                raise ValueError(f"{name} has no answer for {q.id}")
            entry[label] = _GIVEAWAYS.sub("", answer).strip()
        sheet.append(entry)
    return sheet, mapping


def score(sheet: list[dict], mapping: dict[str, dict], verdicts: list[dict]) -> list[str]:
    """Totals for each system, then how each pair of systems compares question by question."""
    graded = {v["id"]: v for v in verdicts}
    missing = sorted(set(mapping) - set(graded))
    if missing:
        raise ValueError(f"{len(missing)} questions are not graded, such as {missing[0]}")
    grades: dict[str, dict[str, str]] = {}
    outdated: Counter = Counter()
    for question, labels in mapping.items():
        for label, name in labels.items():
            given = graded[question].get(label) or {}
            if "verdict" not in given or "outdated_as_current" not in given:
                raise ValueError(f"no verdict for answer {label} of {question}")
            if given["verdict"] not in _VERDICTS:
                raise ValueError(f"unknown verdict {given['verdict']!r} for {question}")
            if not isinstance(given["outdated_as_current"], bool):
                raise ValueError(f"outdated_as_current must be true or false for {question}")
            grades.setdefault(name, {})[question] = given["verdict"]
            outdated[name] += given["outdated_as_current"]
    category = {entry["id"]: entry["category"] for entry in sheet}
    lines = []
    for name, given in sorted(grades.items()):
        total = Counter(given.values())
        correct = Counter(category[q] for q, verdict in given.items() if verdict == "correct")
        lines.append(
            f"{name}: correct {total['correct']}, partial {total['partial']}, wrong {total['wrong']}, "
            f"outdated as current {outdated[name]}; correct by category: "
            + ", ".join(f"{c} {correct[c]}/{n}" for c, n in Counter(category.values()).items()))
    for a, b in itertools.combinations(sorted(grades), 2):
        moved = Counter(_sign(_VERDICTS.index(grades[b][q]) - _VERDICTS.index(grades[a][q]))
                        for q in mapping)
        lines.append(f"{b} against {a}: better on {moved[1]}, worse on {moved[-1]}, same on {moved[0]}")
    return lines


def _sign(number: int) -> int:
    return (number > 0) - (number < 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m forge.eval.blind", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write the sheet for the grader")
    b.add_argument("--set", required=True, help="question set (JSON Lines)")
    b.add_argument("--out", required=True, help="folder for the grader")
    b.add_argument("--map", required=True, help="where to write which label is which system")
    b.add_argument("--seed", type=int, default=2)
    b.add_argument("reports", nargs="+", metavar="name=report.json")
    s = sub.add_parser("score", help="add up the grader's verdicts")
    s.add_argument("--dir", required=True, help="the grader's folder")
    s.add_argument("--map", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            reports = dict(r.split("=", 1) for r in args.reports)
            if len(reports) < len(args.reports):
                raise ValueError("a name is given more than once")
            sheet, mapping = build(args.set, reports, args.seed)
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / "blind.json").write_text(json.dumps(sheet, indent=1), encoding="utf-8")
            Path(args.map).write_text(json.dumps(mapping), encoding="utf-8")
            print(f"{len(sheet)} questions, {len(args.reports)} systems -> {args.out}")
        else:
            sheet, verdicts = (json.loads((Path(args.dir) / name).read_text(encoding="utf-8"))
                               for name in ("blind.json", "verdicts.json"))
            print("\n".join(score(sheet, json.loads(Path(args.map).read_text()), verdicts)))
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
