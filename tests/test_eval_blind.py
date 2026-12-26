"""Blind grading: the grader cannot tell the systems apart, and the grades are added up right."""
import json

import pytest

from forge.eval import blind

QUESTIONS = [
    {"id": f"q{n}", "category": "lookup" if n % 2 else "control", "question": f"Question {n}?",
     "expected_facts": ["72 hours"], "expected_sources": ["clause.txt"],
     "forbidden_sources": ["old.txt"], "forbidden_facts": ["96 hours"]}
    for n in range(20)
]


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "set.jsonl").write_text("\n".join(map(json.dumps, QUESTIONS)))
    for name in ("before", "after"):
        results = [{"id": q["id"], "chat": {"answer": f"{name} says {q['id']}"}} for q in QUESTIONS]
        (tmp_path / f"{name}.json").write_text(json.dumps({"results": results}))
    return tmp_path


def _build(folder, *names, seed=2):
    names = names or ("before", "after")
    return blind.main([
        "build", "--set", str(folder / "set.jsonl"), "--out", str(folder / "grade"),
        "--map", str(folder / "map.json"), "--seed", str(seed),
        *(f"{name}={folder / name}.json" for name in names)])


def _load(path):
    return json.loads(path.read_text())


def _grade(folder, verdict_of, only=None):
    """Write the verdicts a grader would give, from the name of the system behind each label."""
    mapping = _load(folder / "map.json")
    verdicts = [
        {"id": q, **{label: verdict_of(name, q) for label, name in labels.items()}}
        for q, labels in mapping.items() if only is None or q in only]
    (folder / "grade" / "verdicts.json").write_text(json.dumps(verdicts))


def _score(folder):
    return blind.main(["score", "--dir", str(folder / "grade"), "--map", str(folder / "map.json")])


def test_the_grader_sees_every_answer_and_no_system_name(folder):
    assert _build(folder) == 0
    sheet = (folder / "grade" / "blind.json").read_text()
    mapping = _load(folder / "map.json")
    for entry in json.loads(sheet):
        for label, name in mapping[entry["id"]].items():
            assert entry[label] == f"{name} says {entry['id']}"
    assert {tuple(labels.values()) for labels in mapping.values()} == {
        ("before", "after"), ("after", "before")}  # shuffled per question
    assert "map" not in [path.stem for path in (folder / "grade").iterdir()]


def test_marks_that_only_one_system_leaves_are_removed(folder):
    report = _load(folder / "after.json")
    report["results"][0]["chat"]["answer"] = (
        "72 hours.\n\n[NeuralForge could not verify these claims against the knowledge graph: x]")
    (folder / "after.json").write_text(json.dumps(report))
    _build(folder)
    entry = _load(folder / "grade" / "blind.json")[0]
    assert "72 hours." in (entry["A"], entry["B"])


def test_an_answer_that_is_missing_stops_the_build(folder, capsys):
    report = _load(folder / "after.json")
    report["results"][3]["chat"] = {"error": "timeout", "answer": ""}
    (folder / "after.json").write_text(json.dumps(report))
    assert _build(folder) == 2
    assert "after has no answer for q3" in capsys.readouterr().err


def test_grades_are_added_up_by_system(folder, capsys):
    _build(folder)
    capsys.readouterr()

    def verdict(name, q):
        good = name == "after" or q in ("q0", "q1", "q2")
        return {"verdict": "correct" if good else "wrong", "outdated_as_current": not good}

    _grade(folder, verdict)
    assert _score(folder) == 0
    printed = capsys.readouterr().out
    assert "after: correct 20, partial 0, wrong 0, outdated as current 0; correct by category: " \
           "control 10/10, lookup 10/10" in printed
    assert "before: correct 3, partial 0, wrong 17, outdated as current 17; correct by category: " \
           "control 2/10, lookup 1/10" in printed
    assert "after against before: better on 17, worse on 0, same on 3" in printed \
        or "before against after: better on 0, worse on 17, same on 3" in printed


@pytest.mark.parametrize("verdicts, needle", [
    ("incomplete", "not graded"), ("misspelled", "unknown verdict"), ("one label", "no verdict"),
    ("text for a boolean", "true or false"),
])
def test_incomplete_or_unknown_grades_are_refused(folder, capsys, verdicts, needle):
    _build(folder)
    good = {"verdict": "correct", "outdated_as_current": False}
    if verdicts == "incomplete":
        _grade(folder, lambda name, q: good, only={"q0"})
    elif verdicts == "misspelled":
        _grade(folder, lambda name, q: {**good, "verdict": "corect"})
    elif verdicts == "text for a boolean":
        _grade(folder, lambda name, q: {**good, "outdated_as_current": "false"})
    else:
        _grade(folder, lambda name, q: good if name == "after" else {})
    assert _score(folder) == 2
    assert needle in capsys.readouterr().err


@pytest.mark.parametrize("names, needle", [
    (("before", "before"), "more than once"), (("before",) * 27, "more than once"),
])
def test_reports_that_would_be_dropped_are_refused(folder, capsys, names, needle):
    assert _build(folder, *names) == 2
    assert needle in capsys.readouterr().err


def test_more_systems_than_labels_are_refused(folder, capsys):
    for n in range(27):
        (folder / f"r{n}.json").write_text((folder / "after.json").read_text())
    assert _build(folder, *(f"r{n}" for n in range(27))) == 2
    assert "26" in capsys.readouterr().err
