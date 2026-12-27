"""What the tests of the data clean-up ask of the API."""
import time
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, patch

from forge.cleanup import record
from forge.cleanup import run as cleanup_run
from forge.cleanup.record import Decision, Step

OLD = "Passwords expire every 90 days."
NEW = "Passwords do not expire. Change passwords after a breach."


def upload(api, text, name="old.txt", creator="HR", **fields):
    return api.post("/api/ingest/documents", files={"file": (name, text.encode())},
                    data={"creator": creator, **fields})


def change(api, name="old.txt", creator="HR", status=200, **fields):
    answer = api.patch("/api/documents", json={"creator": creator, "source": name, **fields})
    assert answer.status_code == status, answer.text
    return answer


def marked(api, name="old.txt", creator="HR", **fields) -> None:
    """Mark a document as if a rule had found it and a person had agreed."""
    change(api, name, creator, state="outdated", **fields)
    record.put(record.about(creator, name)[-1].model_copy(update={"found_by": "file name"}))


def listed(api) -> dict[str, dict]:
    return {d["source"]: d for d in api.get("/api/documents").json()["documents"]}


def search(api, question="How many days until passwords expire?", limit=10) -> list[dict]:
    return api.get("/api/search", params={"q": question, "limit": limit}).json()["results"]


def ask_chat(api, question) -> str:
    """Everything the model was given for *question*."""
    reply = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    with patch("forge.core.nim_client.chat_completion", new_callable=AsyncMock,
               return_value=reply) as model:
        api.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": question}]})
    return "\n".join(m["content"] for m in model.call_args.args[0])


def decided(state="removed", text=OLD, name="old.txt", creator="HR", **fields) -> Decision:
    """An entry in the record, as if made earlier."""
    decision = Decision(creator=creator, source=name, fingerprint=record.fingerprint([text]),
                        history=(Step(state=state, by="person", at="2026-11-02T10:00:00"),), **fields)
    record.put(decision)
    return decision


def waited(days: float) -> None:
    """Make everything that was decided *days* older."""
    for decision in list(record.load().values()):
        history = tuple(step.model_copy(update={
            "at": (datetime.fromisoformat(step.at) - timedelta(days=days)).isoformat()})
            for step in decision.history)
        record.put(decision.model_copy(update={"history": history}))


def finished(api) -> dict:
    """The approval list, once no run is going."""
    for _ in range(1000):
        answer = api.get("/api/cleanup")
        assert answer.status_code == 200, answer.text
        if not answer.json()["running"]:
            return answer.json()
        time.sleep(0.01)
    raise AssertionError("the run did not end")


def run_ends() -> None:
    """Wait for that without asking the API, which may refuse to answer."""
    for _ in range(1000):
        if not cleanup_run.running():
            return
        time.sleep(0.01)
    raise AssertionError("the run did not end")


def run(api) -> dict:
    """Start a run and wait for it; the approval list it leaves."""
    answer = api.post("/api/cleanup/run")
    assert answer.status_code == 202, answer.text
    return finished(api)


def suggested(found: dict) -> dict[str, dict]:
    """The suggestions in an approval list, by file."""
    return {s["source"]: s for s in found["suggestions"]}


def answer(api, suggestion: dict, what="accept", status=200, **fields):
    reply = api.post(f"/api/cleanup/suggestions/{suggestion['id']}", json={"answer": what, **fields})
    assert reply.status_code == status, reply.text
    return reply
