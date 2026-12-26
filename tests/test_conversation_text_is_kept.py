"""An uploaded conversation is stored whole, whichever format it is read as."""
import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from forge.ingest.conversation_miner import detect_format, mine_conversation, normalize_conversation


async def _mine(text, **kwargs):
    with patch("forge.ingest.conversation_miner.ingest_chunks", new_callable=AsyncMock) as ingest:
        ingest.side_effect = lambda chunks, **_: len(chunks)
        result = await mine_conversation(text, creator="Team", **kwargs)
    stored = " ".join(ingest.call_args.kwargs["chunks"]) if ingest.called else ""
    return result, stored


NOTES = """# Backup server notes

We chose nightly snapshots after the March outage.

System: Debian 12 on two machines

Restores are tested every quarter by the operations team.
"""


@pytest.mark.asyncio
class TestTextFormats:
    async def test_one_label_in_ordinary_notes_does_not_make_them_a_chat(self):
        _, stored = await _mine(NOTES)
        for line in ("nightly snapshots", "System: Debian 12", "tested every quarter"):
            assert line in stored

    async def test_text_before_the_first_speaker_is_kept(self):
        _, stored = await _mine(
            "Exported 4 May, planning thread.\n\nHuman: Which disk?\nAssistant: The SSD.")
        assert "planning thread" in stored and "The SSD." in stored

    async def test_labels_of_both_products_can_be_mixed(self):
        messages = normalize_conversation("User: Which disk?\nAssistant: The SSD.\nUser: Thanks")
        assert [(m["role"], m["content"]) for m in messages] == [
            ("user", "Which disk?"), ("assistant", "The SSD."), ("user", "Thanks")]

    async def test_indented_speakers_are_read(self):
        messages = normalize_conversation("  Human: Which disk?\n  Assistant: The SSD.")
        assert [m["content"] for m in messages] == ["Which disk?", "The SSD."]

    async def test_a_slack_message_keeps_all_its_lines(self):
        _, stored = await _mine(
            "alice [10:30 AM] The plan:\n- move the database\n- switch traffic\n"
            "bob [10:31 AM] Agreed.\nLet's do it on Friday.")
        for line in ("The plan:", "move the database", "switch traffic", "on Friday"):
            assert line in stored

    async def test_a_slack_name_can_have_a_space(self):
        messages = normalize_conversation(
            "Alice Smith [10:30 AM] Ready?\nBob [10:31 AM] Yes.")
        assert [(m["username"], m["timestamp"], m["content"]) for m in messages] == [
            ("Alice Smith", "10:30 AM", "Ready?"), ("Bob", "10:31 AM", "Yes.")]

    async def test_a_mention_inside_a_sentence_loses_nothing(self):
        _, stored = await _mine("Please ask <@U12345> about the budget.\nIt is due on Monday.")
        assert "Please ask" in stored and "due on Monday" in stored


CHATGPT = [{
    "title": "Disks", "create_time": 1.0, "mapping": {
        "root": {"id": "root", "message": None, "children": ["a"]},
        "a": {"id": "a", "message": {
            "author": {"role": "user"}, "create_time": 2.0,
            "content": {"content_type": "text", "parts": ["Which disk?"]}}},
        "b": {"id": "b", "message": {
            "author": {"role": "assistant"}, "create_time": 3.0,
            "content": {"content_type": "multimodal_text",
                        "parts": [{"content_type": "image_asset_pointer"}, "The SSD."]}}},
    },
}]
CLAUDE = [{
    "uuid": "1", "name": "Disks", "chat_messages": [
        {"sender": "human", "text": "Which disk?", "created_at": "2026-01-01"},
        {"sender": "assistant", "text": "",
         "content": [{"type": "text", "text": "The SSD."}, {"type": "tool_use", "input": {}}]},
    ],
}]
SLACK = [{"type": "message", "user": "U1", "text": "Which disk?", "ts": "1.0"},
         {"type": "message", "user": "U2", "text": "The SSD.", "ts": "2.0"}]
PLAIN = [{"role": "user", "content": "Which disk?"}, {"role": "assistant", "content": "The SSD."}]


@pytest.mark.asyncio
class TestJsonExports:
    @pytest.mark.parametrize("export", [CHATGPT, CLAUDE, SLACK, PLAIN, {"messages": PLAIN}],
                             ids=["chatgpt", "claude", "slack", "messages", "wrapped"])
    @pytest.mark.parametrize("indent", [None, 2])
    async def test_the_messages_are_stored_and_not_the_json(self, export, indent):
        result, stored = await _mine(json.dumps(export, indent=indent))
        assert result["messages"] == 2
        assert "Which disk?" in stored and "The SSD." in stored
        assert "{" not in stored and "sender" not in stored

    async def test_who_spoke_is_kept(self):
        for export in (CHATGPT, CLAUDE, PLAIN):
            messages = normalize_conversation(json.dumps(export))
            assert [m["role"] for m in messages] == ["user", "assistant"]

    async def test_lines_that_each_hold_a_conversation(self):
        line = json.dumps({"messages": PLAIN})
        result, stored = await _mine(f"{line}\n{line}")
        assert result["messages"] == 4 and "[{" not in stored

    async def test_lines_that_wrap_a_message(self):
        lines = [json.dumps({"type": m["role"], "message": m}) for m in PLAIN]
        messages = normalize_conversation("\n".join(lines))
        assert [(m["role"], m["content"]) for m in messages] == [
            ("user", "Which disk?"), ("assistant", "The SSD.")]

    async def test_lines_that_could_not_be_read_are_counted(self):
        lines = [json.dumps(PLAIN[0]), '{"role": "assistant", "conte', '{"type": "summary"}']
        result, _ = await _mine("\n".join(lines))
        assert (result["messages"], result["unread"]) == (1, 2)

    async def test_text_beside_the_message_is_kept(self):
        claude = [{"chat_messages": [{"sender": "human", "text": "See the file.", "attachments": [
            {"file_name": "plan.txt", "extracted_content": "Move on Friday."}]}]}]
        slack = [{"type": "message", "user": "U1", "text": "", "attachments": [
                     {"title": "Alert", "text": "Disk full on db1", "fallback": "Disk full on db1"}]},
                 {"type": "message", "user": "U1", "text": "", "blocks": [
                     {"type": "rich_text", "elements": [{"elements": [
                         {"type": "text", "text": "Deploy is blocked"}]}]}]}]
        prompt = {"system": "Answer as a pirate.", "messages": PLAIN}
        for export, texts in ((claude, ["See the file.", "Move on Friday."]),
                              (slack, ["Alert", "Disk full on db1", "Deploy is blocked"]),
                              (prompt, ["Answer as a pirate.", "Which disk?"])):
            _, stored = await _mine(json.dumps(export))
            for text in texts:
                assert stored.count(text) == 1, (text, stored)

    async def test_messages_that_could_not_be_read_are_counted(self):
        chatgpt = json.loads(json.dumps(CHATGPT))
        chatgpt[0]["mapping"]["c"] = {"message": {
            "author": {"role": "tool"}, "content": {"content_type": "tether_browsing_display", "result": "x"}}}
        result, _ = await _mine(json.dumps(chatgpt))
        assert (result["messages"], result["unread"]) == (2, 1)

    @pytest.mark.parametrize("separator", ["\u2028", "\x85", "\x0b"])
    async def test_an_unusual_line_break_inside_a_message_does_not_cut_it(self, separator):
        lines = [json.dumps({**m, "content": f"{m['content']}{separator}More."}, ensure_ascii=False)
                 for m in PLAIN]
        result, stored = await _mine("\n".join(lines))
        assert (result["messages"], result["unread"]) == (2, 0) and "More." in stored

    async def test_a_byte_order_mark_does_not_hide_the_format(self):
        from forge.api.routes.ingest import upload_conversation

        upload = SimpleNamespace(filename="e.json", read=AsyncMock(
            return_value=b"\xef\xbb\xbf" + json.dumps(PLAIN).encode()))
        with patch("forge.ingest.conversation_miner.ingest_chunks", new_callable=AsyncMock, return_value=1):
            result = await upload_conversation(file=upload, creator="Team", title="", fmt=None)
        assert result["format"] == "json"

    async def test_reading_a_large_export_does_not_hold_up_other_requests(self):
        text, longest = json.dumps(PLAIN * 40_000), 0.0

        async def ticker():
            nonlocal longest
            while True:
                before = time.perf_counter()
                await asyncio.sleep(0.005)
                longest = max(longest, time.perf_counter() - before)

        task = asyncio.create_task(ticker())
        await asyncio.sleep(0.02)
        start = time.perf_counter()
        await _mine(text)
        took = time.perf_counter() - start
        task.cancel()
        assert longest < took / 3, (longest, took)

    async def test_a_text_that_starts_like_json_is_still_text(self):
        text = "[Release notes](https://a.example) for May.\n\nThe SSD was replaced."
        assert detect_format(text) == "markdown"
        assert "SSD" in (await _mine(text))[1]


async def _upload(data: bytes):
    from forge.api.routes.ingest import upload_conversation

    upload = SimpleNamespace(filename="export.json", read=AsyncMock(return_value=data))
    return await upload_conversation(file=upload, creator="Team", title="", fmt=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [
    b'[{"id": 1, "price": 3.5}, {"id": 2}]', b"[1, 2, 3]", b"[]",
    b'{\n"title": "Runbook", "text": "Summary.", "sections": ["Step one.", "Step two."]}',
    b"[" * 200_000 + b"]" * 200_000, b'{"messages": ' * 500 + b"[]" + b"}" * 500,
], ids=["records", "numbers", "empty", "runbook", "deep", "deep-messages"])
async def test_json_that_is_not_a_conversation_is_refused(data):
    with patch("forge.ingest.conversation_miner.ingest_chunks", new_callable=AsyncMock) as ingest, \
         pytest.raises(HTTPException) as refused:
        await _upload(data)
    assert refused.value.status_code == 400
    ingest.assert_not_called()


def test_deep_nesting_does_not_multiply_the_work():
    def seconds(depth):
        text = "[" * depth + json.dumps(PLAIN * 20_000) + "]" * depth
        start = time.perf_counter()
        normalize_conversation(text)
        return time.perf_counter() - start

    assert seconds(900) < 3 * seconds(1)


@pytest.mark.parametrize("text", [
    "\n" * 200_000, " " * 200_000, "word " * 60_000, "a" * 300_000,
    "a b c " * 40_000 + "[", "Human:" * 50_000, "<@" * 100_000, "x [1:23" * 30_000,
], ids=["lines", "spaces", "words", "one-word", "names", "labels", "mentions", "times"])
def test_reading_stays_fast(text):
    start = time.perf_counter()
    normalize_conversation("start\n" + text)
    assert time.perf_counter() - start < 1.0
