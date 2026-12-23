"""The embedding request must match what the Triton model actually accepts."""
import re
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers

from forge.core import embeddings, triton_client

ROOT = Path(__file__).resolve().parent.parent
VOCAB = {"[PAD]": 0, "[UNK]": 1, "hello": 2, "big": 3, "world": 4}


class _Response:
    def __init__(self, rows: int):
        self._rows = rows

    def raise_for_status(self):
        pass

    def json(self):
        return {"outputs": [{"shape": [self._rows, 2], "data": [0.5] * (self._rows * 2)}]}


class _Client:
    is_closed = False

    def __init__(self, rows: int):
        self.rows = rows
        self.payloads: list[dict] = []

    async def post(self, url, json):
        self.payloads.append(json)
        return _Response(self.rows)


@pytest.fixture
def tokenizer_file(tmp_path, monkeypatch):
    tokenizer = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    monkeypatch.setattr(triton_client, "TOKENIZER_PATH", str(path))
    monkeypatch.setattr(triton_client, "_tokenizer", None)
    return path


def _use(monkeypatch, client):
    async def _get():
        return client

    monkeypatch.setattr(triton_client, "_get_client", _get)


def _inputs(payload: dict) -> dict:
    return {item["name"]: item for item in payload["inputs"]}


@pytest.mark.asyncio
async def test_sends_padded_token_tensors(tokenizer_file, monkeypatch):
    client = _Client(rows=2)
    _use(monkeypatch, client)

    result = await triton_client.infer_embedding(["hello big world", "hello"])

    assert result == [[0.5, 0.5], [0.5, 0.5]]
    sent = _inputs(client.payloads[0])
    assert set(sent) == {"input_ids", "attention_mask", "token_type_ids"}
    assert all(i["datatype"] == "INT64" and i["shape"] == [2, 3] for i in sent.values())
    assert sent["input_ids"]["data"] == [2, 3, 4, 2, 0, 0]
    assert sent["attention_mask"]["data"] == [1, 1, 1, 1, 0, 0]
    assert sent["token_type_ids"]["data"] == [0] * 6


@pytest.mark.asyncio
async def test_long_text_is_truncated(tokenizer_file, monkeypatch):
    client = _Client(rows=1)
    _use(monkeypatch, client)
    monkeypatch.setattr(triton_client, "EMBED_MAX_TOKENS", 2)

    await triton_client.infer_embedding(["hello big world"])

    assert _inputs(client.payloads[0])["input_ids"]["shape"] == [1, 2]


@pytest.mark.asyncio
async def test_missing_tokenizer_says_how_to_fix_and_sends_nothing(monkeypatch, caplog):
    client = _Client(rows=1)
    _use(monkeypatch, client)
    monkeypatch.setattr(triton_client, "TOKENIZER_PATH", "/nonexistent/tokenizer.json")
    monkeypatch.setattr(triton_client, "_tokenizer", None)

    assert await triton_client.infer_embedding(["hello"]) is None
    assert client.payloads == []
    assert "download_model.py" in caplog.text


@pytest.mark.asyncio
async def test_wrong_row_count_is_a_failure(tokenizer_file, monkeypatch):
    _use(monkeypatch, _Client(rows=1))

    assert await triton_client.infer_embedding(["hello", "world"]) is None


@pytest.mark.asyncio
async def test_documents_and_queries_get_their_task_prefix():
    embeddings.clear_cache()
    backend = AsyncMock(side_effect=lambda texts: [[1.0] for _ in texts])
    with patch.object(embeddings, "infer_embedding", backend):
        await embeddings.get_embeddings_batch(["graphs"])
        await embeddings.get_embedding("graphs")

    assert [c.args[0] for c in backend.call_args_list] == [
        ["search_document: graphs"],
        ["search_query: graphs"],
    ]
    embeddings.clear_cache()


def test_triton_config_declares_what_the_client_sends():
    config = (ROOT / "triton/models/embedding/config.pbtxt").read_text()
    inputs = config.split("input [", 1)[1].split("output [", 1)[0]
    outputs = config.split("output [", 1)[1].split("instance_group", 1)[0]

    assert set(re.findall(r'name: "(\w+)"', inputs)) == {
        "input_ids", "attention_mask", "token_type_ids",
    }
    assert re.findall(r'name: "(\w+)"', outputs) == ["sentence_embedding"]


def test_api_container_can_read_the_tokenizer():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert "./triton/models:/app/triton/models:ro" in compose["services"]["neuralforge"]["volumes"]


def test_model_weights_stay_out_of_the_image():
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    assert "**/*.onnx" in ignored
