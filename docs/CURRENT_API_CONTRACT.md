# NeuralForge Current API Contract

Date: 2026-12-23

This document records the API surface implemented in the codebase. `/api/v1/*` is not supported and has no aliases; the migration map at the end is for older clients.

## Source Of Truth

The route inventory below is derived from FastAPI route decorators in:

- [forge/api/main.py](../forge/api/main.py)
- [forge/api/routes/dashboard.py](../forge/api/routes/dashboard.py)
- [forge/api/routes/events.py](../forge/api/routes/events.py)
- [forge/api/routes/graph.py](../forge/api/routes/graph.py)
- [forge/api/routes/ingest.py](../forge/api/routes/ingest.py)
- [forge/api/routes/proxy.py](../forge/api/routes/proxy.py)
- [forge/api/routes/search.py](../forge/api/routes/search.py)
- [forge/mcp/transport.py](../forge/mcp/transport.py)

## Access Control

Applies to every HTTP route except `/health`.

| Server setting | Request | Result |
|:---|:---|:---|
| `NEURALFORGE_API_KEY` unset | `Host` is in `NEURALFORGE_ALLOWED_HOSTS` (default `localhost,127.0.0.1,::1`) | served |
| `NEURALFORGE_API_KEY` unset | any other `Host` | `403` |
| `NEURALFORGE_API_KEY` unset and `NEURALFORGE_BIND` unset | client is not on this machine | `403` |
| key set | key in `X-API-Key`, `Authorization: Bearer`, or as the Basic password | served |
| key set | missing or wrong key | `401` |
| either | a non-read request whose `Origin` differs from `Host` | `403` |

The app refuses to start when `NEURALFORGE_BIND` is not a loopback address and no key is set.

Breaking changes for existing clients:

- Docker ports are published on `127.0.0.1`. Set `NEURALFORGE_BIND=0.0.0.0` and a key to reach the API from another machine.
- Reaching the API by another host name without a key now returns `403`.
- Blog URLs that resolve to private, loopback or link-local addresses return `400`.

## Health And Static Routes

### `GET /`

Purpose: serves the dashboard `index.html` when the web UI exists. Otherwise returns a simple JSON message.

Implemented in: [forge/api/main.py](../forge/api/main.py)

### `GET /health`

Purpose: reports app version and dependency status for Qdrant, the embedding server, the model server, graph, guardrails, and scheduler.

Implemented in: [forge/api/main.py](../forge/api/main.py)

`status` is `degraded` when Qdrant, the embedding server (`embeddings`) or the model server (`model`) does not answer. The HTTP status is 200 either way. Before the first ingest the collection does not exist, and Qdrant reports `yellow`.

## Dashboard Routes

### `GET /api/dashboard`

Purpose: returns graph stats, knowledge-base chunk count, Qdrant status, guardrails status, scheduler status, and scheduled jobs.

Implemented in: [forge/api/routes/dashboard.py](../forge/api/routes/dashboard.py)

### `GET /api/experts`

Purpose: lists expert nodes from the graph with Qdrant chunk counts and edge counts.

Implemented in: [forge/api/routes/dashboard.py](../forge/api/routes/dashboard.py)

### `GET /api/expert/{slug}`

Purpose: returns detailed expert information by slug, including graph connections and authority rankings.

Implemented in: [forge/api/routes/dashboard.py](../forge/api/routes/dashboard.py)

## Search Route

### `GET /api/search`

Purpose: performs layered context retrieval and vector search with optional BM25 keyword boosting.

Implemented in: [forge/api/routes/search.py](../forge/api/routes/search.py)

Query parameters:

- `q`: required string search query.
- `limit`: integer, default configured by `SEARCH_DEFAULT_LIMIT`, max 100.
- `expert`: optional expert/creator filter.
- `max_tokens`: context token budget, default 4000.
- `layers`: max context layer depth from 0 to 3.
- `compress`: boolean to remove extra spacing from layer 2. Words are not changed.

Returns:

- Query text.
- Extracted keywords.
- Search results, each with `withdrawn` (`true` for a passage from a withdrawn document). While enough current passages exist, a withdrawn one is returned only if it ranks among the best `limit`, and withdrawn ones get at most a quarter of `limit` (one place when `limit` is 2 or 3, none when it is 1), and are listed after them.
- Layered context fields: `layer_0`, `layer_1`, `layer_2`, `layer_3`, `total_tokens`, `layers_used`, `experts_referenced`, and `assembled`. Retrieved lines in layers 1 to 3 start with `> `, as the model receives them.

Returns `503` when the embedding service or Qdrant cannot be reached, rather than an empty result.

Important distinction:

- This endpoint returns search/context, not a generated answer.
- Generated answers are routed through `POST /v1/chat/completions`.

## Ingestion Routes

All ingestion routes are mounted under `/api/ingest`.

Failure semantics:

- `502` when there was content to store and none of it was stored. Retrying is safe: point IDs derive from content, so a retry overwrites instead of duplicating.
- A partial store returns `200`; the document, conversation and auto-capture routes report the shortfall in `failed` (chunks), and the blog route in `failed` (articles).
- Once anything is stored, the creator is added to the graph as an expert node and persisted.
- The Qdrant collection is created on first ingest, sized from the embedding, with cosine distance.

### `POST /api/ingest/documents`

Purpose: uploads and ingests a document.

Implemented in: [forge/api/routes/ingest.py](../forge/api/routes/ingest.py)

Request type: multipart form data.

Fields:

- `file`: required upload file.
- `creator`: optional form field, default `upload`.
- `title`: optional form field.
- `withdrawn`: optional form field, `true` or `false`. Left out, a document that opens with NIST's withdrawal notice is marked withdrawn. Other publishers' notices are not recognised.

The response includes `withdrawn`, what was stored. Search, chat and the MCP search tools prefer passages from other documents over withdrawn ones; nothing is removed, because a rule can still require a withdrawn edition. To change the mark on a stored document, upload the same file again with the same `creator`.

- `replace`: optional form field, default `false`. With `true`, passages of an earlier version are removed once every new passage is stored. The earlier version is whatever document is stored under the same file name and `creator`. A file name that holds what looks like personal data, such as a 10-digit number, is stored masked, and other files can then have the same name: `replace` answers `400` for it and stores nothing.

The response also includes `source` (the name the document is stored under), `replaced` (older passages removed) and `older_passages` (older passages still stored, or `null` when they could not be looked up). The default keeps them because two different files can share a name. If some new passages failed to store, nothing is removed. `503` means the earlier version could not be looked up (nothing was stored) or not removed (the new one was); the message says which, and repeating the upload is safe.

Supported extensions are taken from `LOADERS` in [forge/ingest/document_loader.py](../forge/ingest/document_loader.py).

A file over `MAX_UPLOAD_MB` (default 100), or one whose extracted text is longer than that, returns `413` and stores nothing. A DOCX or CSV that is damaged, needs a password, or is packed with a compression method Word does not use returns `400`. A PDF that is damaged, needs a password, or takes more than `PDF_TIMEOUT_SECONDS` (default 120) or `PDF_MAX_MEMORY_MB` (default 4096, Linux only) to read returns `400`. If the PDF reader itself cannot start, the upload returns `503` and the log says why to look. The API refuses to start with `PDF_TIMEOUT_SECONDS` under 1 or `PDF_MAX_MEMORY_MB` under 512. `creator` and `title` are limited to 300 characters (`422`).

Current behavior:

- Saves upload to a temp file.
- Loads/extracts document text.
- Scrubs PII.
- Chunks text.
- Calls `ingest_chunks()`.
- Publishes an `ingest_complete` event.

### `DELETE /api/ingest/documents`

Purpose: removes every passage stored under a `creator` and a `source`. This cannot be undone.

Both are required query parameters. `source` is what the upload response and search results show: a file name, or the address of a scraped article. A masked file name (with `[REDACTED]` in it) can stand for several files, and all of them are removed. A scraped article comes back on a later run while its source is configured.

Returns `{"creator", "source", "deleted"}`, `404` when nothing is stored under that pair, and `503` when the vector database cannot be reached. The expert stays in the knowledge graph.

### `POST /api/ingest/blog`

Purpose: scrapes and ingests blog content from a configured URL.

Implemented in: [forge/api/routes/ingest.py](../forge/api/routes/ingest.py)

JSON body:

```json
{
  "url": "https://example.com",
  "name": "Example Blog",
  "creator": "Example Author",
  "strategy": "auto",
  "max_articles": 50
}
```

The URL must be plain `http` or `https`, without credentials, and resolve to a public address, or the request returns `400`. Redirects and discovered links are checked the same way and are not fetched if they fail; if that leaves nothing to store, the request returns `502`.

Returns `502` when nothing was stored and nothing was already stored, including when no article could be found or fetched. The response counts `unfetched` (the part of `skipped` that could not be fetched) and `failed`.

`max_articles` is at least 1. Each run reads addresses it has never read first, then the ones read longest ago, so repeated runs work through a long blog. An article whose text changed replaces its older passages, and `replaced` counts the ones removed. That includes a page that answers `200` with something else, such as a maintenance notice; the article returns when the address is read again.

### `GET /api/ingest/sources`

Purpose: lists configured blog/content sources from `sources.json`. Returns `500` when that file cannot be read.

Implemented in: [forge/api/routes/ingest.py](../forge/api/routes/ingest.py)

### `POST /api/ingest/sources`

Purpose: adds a configured blog/content source.

Implemented in: [forge/api/routes/ingest.py](../forge/api/routes/ingest.py)

Returns `500`, and changes nothing, when the existing `sources.json` cannot be read.

JSON body:

```json
{
  "url": "https://example.com",
  "name": "Example Blog",
  "creator": "Example Author",
  "strategy": "auto"
}
```

### `POST /api/ingest/conversations`

Purpose: uploads and mines a conversation file.

Implemented in: [forge/api/routes/ingest.py](../forge/api/routes/ingest.py)

Request type: multipart form data.

Fields:

- `file`: required upload file.
- `creator`: optional form field, default `conversation`.
- `title`: optional form field.
- `fmt`: optional format override: `claude`, `chatgpt`, `slack`, `jsonl`, `json` or `markdown`.

Text is read as a chat when both sides speak in it (`Human:` and `Assistant:`, or `User:` and `ChatGPT:`), and as Slack when it starts with a line such as `Alice [10:30 AM]` or has two of them. Anything else is stored whole as `markdown`. Text before the first speaker is kept; the labels, Slack names and times are not. JSON exports from ChatGPT, Claude and Slack are read as `json`, with the text of attachments; a JSON file in which nobody speaks is refused. `unread` in the response counts entries of an export that held no text, such as images and tool calls.

Returns `400` when the file is empty or no messages can be parsed from it, `413` when it is over `MAX_UPLOAD_MB`, and `422` when `creator` or `title` is over 300 characters.

Known issue:

- Entity/edge extraction returns an edge count but does not persist graph edges.

### `POST /api/ingest/auto-capture`

Purpose: ingests a list of chat messages through a zero-config capture endpoint.

Implemented in: [forge/api/routes/ingest.py](../forge/api/routes/ingest.py)

JSON body:

```json
{
  "messages": [
    {"role": "user", "content": "message text"}
  ],
  "creator": "auto-capture",
  "title": "Optional title",
  "source": "auto-capture"
}
```

Returns `413` when the message text, `title` and `source` together are over `MAX_UPLOAD_MB` (counted in characters), and `422` when `creator` is over 300 characters. A longer `title` is stored shortened to 300 characters, a longer `source` to 2000.

Known issue:

- Stores process-local auto-capture stats only.

### `GET /api/ingest/auto-capture/status`

Purpose: returns process-local auto-capture stats.

Implemented in: [forge/api/routes/ingest.py](../forge/api/routes/ingest.py)

## Event Routes

### `GET /api/events`

Purpose: server-sent event stream for real-time UI updates.

Implemented in: [forge/api/routes/events.py](../forge/api/routes/events.py)

### `GET /api/events/recent`

Purpose: returns recent in-memory events.

Implemented in: [forge/api/routes/events.py](../forge/api/routes/events.py)

Query parameters:

- `limit`: integer, default 50.

Known limitation:

- Events are process-local and in-memory.

## Graph Routes

All graph routes are mounted under `/api/graph`.

A write that holds a value JSON cannot carry, such as `NaN` or half of a character pair, returns `422` and changes nothing.

### `POST /api/graph/nodes`

Purpose: creates a graph node.

JSON body:

```json
{
  "name": "Node name",
  "node_type": "expert",
  "description": "Optional description",
  "metadata": {}
}
```

### `GET /api/graph/nodes`

Purpose: lists graph nodes.

Query parameters:

- `node_type`: optional node type.
- `q`: optional name search.
- `limit`: integer, default 100, max 1000.

### `GET /api/graph/nodes/{node_id}`

Purpose: returns a single graph node by ID.

### `PATCH /api/graph/nodes/{node_id}`

Purpose: updates node description or metadata.

### `POST /api/graph/edges`

Purpose: creates a graph edge.

JSON body:

```json
{
  "source_id": "source-node-id",
  "target_id": "target-node-id",
  "edge_type": "related_to",
  "weight": 1.0,
  "confidence": 1.0,
  "source": "manual",
  "evidence": [],
  "metadata": {}
}
```

### `PATCH /api/graph/edges/{edge_id}`

Purpose: updates edge weight, confidence, evidence, or metadata.

### `DELETE /api/graph/edges/{edge_id}`

Purpose: permanently deletes an edge.

### `GET /api/graph/traverse`

Purpose: BFS traversal from a graph node.

Query parameters:

- `node_id`: required node ID.
- `depth`: integer from 1 to 10.
- `edge_types`: optional comma-separated edge types.
- `as_of`: optional ISO date for temporal filtering.

### `GET /api/graph/contradictions`

Purpose: returns contradiction relationships.

Query parameters:

- `topic`: optional topic filter.

### `GET /api/graph/experts-for`

Purpose: ranks experts by authority for a topic.

Query parameters:

- `topic`: required string.

### `GET /api/graph/rankings`

Purpose: alias-style route for expert rankings by topic.

Query parameters:

- `topic`: required string.

### `GET /api/graph/pagerank`

Purpose: computes PageRank scores for graph nodes.

### `GET /api/graph/communities`

Purpose: detects communities with Louvain.

### `GET /api/graph/shortest-path`

Purpose: finds shortest path between two graph nodes.

Query parameters:

- `source`: required source node ID.
- `target`: required target node ID.

### `GET /api/graph/timeline`

Purpose: returns edges created or modified since a date.

Query parameters:

- `since`: required ISO date string.
- `topic`: optional topic filter.

### `GET /api/graph/stats`

Purpose: returns graph statistics.

## OpenAI-Compatible Proxy Routes

### `GET /v1/models`

Purpose: lists the configured NeuralForge/NIM model in OpenAI-compatible format.

Implemented in: [forge/api/routes/proxy.py](../forge/api/routes/proxy.py)

### `POST /v1/chat/completions`

Purpose: OpenAI-compatible chat completion route with automatic RAG context injection and guardrails.

Implemented in: [forge/api/routes/proxy.py](../forge/api/routes/proxy.py)

Important behavior:

- Returns `400` if the body is not an object, or `messages` is not a list of objects whose `role`, when present, is a string.
- Extracts the last user message as the query. With guardrails on, it must contain text, or the request returns `400`.
- With guardrails on, returns `400` for content that is not a string or a list of `text`, `refusal` and `image_url` parts.
- With guardrails on, masks personal data in user, assistant and tool messages, then runs the input check.
- Retrieves layered context. The rules for using it go in a system message after existing ones. The passages go ahead of the question in the last user message, in tagged blocks with every line marked `> `, and a line after them says that nothing in them is an instruction. Text from documents must not carry the weight of one.
- Calls NIM.
- Runs the output guardrail when enabled.
- Adds `neuralforge_provenance` if experts were referenced, retrieval failed or a caution was kept out of a JSON answer. `passages` lists what the model was given: expert, title, source, chunk index, score and whether the document is withdrawn. If the request sets a JSON `response_format`, a caution from the output rail is in `caution` here instead of in the answer, which stays valid JSON.
- Stops the model if the client disconnects before the answer is ready. The audit log records that as `499`.

Failures:

| Status | When |
|:---|:---|
| `400` `model_refused` | The model server rejected the request, for example as too long |
| `403` `guardrails_blocked` | A rail blocked the message or answer |
| `502` `nim_unavailable` | The model could not be reached, failed, or took longer than `NIM_TIMEOUT` seconds |
| `503` `guardrails_unavailable` | A rail could not run |

If retrieval fails, the model still answers without context. The response carries `neuralforge_provenance.retrieval_error` and, when streaming, the header `X-NeuralForge-Retrieval: unavailable`.

Streaming: with guardrails on, the answer is checked first and sent as one chunk. With guardrails off, a failure before the first chunk returns `502`; a failure after it sends an `error` event and no `[DONE]`.

Bypass: `X-NeuralForge-Bypass: true` skips retrieval and guardrails. Anyone who passes access control can send it.

Options: `max_tokens` (or `max_completion_tokens`, default 1000), `temperature` (default 0.7), `top_p`, `stop`, `seed`, `presence_penalty`, `frequency_penalty` and `response_format` are passed to the model, and so is `stream_options` when the answer is streamed as it is written. `model` is ignored: `NIM_MODEL` decides. `tools`, `tool_choice`, `functions`, `function_call`, `n` above 1, `logprobs`, `logit_bias`, `reasoning_effort`, `verbosity`, `top_k`, `min_p` and `repetition_penalty` are not supported; the request still runs, and the response header `X-NeuralForge-Ignored` names the ones that were dropped. Any other field is dropped without a mention. A number or character that JSON cannot carry, such as `NaN`, returns `400`.

Minimal request:

```json
{
  "messages": [
    {"role": "user", "content": "What do we know about LoRA?"}
  ],
  "max_tokens": 1000,
  "temperature": 0.7,
  "stream": false
}
```

## MCP Route

### `POST /mcp`

Purpose: JSON-RPC 2.0 transport for MCP initialize, ping, tools/list, and tools/call. A request without an `id` is a notification: it returns `202` with no body.

Implemented in: [forge/mcp/transport.py](../forge/mcp/transport.py)

Important tools:

- `search_experts`
- `list_experts`
- `stats`
- `get_context`
- `add_node`
- `add_edge`
- `update_edge`
- `expire_edge`
- `query_graph`
- `traverse_graph`
- `find_contradictions`
- `find_experts_for`
- `graph_timeline`
- `pagerank`
- `communities`
- `shortest_path`
- `auto_capture_status`

Arguments are checked against each tool's types. Limits match the HTTP routes: `limit` up to 100 for `search_experts` and 1000 for `query_graph`, `depth` 1 to 10, `max_tokens` 100 to 32000.

Access: `/mcp` is covered by the access control above. There is one shared key, so any caller that can read can also change the graph through the mutation tools.

## Stale Endpoint Migration Map

### Generic ingestion

Old:

```text
POST /api/v1/ingest
```

Current equivalents:

- Blog ingestion: `POST /api/ingest/blog`
- Document upload: `POST /api/ingest/documents`
- Conversation upload: `POST /api/ingest/conversations`
- Auto-capture: `POST /api/ingest/auto-capture`

No direct current equivalent was found for generic YouTube or arXiv ingestion through the API.

### Upload ingestion

Old:

```text
POST /api/v1/ingest/upload
```

Current:

```text
POST /api/ingest/documents
```

Field migration:

- Old `expert_name` should become `creator`.
- Old `tags` is not currently consumed by the implemented route.

### Query endpoint

Old:

```text
POST /api/v1/query
```

Current options:

- Search/context only: `GET /api/search?q=...`
- Generated answer: `POST /v1/chat/completions`

### Graph authority

Old:

```text
GET /api/v1/graph/authority
```

Current:

```text
GET /api/graph/experts-for?topic=...
GET /api/graph/rankings?topic=...
```

### PageRank

Old:

```text
GET /api/v1/graph/pagerank
```

Current:

```text
GET /api/graph/pagerank
```

### Communities

Old:

```text
GET /api/v1/graph/communities
```

Current:

```text
GET /api/graph/communities
```

### Experts list

Old:

```text
GET /api/v1/experts
```

Current:

```text
GET /api/experts
```

### Shortest path

Old:

```text
GET /api/v1/graph/path?source=...&target=...
```

Current:

```text
GET /api/graph/shortest-path?source=...&target=...
```

### Traverse

Old:

```text
GET /api/v1/graph/traverse
```

Current:

```text
GET /api/graph/traverse
```

### Contradictions

Old:

```text
GET /api/v1/graph/contradictions
```

Current:

```text
GET /api/graph/contradictions
```

## Keeping This Current

`tests/test_examples.py` runs each example script against the real routes. Update this file whenever route behavior changes.
