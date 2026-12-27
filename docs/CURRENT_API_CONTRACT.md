# NeuralForge Current API Contract

Date: 2026-12-26

This document records the API surface implemented in the codebase. `/api/v1/*` is not supported and has no aliases; the migration map at the end is for older clients.

## Source Of Truth

The route inventory below is derived from FastAPI route decorators in:

- [forge/api/main.py](../forge/api/main.py)
- [forge/api/routes/cleanup.py](../forge/api/routes/cleanup.py)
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
- Search results, each with `withdrawn` (`true` for a passage from an outdated document). While enough current passages exist, an outdated one is returned only if it ranks among the best `limit`, and outdated ones get at most a quarter of `limit` (one place when `limit` is 2 or 3, none when it is 1), and are listed after them. Where they are known, `reason` and `replaced_by` say why it is outdated and the title of what replaced it.
- `required_for`, on passages of an outdated edition that something still requires, when the question is about that: they count as current in it. In a question about CMMC Level 2 these are the passages of SP 800-171 Rev. 2.
- Passages of [hidden](#data-clean-up-routes) documents are never returned.
- When the query names a control, requirement, practice or clause number, such as `AC-11`, `3.5.3`, `IR.L3-3.6.1e` or `252.204-7009`, the passages that define it come first, in up to half of the places. Any others that define it keep the place they earn by closeness and keywords. See [Questions that name a number](#questions-that-name-a-number).
- Layered context fields: `layer_0`, `layer_1`, `layer_2`, `layer_3`, `total_tokens`, `layers_used`, `experts_referenced`, and `assembled`. Retrieved lines in layers 1 to 3 start with `> `, as the model receives them.

Returns `503` when the embedding service or Qdrant cannot be reached, rather than an empty result.

Important distinction:

- This endpoint returns search/context, not a generated answer.
- Generated answers are routed through `POST /v1/chat/completions`.

#### Questions that name a number

Search, chat and the MCP search tools look up the first three numbers a question names. These forms are recognised:

| Form | Examples |
|:---|:---|
| Control | `AC-11`, `IA-5` |
| Requirement | `3.5.3`, `03.05.03`, `3.1.1e` |
| CMMC practice | `IR.L3-3.6.1e`, `AC.L1-b.1.i` |
| FAR or DFARS clause | `252.204-7009`, `52.204-21(b)(1)(vii)` |

- **What counts:** a passage defines a number when a line starts with it, a title or sentence follows, and there are at least 130 characters before the next numbered heading. Mentions, tables of contents and table rows do not count, except the last row of a table when ordinary text follows it.
- **Which documents:** up to three for each number, with up to two more passages where the text runs on. Current documents go first, then those that spell the number as the question does, then those that give it as a CMMC practice or, in a question about Level 2, SP 800-171 Rev. 2, then the closest. Of a document uploaded more than once, the newest upload that defines the number counts. Upload with `replace` to remove the earlier ones.
- **Spelling:** `3.5.3` also finds `03.05.03`, and the other way round. If three current documents use the question's spelling, the third gives way to a current one that uses the other, so that SP 800-171 Rev. 3 is not left out. Questions about Level 2 are the exception.
- **Level 2 practices:** `MP.L2-3.8.3` is looked up as `3.8.3`.
- **Enhancements:** `AC-2(1)` is looked up under its control, `AC-2`.
- **Cost:** the lookup compares every stored passage, because there is no text index. It added about 0.06 seconds with 25,672 passages, and grows with the library.

Limits:

- A version or date such as `3.12.1` looks like a requirement number. If a document defines that number, its passages are given too.
- Documents number their own sections too. A question about section 3.1.3 of some other document usually gets the requirement 3.1.3 instead.
- A withdrawn control that has only a line of text is not found this way.
- A small `limit` leaves room for few definitions, because long sections take three passages each. With such sections and a `limit` of 8 to 13, two of the numbers a question names get theirs. With 7 or less, only the first does.
- A passage found by its number is given even if it is not close to the question. As with any question, whoever can add documents, or writes a blog that is followed, can influence what is found.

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
- `withdrawn`: optional form field, `true` or `false`. Left out, a document that opens with one of NIST's two withdrawal notices is marked withdrawn: the one for old editions, or the one for drafts. Other publishers' notices are not recognised.
- `restore`: optional form field, default `false`. With `true`, a text that the data clean-up removed is stored again, and one that it hid can be found again.

The response includes `state` (`current`, `outdated` or `hidden`), `withdrawn` (`true` for the last two) and `note`, a sentence for the uploader or `null`. Search, chat and the MCP search tools prefer passages from other documents over outdated ones; nothing is removed, because a rule can still require an outdated edition.

What was decided earlier about a document still holds when the same text is uploaded again, and `note` says so:

| Uploaded | What happens |
|:---|:---|
| The same text, marked or hidden | The decision stays. `withdrawn=false` lifts it, and so does `PATCH /api/documents`. `restore=true` brings a hidden one back |
| A different text under the same name | It counts as current, and the next clean-up run suggests marking it as well |
| The same text under another name | It counts as current. If the other copy was marked, hidden or removed, the next clean-up run asks about this one |
| A text that was removed, or an older one that was removed with it | `409`, and nothing is stored, unless `restore` is set |

If the record of decisions cannot be read, an upload is stored all the same and `note` says that an earlier decision may be missing. With `restore` it returns `503` and stores nothing. What you say with `withdrawn` or `restore` is recorded once the text is stored. If that fails, the reply is `503` and says so, and uploading the file again in the same way finishes it. The same goes for a `503` that says that passages from an earlier upload could not be marked like this one.

One such rule is built in: 32 CFR 170.14(c)(3) makes the CMMC Level 2 requirements identical to those in NIST SP 800-171 Rev. 2, which NIST has withdrawn, and 32 CFR 170 also names SP 800-171A of June 2018, which NIST has replaced. If one of these is uploaded with NIST's notice or with `withdrawn=true`, its passages are stored with `required_for: "CMMC Level 2"`. It is recognised by that notice, by NIST's title page with the address of the publication, or else if its title or its file name is nothing but that number. A draft of either is not required, and neither is a document that is only called after one, such as a self-assessment. The passages count as current when the question mentions Level 2 or `L2`, and as withdrawn otherwise. Any other outdated document can get such a note through `PATCH /api/documents`. Levels of other schemes are not taken for it when they are written as in `FIPS 140-2 Level 2`, `security level 2`, `assurance level 2` or `impact level 2`. A copy stored before this existed has to be uploaded again, with the same `creator`, or marked by hand.

- `replace`: optional form field, default `false`. With `true`, passages of an earlier version are removed once every new passage is stored. The earlier version is whatever document is stored under the same file name and `creator`. A file name that holds what looks like personal data, such as a 10-digit number, is stored masked, and other files can then have the same name: `replace` answers `400` for it and stores nothing.

The response also includes `source` (the name the document is stored under), `replaced` (older passages removed) and `older_passages` (older passages still stored, or `null` when they could not be looked up). The default keeps them because two different files can share a name. If some new passages failed to store, nothing is removed. `503` means the earlier version could not be looked up (nothing was stored) or not removed (the new one was); the message says which, and repeating the upload is safe.

Supported extensions are taken from `LOADERS` in [forge/ingest/document_loader.py](../forge/ingest/document_loader.py).

A file over `MAX_UPLOAD_MB` (default 100), or one whose extracted text is longer than that, returns `413` and stores nothing. A DOCX or CSV that is damaged, needs a password, or is packed with a compression method Word does not use returns `400`. A PDF that is damaged, needs a password, or takes more than `PDF_TIMEOUT_SECONDS` (default 120) or `PDF_MAX_MEMORY_MB` (default 4096, Linux only) to read returns `400`. If the PDF reader itself cannot start, the upload returns `503` and the log says why to look. The API refuses to start with `PDF_TIMEOUT_SECONDS` under 1 or `PDF_MAX_MEMORY_MB` under 512. `creator` and `title` are limited to 300 characters (`422`).

Current behavior:

- Saves upload to a temp file.
- Loads/extracts document text.
- Scrubs PII.
- Chunks text.
- Asks the record of clean-up decisions what holds for this text.
- Calls `ingest_chunks()`.
- Publishes an `ingest_complete` event.

### `DELETE /api/ingest/documents`

Purpose: deletes every passage stored under a `creator` and a `source`. No backup is kept, so this cannot be undone. To take an outdated document out of the library with a backup, see [Data Clean-up Routes](#data-clean-up-routes).

Both are required query parameters. `source` is what the upload response and search results show: a file name, or the address of a scraped article. A masked file name (with `[REDACTED]` in it) can stand for several files, and all of them are removed. A scraped article comes back on a later run while its source is configured. The record of clean-up decisions keeps what was decided about it, with the title and the quoted evidence.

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

Returns `502` when nothing was stored and nothing was already stored, including when no article could be found or fetched. The response counts `unfetched` (the part of `skipped` that could not be fetched), `removed` (the part of `skipped` that was left out because the data clean-up removed it) and `failed`. An article that was marked, hidden or removed stays so when its text changes. It also stays so at another address of that `creator` that shows the text that was judged, unless the library has it there already, see [Articles](DATA_CLEANUP_SPEC.md#articles). If the record of clean-up decisions cannot be read, the request returns `503` and fetches nothing, because a removed article could come back.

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

## Data Clean-up Routes

Outdated documents are marked, hidden and removed through these routes. The [README](../README.md#data-clean-up) explains the feature, and the [specification](DATA_CLEANUP_SPEC.md) has the rules and guards in full.

Implemented in: [forge/api/routes/cleanup.py](../forge/api/routes/cleanup.py)

| `state` | In search and chat | Passages |
|:---|:---|:---|
| `current` | Used normally | Stored |
| `outdated` | Gives way to current documents and is labelled | Stored |
| `hidden` | Not used | Stored |
| `removed` | Not used | Deleted, with a backup |

A document is a `creator` and a `source`; its text is the newest upload under that name. Only uploads and blog articles take part. What is decided is recorded first, in `cleanup/decisions.json` in the data folder, and then copied to the passages, so a decision holds even if the index is built again.

Failures, for all of them:

- `400`: the change makes no sense, such as a replacement that is not in the library.
- `404`: nothing is stored under that name, or the suggestion is not on the list any more.
- `409`: it cannot be done as things are now. The message says why, for example because the text has changed or somebody has decided since.
- `422`: a field is missing, misspelled or too long.
- `503`: Qdrant, the embedding service, the record, the approval list, a question set or a backup cannot be used. The message says whether anything was changed. If a decision was recorded and the passages could not follow, the next run puts them right.

### `GET /api/documents`

Purpose: lists every uploaded document and followed article, removed ones included.

Returns `documents`, `count`, and `removed_passages`. These are what else can come back from a backup: passages that an earlier upload had left behind, and earlier texts of a document that has another text now, or whose later text was removed as well. Each entry has:

| Field | Meaning |
|:---|:---|
| `creator`, `source`, `title`, `source_type` | Which document it is. `source_type` is `document` or `blog`, and `null` for a removed one |
| `passages`, `left_behind` | Its passages, and those that earlier uploads under this name left behind |
| `stored_at` | When its text was stored |
| `state`, `decided_by`, `decided_at` | The state, and who decided that: `person`, `rule`, or `upload` if it was only stored |
| `reason` | `withdrawn`, `replaced`, `draft`, `stored twice` or `no longer applies` |
| `replaced_by` | `title`, and `creator` and `source` if the newer document is in the library |
| `required_for` | What still requires it, such as `CMMC Level 2` |
| `found_by`, `evidence`, `evidence_from` | The rule that found it, or `model`, with the words that show it and the document they are from |
| `backup` | The name of the backup file, for a removed document |
| `also_at` | A list of the other addresses where an article was seen that was marked, hidden or removed. Empty for anything else |

### `PATCH /api/documents`

Purpose: marks a document as outdated, hides it, or brings it back, also after it was removed.

```json
{
  "creator": "Security Team",
  "source": "access-policy-2023.pdf",
  "state": "outdated",
  "replaced_by": {"creator": "Security Team", "source": "access-policy-2025.pdf"},
  "required_for": "Contract 7"
}
```

- `creator` and `source` name the document. The other fields change it, and one that is left out stays as it is.
- `state`: `current`, `outdated` or `hidden`. `current` lifts everything, so `reason`, `replaced_by` and `required_for` cannot be given with it.
- `replaced_by`: a document in the library, or a title as text for one that is kept elsewhere. `null` empties it. A document that is not in the library returns `400`, and two documents that would replace each other return `409`.
- `required_for`: up to 100 characters. The document counts as current in a question that contains these words; `CMMC Level 2` is also recognised as `Level 2` and `L2`. `null` or an empty text removes the note. Left out when a current document is marked, SP 800-171 Rev. 2 and SP 800-171A of June 2018 get `CMMC Level 2`, if they are recognised as [above](#post-apiingestdocuments).
- `reason`: only needed to correct it. Left out, it is `replaced` or `no longer applies`, depending on `replaced_by`, unless the document already has another one.
- `backup`: which backup to restore, if several texts of this name were removed. Left out, the latest one comes back. The others stay removed. A backup can also hold older passages that went with the document. Those that somebody has decided about by themselves since do not come back with it.
- `stored_at`: optional, as in the list. If the document was uploaded again or removed since, the change is refused with `409`.
- `decided_at`: optional, as in the list. If something else was decided about the document since, the change is refused with `409`, and the message says what holds now. The dashboard sends both, so that a page that was opened earlier does not undo what somebody else decided.

Returns the document as in the list. Search and chat follow at once, and nothing is embedded again. The exception is a restored document whose embedding model has changed since: its text is embedded with today's model.

The API does not take `removed` as a state. A document is only removed by accepting the suggestion to do so.

### `POST /api/cleanup/run`

Purpose: starts a run now. Returns `202` with `{"running": true}`, and `409` if a run is going on. The run goes on in the background and its result is in `GET /api/cleanup`.

### `GET /api/cleanup`

Purpose: returns the approval list, the last ten reports, the next run and the settings.

- `running`: whether a run is going on.
- `suggestions`: what waits for an answer, see the first table below.
- `reports`: the last ten runs, the latest first, see the second one.
- `next_run`: a date and time with its offset, such as `2026-12-27 03:00:00+00:00`, or `null` without a weekly run.
- `settings`: `day`, `auto`, `wait_days`, `trusted`, `questions` and `model_checks`.

| In a suggestion | Meaning |
|:---|:---|
| `id` | Names it in an answer. It changes with anything else that the suggestion shows |
| `creator`, `source`, `title` | The document |
| `fingerprint`, `left_behind` | Hashes of the text it is about, and of the passages of earlier uploads that a removal would take too |
| `propose` | The step, see the third table |
| `reason`, `replaced_by`, `required_for`, `found_by`, `evidence`, `evidence_from` | As in the list of documents |
| `certain` | Whether a run may mark the document by itself, if that is allowed |
| `notes` | What to know before answering. For `hidden`, except for a second copy, that includes which known answers would lose something if only this document went, as things were when the run looked |
| `cited_by` | The current documents that name this edition most often, with how often. `null` for a document without a publication number, for which this cannot be checked |

| In a report | Meaning |
|:---|:---|
| `by`, `started_at`, `finished_at` | `person` or `schedule`, and when the run was |
| `documents`, `put_right` | How many documents it checked, and how many it put right: their marks did not match the record, or a removal had stopped halfway |
| `asked` | How many pairs of documents the model compared |
| `marked`, `hidden` | The documents that it marked or hid by itself |
| `required` | The outdated documents that stay, each with what requires it |
| `listed` | How many suggestions it left |
| `problems` | What could not be done or checked |

| `propose` | Accepting it | Keeping it |
|:---|:---|:---|
| `outdated` | Marks the document | It counts as current |
| `hidden` | Hides it | It stays as it is |
| `removed` | Writes a backup and deletes its passages | It stays hidden |
| `leftovers` | Writes a backup and deletes the passages of earlier uploads | They stay |
| `back` | Gives a hidden document the state that it had before | It stays hidden |

### `POST /api/cleanup/suggestions/{id}`

Purpose: answers a suggestion. Accepting carries it out at once.

```json
{"answer": "accept", "replaced_by": "The 2025 handbook"}
```

- `answer`: `accept` or `keep`. What is kept is not suggested again until the text of the document changes.
- `replaced_by`: optional, only when accepting `outdated`, otherwise `400`. It corrects what replaced the document, in the same two forms as above. A text that is nothing but the number of a publication, such as `NIST SP 800-88 Rev. 2`, is linked by a later run once the publisher's own copy of that edition is stored under the same `creator`. Any other text stays as it is.

Returns the document as in the list. `409` also if what replaced the document has gone since.

Accepting `hidden` asks the questions of `CLEANUP_QUESTIONS` again first, which took 6.5 seconds with 90 of them. If that shows a loss that is not in `notes`, the reply is `409` and nothing is hidden. The suggestion then names that loss, has a new `id` and can be accepted again. If the questions cannot be asked, the reply is `503`, and nothing is hidden either.

There is no MCP tool for these routes, so that an AI client cannot approve anything in a person's place.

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
- Adds `neuralforge_provenance` if experts were referenced, retrieval failed or a caution was kept out of a JSON answer. `passages` lists what the model was given: expert, title, source, chunk index, score and `withdrawn`, whether the document is outdated. Where they apply, a passage also has `reason`, `replaced_by` and `required_for`, as in search results. If the request sets a JSON `response_format`, a caution from the output rail is in `caution` here instead of in the answer, which stays valid JSON.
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
