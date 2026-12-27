# NeuralForge Ingestion Guide

Every source goes through the same steps: extract text, mask PII, chunk, embed, store.

If your server uses `NEURALFORGE_API_KEY`, add `-H "X-API-Key: $NEURALFORGE_API_KEY"` to the `curl` commands. The example scripts read the variable themselves.

## Supported sources

| Source | Route | Input |
|:---|:---|:---|
| Blog or website | `POST /api/ingest/blog` | A public URL |
| Documents | `POST /api/ingest/documents` | PDF, DOCX, TXT, MD, HTML, CSV |
| Conversation exports | `POST /api/ingest/conversations` | Claude, ChatGPT, Slack, JSONL, Markdown |
| Live chat messages | `POST /api/ingest/auto-capture` | A JSON list of messages |

There is no YouTube, arXiv or audio and video ingestion.

## Blog

```bash
curl -X POST http://localhost:8090/api/ingest/blog \
  -H "Content-Type: application/json" \
  -d '{"url": "https://timdettmers.com", "name": "Tim Dettmers", "creator": "Tim Dettmers", "max_articles": 50}'
```

```bash
python examples/ingest_blog.py --url "https://timdettmers.com" --expert "Tim Dettmers" --max-articles 50
```

Articles are discovered from the feed, the sitemap or links on the page (`strategy`, default `auto`). The call returns when the scrape has finished. Only public `http` and `https` addresses are fetched, and every redirect is checked again. URLs with credentials, or with a host name that does not resolve, are refused. `robots.txt` is read to find sitemaps; its crawl rules are not enforced, so check a site's terms before scraping it. `SCRAPE_REQUEST_DELAY` (default 1.5 seconds) and `SCRAPE_REQUEST_TIMEOUT` (default 15) control pacing.

To scrape a source daily at 2 AM, register it:

```bash
curl -X POST http://localhost:8090/api/ingest/sources \
  -H "Content-Type: application/json" \
  -d '{"url": "https://timdettmers.com", "name": "Tim Dettmers", "creator": "Tim Dettmers"}'
```

Each run reads up to 50 articles: first the addresses it has never read, then the ones read longest ago. A long blog is therefore covered over several nights, and an edited article replaces its older text when its turn comes. The times are kept in `data/scrape_progress.json`; deleting that file only starts the order again.

The list is kept in `data/sources.json` (under `DATA_DIR`). Docker Compose puts that directory on the `forge-data` volume, so the list survives rebuilding the container.

A page, feed or sitemap larger than `MAX_FETCH_MB` (20 MB after unpacking) is skipped, with a warning in the log. So is one sent with `br`, `deflate` or stacked compression: only gzip is asked for. One sitemap discovery reads at most 500 sitemaps and keeps at most 50,000 addresses.

## Documents

```bash
curl -X POST http://localhost:8090/api/ingest/documents \
  -F "file=@paper.pdf" \
  -F "creator=Research Team" \
  -F "title=Optional title"
```

```bash
python examples/ingest_documents.py --folder ./papers --expert "Research Team" --recursive
```

Without a title, the document's own title is used, then the file name.

### A new version of a document

Uploading a changed file adds its passages beside the old ones, and `older_passages` in the response says how many old ones remain. To replace them, add `replace=true`:

```bash
curl -X POST http://localhost:8090/api/ingest/documents \
  -F "file=@policy.pdf" \
  -F "creator=Research Team" \
  -F "replace=true"
```

The earlier version is whatever document is stored under the same file name and `creator`, so do not use `replace` for two different files that share a name. It is refused for a file name that gets masked, such as one with a 10-digit number: rename the file. Old passages are removed only after every new one is stored.

### An outdated document

Upload it with `withdrawn=true`, or mark it later: on the dashboard under **Data clean-up**, or with `PATCH /api/documents`. It then gives way to current documents in search and chat. The [data clean-up](../README.md#data-clean-up) also looks for outdated documents by itself, once a week.

What was decided about a document holds when the same text is uploaded again, and `note` in the response says so. A text that the clean-up removed is refused with `409`, so that a script that uploads a whole folder does not bring it back. Add `restore=true` if you want it back. That also brings back a text that is still stored but hidden.

### Removing a document

```bash
curl -X DELETE -G http://localhost:8090/api/ingest/documents \
  --data-urlencode "creator=Research Team" \
  --data-urlencode "source=policy.pdf"
```

`source` is the file name, or the address of a scraped article, as search results show it. No backup is kept, so this cannot be undone. A scraped article comes back on a later run while its source is configured. For a document that is merely outdated, use the [data clean-up](../README.md#data-clean-up): it hides the document first and keeps a backup when it removes it.

## Conversations

```bash
curl -X POST http://localhost:8090/api/ingest/conversations \
  -F "file=@export.json" \
  -F "creator=Team Chat"
```

The format is detected; pass `fmt` to override it. Exports from ChatGPT, Claude and Slack can be uploaded as JSON. Text counts as a chat only when both sides speak in it; other text is stored whole. `unread` in the response counts entries of an export without text, such as images.

## Responses and retries

Ingestion is synchronous. The response counts what was stored and what failed.

- `200` with `failed` above zero: part of the content was stored.
- `400`: nothing usable in the file, or a URL the server will not fetch.
- `409`: this text was removed by the data clean-up. Nothing was stored.
- `503`: a service or the record of clean-up decisions cannot be used. The reply says which, and whether the text was stored. Upload it again in the same way.
- `502`: there was content and none of it was stored. Check Triton and Qdrant, then retry.

Retrying is safe: point IDs come from the content, so a repeat overwrites instead of duplicating.

## PII masking

Email addresses, US phone numbers, social security numbers, card numbers and IP addresses are replaced with `[REDACTED]` in text, titles and file names before anything is stored. Web page addresses are kept as they are, so a source can still be opened. These are pattern matches. Names, street addresses and other identifying text are not removed.

## Chunking and embedding

Text is split into chunks of about 500 characters with 50 characters of overlap (in a control catalog, the last chunk of a control can run to 649 so that no short remainder stands alone). Each chunk is embedded as a 768-dimension vector with `nomic-embed-text-v1.5`, in batches.

Document uploads also start a new chunk at each control heading of a catalog: an all-capitals line such as `AC-11 DEVICE LOCK` with `Control:` or a withdrawal note under it. A short control is then kept in one piece.

The document's name (the title you give, otherwise the file name) is embedded with each of its chunks, so that a question naming the document can find a passage from the middle of it. The name is not added to the stored text.

Documents uploaded before this behavior keep their old vectors until uploaded again, which updates them in place. A catalog with control headings is now cut differently, so uploading it into the same collection adds new chunks beside the old ones. Upload such a catalog with `replace=true`.

## What happens in the graph

Ingestion adds the creator as an expert node. It does not create concept nodes or link experts to topics. The discovery job, every 6 hours by default, compares pairs of experts and records where they agree, disagree or extend one another.
