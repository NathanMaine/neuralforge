<p align="center">
  <img src="docs/neuralforge-banner.jpg" alt="NeuralForge" width="100%">
</p>

<p align="center">
  <h1 align="center">NeuralForge</h1>
  <p align="center"><strong>Your experts. Your GPU. Your data never leaves.</strong></p>
  <p align="center">
    NeuralForge gives every GPU owner a team of domain experts on their desk, aligned to their research, tracking their field, always available, never forgetting.
  </p>
</p>

<div align="center">

[![NVIDIA NIM](docs/badges/nim.svg)](docs/NVIDIA_STACK.md#nim-nvidia-inference-microservice)
[![NVIDIA Triton](docs/badges/triton.svg)](docs/NVIDIA_STACK.md#triton-inference-server)
[![NVIDIA NeMo Guardrails](docs/badges/nemo-guardrails.svg)](docs/NVIDIA_STACK.md#nemo-guardrails)
[![NVIDIA RAPIDS cuGraph](docs/badges/rapids-cugraph.svg)](docs/NVIDIA_STACK.md#rapids-cugraph)
[![NVIDIA CUDA](docs/badges/cuda.svg)](docs/NVIDIA_STACK.md#cuda)

[![Latest release](docs/badges/release.svg)](https://github.com/NathanMaine/neuralforge/releases)
[![Python 3.12](docs/badges/python.svg)](docs/SETUP_WITHOUT_GPU.md#what-you-need)
[![License: Apache 2.0](docs/badges/license.svg)](LICENSE)
[![Status: working software, before 1.0](docs/badges/status.svg)](#current-status)

</div>

---

<div align="center">

[<img src="docs/demo/gifs/01-hero-walkthrough.gif" alt="NeuralForge end-to-end demo: upload, search, ask, refusals, graph and data clean-up" width="100%">](docs/demo/videos/neuralforge-walkthrough.mp4)

*Upload documents, search them, ask a local model, see what gets refused, and clear out an outdated policy. Recorded against a throwaway local stack with fictional data.*
[*Watch the video (MP4)*](docs/demo/videos/neuralforge-walkthrough.mp4)

</div>

## What It Is

NeuralForge is a private question-answering system for your own documents that runs on your own hardware. You upload files and blogs under the name of whoever wrote them. You then search them, or ask a model on your machine a question and get an answer that lists whose passages it was given. It also compares what your experts say, records where they disagree, and finds documents that have gone out of date so that you can take them out of the answers.

It is for one person or a small team that cannot send documents to a cloud service. You use it through a web dashboard, an OpenAI-compatible endpoint, a REST API or an MCP client.

## Current Status

> **Status: working software, version 0.2.0 (before 1.0), as of 2026-12-30. Not production-ready.**

| | |
|:---|:---|
| **Built** | Ingestion with attribution, hybrid retrieval, chat with guardrails, expert discovery, a knowledge graph, data clean-up, dashboard, REST and MCP |
| **Checked on the current code** | 3401 automated tests passed and 2 skipped; ruff is clean on `forge`, `tests` and `scripts`, and mypy on `forge` |
| **Run end to end, on earlier code** | On a laptop with a CPU-only Triton and Ollama standing in for NIM ([setup](docs/SETUP_WITHOUT_GPU.md)): ingestion, retrieval, chat, guardrails and expert discovery. On an NVIDIA DGX Spark: ingestion, retrieval, chat and guardrails, with Triton on the GPU, cuGraph installed and the bundled NIM serving Llama 3.1 8B |
| **Answer quality** | 37 and 39 of 60 [evaluation](docs/EVALUATION.md) answers fully correct in two runs on 2026-12-24, with `qwen4-35b-a3b` on a DGX Spark, not the bundled 8B NIM |
| **Not verified** | x86 hosts and discrete GPUs, and the data clean-up on the DGX Spark |
| **Not for** | Public use, or teams that need separate users or roles: access is one shared key, and the API runs as a single process |

Details: [Status and Known Limitations](#status-and-known-limitations).

---

## What It Does

| Capability | How it works |
|:---|:---|
| Your data stays on your hardware | With `NIM_URL` pointing at your own server, embeddings, search, the graph and the model run on your machines. Usage reporting by NeMo Guardrails and Qdrant is turned off. The app fetches web pages only when it scrapes your blogs, including pages their sitemaps and feeds link to on other hosts. |
| Attribution | Every passage carries its creator, and chat responses list the creators of the passages retrieved for the question. |
| Personal data masked before storage | Email, phone, SSN, card and IP address patterns in ingested text are replaced with `[REDACTED]`. A new creator name that looks like personal data is refused. |
| Guardrails on the chat endpoint | NeMo Guardrails judges the latest user message, and adds a caution when it spots an unknown person credited in forms such as "According to X" or "X Y argues". |
| Disagreements between experts | A scheduled job samples expert pairs, compares their closest sampled passages and has the model label them. |
| Knowledge that changes over time | Every relationship has `valid_from` and `valid_to`. |
| Answers from the current edition | Outdated documents give way to current ones and are labelled for the model, and a question that names a control number gets the passage that defines it. See [Keeping Answers Current](#keeping-answers-current). |
| A library that stays clean | Once a week it looks for documents that no longer apply and puts them on an approval list, each with its evidence. You decide what is marked, hidden or removed, and every step can be undone. See [Data Clean-up](#data-clean-up). |

---

## What's New

| Area | Change |
|:---|:---|
| Data clean-up | Outdated documents are found, marked, hidden and finally removed, in three stages. You choose which steps run on their own; removing always waits for your approval and keeps a backup. [How it works](#data-clean-up). |
| Access | The API listens on `127.0.0.1`. Serving other machines needs an API key. Cross-origin writes and blog URLs that resolve to non-public addresses are refused (DNS rebinding is not covered). Fetched pages are capped at `MAX_FETCH_MB`. |
| Ingestion | PDFs are read in a separate process with a time limit and, on Linux, a memory limit; uploads are size-limited, and failed storage is reported so a retry is safe. |
| Control catalogs | In uploaded catalogs each control such as `AC-11 DEVICE LOCK` starts a new passage (very short ones stay with a neighbour, long ones span several), and the document's name is embedded with each passage to help questions that name it. |
| Retrieval | In chat, weak matches are left out. Among the nearest passages, similarity and keyword ranking take turns, so an exact term can lift a passage that similarity ranked low. |
| Withdrawn documents | They are marked when uploaded, listed after current ones, and labelled for the model. NIST SP 800-171 Rev. 2 counts as current in questions about CMMC Level 2. [How it works](#outdated-documents). |
| Questions by number | A question that names a control, requirement or clause, such as `AC-11`, `3.5.3` or `252.204-7009`, also looks that number up, and the passages that define it come first. [How it works](#questions-that-name-a-control). |
| Guardrails | With guardrails on, a rail that cannot run fails the request. Only the latest user message is judged, and the `X-NeuralForge-Bypass` header skips the rails. |
| Privacy | Details joined to a file name by underscores are masked too, and Qdrant no longer reports usage statistics. More forms of personal data are masked, including a full IPv6 address with a port after it ([what counts](docs/INGESTION_GUIDE.md#pii-masking)). |
| GPU | On the GPU, Triton releases the extra memory its arena grew to after each request; cuGraph scores nodes that have no edges. |

<table>
<tr>
<td width="50%"><img src="docs/demo/gifs/02-ingest-and-search.gif" alt="Uploading documents, then searching them"></td>
<td width="50%"><img src="docs/demo/gifs/03-refusals.gif" alt="A prompt injection, an internal URL, an unsupported file and an unknown host being refused"></td>
</tr>
<tr>
<td align="center"><em>Upload, then search</em></td>
<td align="center"><em>What gets refused</em></td>
</tr>
</table>

---

## Architecture

```mermaid
flowchart TD
  subgraph clients["Clients"]
    ui["Web dashboard"]
    sdk["Scripts and OpenAI SDKs"]
    mcp["MCP clients"]
  end
  subgraph api["neuralforge-api (FastAPI, one process)"]
    gate["Audit log and access checks"]
    routes["Routes"]
    jobs["Scheduler: discovery, blog scrape, clean-up"]
    rails["NeMo Guardrails (chat only)"]
    core["Ingestion and retrieval"]
    cleanup["Data clean-up"]
    graph_engine["Graph engine (cuGraph or networkx)"]
  end
  subgraph outside["Other services"]
    llm["NIM or another OpenAI-compatible server"]
    triton["Triton: embeddings"]
    blogs["Public blogs"]
  end
  subgraph store["Persistence"]
    qdrant[("Qdrant: passages")]
    parquet[("Parquet: graph")]
    auditlog[("JSONL: audit log")]
    decisions[("JSON: clean-up decisions, backups")]
  end

  ui --> gate
  sdk --> gate
  mcp --> gate
  gate --> routes
  gate --> auditlog
  routes --> rails
  routes --> core
  routes --> graph_engine
  routes --> cleanup
  jobs --> core
  jobs --> cleanup
  jobs --> graph_engine
  rails --> llm
  routes --> llm
  jobs --> llm
  core --> triton
  core --> blogs
  core --> qdrant
  core --> graph_engine
  core --> cleanup
  cleanup --> qdrant
  cleanup --> llm
  cleanup --> decisions
  graph_engine --> parquet
```

Every request is logged, and every route except `/health` sits behind the access check. The chat route is the only one behind the guardrails. The scheduler runs inside the API process, so run one worker. Before a document or article is stored, ingestion asks the data clean-up what was decided about it.

**Four containers, one GPU.**

| Container | Role | NVIDIA Tech | Port |
|:---|:---|:---|:---|
| `neuralforge-api` | Knowledge platform API | RAPIDS cuGraph, NeMo Guardrails | 8090 |
| `neuralforge-nim` | LLM inference, OpenAI-compatible | NIM (the default image serves with vLLM) | 8000 |
| `neuralforge-triton` | Embeddings | Triton Inference Server | 8001 |
| `neuralforge-qdrant` | Vector storage | -- | 6333 |

### A document going in, a question coming out

```mermaid
sequenceDiagram
  autonumber
  actor C as Client
  participant A as API
  participant G as Guardrails
  participant T as Triton
  participant Q as Qdrant
  participant E as Graph engine
  participant M as Model server

  Note over C,E: Ingest
  C->>A: POST /api/ingest/documents
  alt unsupported type, no text, or too large
    A-->>C: 400 or 413
  else removed earlier by the data clean-up
    A-->>C: 409, send it with restore=true to bring it back
  else accepted
    A->>A: mask personal data, cut into passages
    A->>T: embed document name and passage
    A->>Q: upsert (ids come from the content)
    alt nothing stored
      A-->>C: 502, safe to retry
    else stored
      A->>E: add the creator as an expert
      A-->>C: 200 with chunks, ingested, failed
    end
  end

  Note over C,M: Ask (the X-NeuralForge-Bypass header skips rails and retrieval)
  C->>A: POST /v1/chat/completions
  A->>G: mask history, judge the last message
  alt message blocked
    A-->>C: 403
  else rail cannot run
    A-->>C: 503
  else allowed
    A->>E: graph lines, when the question text matches a node or topic
    A->>T: embed the question
    A->>Q: nearest candidates
    Note over A: Drop weak matches, rank, fit to a token budget.<br/>If retrieval fails, answer without context and say so.
    A->>M: question and context
    alt model unreachable
      A-->>C: 502
    else answered
      A->>G: attribution check
      A-->>C: answer, with provenance when anything was retrieved
    end
  end
```

### What is stored

```mermaid
erDiagram
  NODE ||--o{ EDGE : "source of"
  NODE ||--o{ EDGE : "target of"
  NODE ||--o{ PASSAGE : "expert name is the creator"
  DECISION ||--o{ PASSAGE : "is copied to the passages"
  NODE {
    string id
    string name
    string node_type "expert, concept, tool and others"
    string description
    dict metadata
    string created_at
  }
  EDGE {
    string id
    string source_id
    string target_id
    string edge_type "expert_in, contradicts and others"
    float weight
    float confidence
    string source "manual or auto-discovered (mined only if a caller sets it)"
    list evidence
    string valid_from
    string valid_to "empty while it still holds"
  }
  PASSAGE {
    string id "from creator, source, position and text"
    string text "masked"
    string creator
    string title
    string source
    string source_type
    int chunk_index
    string ingested_at
    string fingerprint "of the whole upload it came with"
    bool withdrawn "only if outdated or hidden"
    bool hidden "only if hidden"
    string reason
    string replaced_by
    string required_for "what still requires it"
  }
  DECISION {
    string creator
    string source
    string fingerprint "of the text it is about"
    list history "each state, who decided it and when"
    string reason
    string replaced_by
    string required_for
    string evidence
    string backup "once removed"
    list also_at "other addresses of the same article"
    string sketch "of an article, to know it again elsewhere"
  }
```

Nodes and edges are Parquet files. Passages and their 768-dimension vectors are in Qdrant. The decisions of the [data clean-up](#data-clean-up) are a JSON file, so they hold even when the index is built again.

---

## Walkthrough

Each screen below is from the recorded run. The data is fictional and the model is a local 8B model, so its wording will differ from run to run.

### 1. A fresh install

![Dashboard with no documents](docs/demo/screenshots/01-overview-empty.png)

**In:** nothing yet. **Out:** 20 starter concept nodes, no passages, no experts. The status dot stays yellow until the first upload creates the collection.

### 2. Upload

![Three uploads and their responses](docs/demo/screenshots/02-ingest.png)

**In:** a file and the name of who wrote it. **Guarantee:** in document text, titles, file names and the audit log, email addresses, phone numbers (US, or written with a `+`), dashed or labelled SSNs, 16-digit and American Express card numbers and IP addresses are masked before anything is embedded or stored ([what counts](docs/INGESTION_GUIDE.md#pii-masking)). A new creator name that looks like personal data is refused. Source URLs, other number formats, names and street addresses are not masked, and the audit log keeps the address each request came from. **Out:** how many passages were cut, stored and failed, and what was masked.

### 3. Dashboard

![Dashboard after ingestion](docs/demo/screenshots/03-dashboard.png)

**Out:** each creator is now an expert node with a passage count.

### 4. Search

![Search results for a device lock question](docs/demo/screenshots/04-search.png)

**In:** a question. **Out:** passages with their creator and similarity. The API returns this control as one passage; the dashboard shows its first lines.

### 5. Ask

![Generated answer with provenance](docs/demo/screenshots/05-chat-provenance.png)

**In:** an OpenAI-style chat request. **Guarantee:** passages below `RETRIEVAL_MIN_SCORE` are not shown to the model. **Out:** the answer, plus the creators of the passages retrieved for it. Some passages may be trimmed to fit the token budget.

### 6. Refusals

![Five refused or masked requests](docs/demo/screenshots/06-safety.png)

**In:** a prompt injection, a URL on the local machine, an unsupported file, and a request under an unknown host name. **Out:** `403`, `400`, `400`, `403`. The last entry shows a stored passage with its personal data masked.

### 7. Relationships

![An expert with an expert_in and a contradicts edge](docs/demo/screenshots/07-expert-detail.png)

**In:** edges posted to the graph API (the demo adds these itself; the discovery job was not part of the run). **Out:** the expert's connections.

### 8. Check the service

![Health, graph totals and contradictions](docs/demo/screenshots/08-verification.png)

**Out:** service health, node and edge totals, and recorded contradictions.

### 9. Data clean-up

![A suggestion to mark an older policy as outdated](docs/demo/screenshots/09-cleanup.png)

**In:** two versions of a policy, and a click on **Run now** (here without the chat model's check). **Out:** a suggestion with its evidence. Nothing changes until you answer. See [Data Clean-up](#data-clean-up).

---

## Deploy

This needs an NVIDIA GPU (see [Requirements](#requirements)). The default model needs no NVIDIA account or API key.

```bash
# 1. Clone
git clone https://github.com/NathanMaine/neuralforge.git
cd neuralforge

# 2. Configure (on a DGX Spark, then add the three lines shown below)
cp .env.example .env

# 3. Preflight check
bash check_env.sh

# 4. Download the embedding model and tokenizer (about 550 MB)
python3 -m venv .venv
source .venv/bin/activate
pip install httpx onnx
python scripts/download_model.py

# 5. Download the language model into the NIM's cache (about 8.5 GB)
docker compose run --rm --no-deps nim-llm download-to-cache --profiles

# 6. Launch
docker compose up -d --wait
```

Step 5 keeps the model download out of the launch, where a slow connection can outlast the NIM's health check. Steps 5 and 6 also pull the container images and build the app image, about 52 GB on a DGX Spark. The [Quickstart](docs/QUICKSTART.md) covers how to check that each part is ready and what to do if the NIM will not start.

### DGX Spark

The Spark has an ARM CPU, a GPU newer than some of the default images, and memory that the CPU and GPU share. These settings in `.env` were used to run it there:

```
RAPIDS_IMAGE=nvcr.io/nvidia/rapidsai/base:25.10-cuda13-py3.12
TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.10-py3
NIM_KVCACHE_PERCENT=0.30
```

- With the default Triton image the first embedding request took 25 s there; with 25.10 it took 1 s. The default RAPIDS image has not been tried on a Spark.
- `NIM_KVCACHE_PERCENT` limits the share of memory the NIM takes. At 0.30 it used about 34 GB of the Spark's 121 GB.
- With the model already downloaded, the NIM was ready 116 s after starting.
- If another model server already holds port 8000, set `NIM_PORT`.

### API keys and licensing

- No NGC key or `docker login` is needed for the default model. NVIDIA's [NIM quickstart](https://docs.nvidia.com/nim/large-language-models/2.1.6/get-started/quickstart.html) says a key is only required for Production Branch models and NIMs released before version 2.0.10. For one of those, set `NGC_API_KEY` in `.env` and run `docker login nvcr.io -u '$oauthtoken'` with the key as the password.
- NVIDIA says [Developer Program membership covers NIM containers for development and testing](https://developer.nvidia.com/nim), and points to NVIDIA AI Enterprise for production. The NIM prints the license terms for itself and the model; read them before serving real users.

No GPU? See [Setup Without an NVIDIA GPU](docs/SETUP_WITHOUT_GPU.md).

### Network access

The API and every backing service listen on `127.0.0.1` only. To open the API to your network, set both of these in `.env`:

```
NEURALFORGE_BIND=0.0.0.0
NEURALFORGE_API_KEY=<output of: openssl rand -hex 32>
```

Without a key, a server started with `uvicorn --host 0.0.0.0` or `docker run -p 8090:8090` refuses clients from other addresses. Setting `NEURALFORGE_BIND` turns that check off, because behind Docker's port mapping every client looks remote. Set it only where it matches how the port is published, as compose does.

Clients then send the key as `X-API-Key` or `Authorization: Bearer`. A browser prompts for it (leave the user name empty). `/health` stays open. The app refuses to start if it is told to bind publicly without a key. Traffic is plain HTTP, so put a TLS proxy in front of it on any network you do not trust.

---

## Run the Demo Yourself

One command records everything under `docs/demo/` again, replacing the files there:

```bash
python3 scripts/demo/run_demo_capture.py
```

It starts its own Qdrant and CPU Triton containers and the app on random loopback ports, loads fictional documents, drives a headless browser, checks the page text and reads the pictures and video frames (two a second) with OCR for private data, and removes what it started. The app it starts gets no `.env` values and no existing data; the privacy check reads local `.env*` files only to make sure none of their secrets appear in the output. It needs:

- Docker, and the CPU embedding model: `python scripts/download_model.py --cpu --repo triton/.local-models`
- the app's requirements in `.venv` (see [Setup Without a GPU](docs/SETUP_WITHOUT_GPU.md))
- a local model server: Ollama with `llama3.1:8b-instruct-q4_K_M` by default, or `--llm-url` and `--llm-model`
- for the script itself: `pip install playwright httpx pillow`, then `playwright install chromium`
- `ffmpeg` on your `PATH`, or `pip install imageio-ffmpeg`
- `tesseract`, to read the pictures and video frames during the privacy check

---

## Ingest Your First Expert

```python
import httpx

# Add Tim Dettmers' blog as a knowledge source
resp = httpx.post("http://localhost:8090/api/ingest/blog", json={
    "url": "https://timdettmers.com",
    "name": "Tim Dettmers",
    "creator": "Tim Dettmers",
    "strategy": "auto",
    "max_articles": 50,
}, timeout=900)
print(resp.json())
```

Or use the example scripts:

```bash
python examples/ingest_blog.py --url "https://timdettmers.com" --expert "Tim Dettmers"
python examples/ingest_documents.py --folder ./papers --expert "Research Team"
```

The scripts read `NEURALFORGE_API_KEY` from the environment if your server uses one.

---

## Ask Your Knowledge Base

```bash
# Retrieve layered context (returns search context, not a generated answer)
curl "http://localhost:8090/api/search?q=What+is+LoRA+and+why+does+it+work&layers=3"

# Or get a generated answer via the OpenAI-compatible endpoint
curl -X POST http://localhost:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is LoRA and why does it work?"}]}'
```

Context is assembled in layers. A chat request uses layers 0 to 2; `/api/search` can add layer 3:

| Layer | Source | Purpose |
|:---|:---|:---|
| 0 | System identity | Expert persona + attribution rules |
| 1 | cuGraph | PageRank rankings + contradiction warnings |
| 2 | Qdrant + Triton | Vector search passages, extra spacing removed |
| 3 | Deep search | Full uncompressed high-relevance passages |

---

## Keeping Answers Current

Standards get replaced and policies get rewritten, but to an embedding the old and the new text look much the same, and so do `AC-11` and `AC-12`. Search, chat and the MCP search tools therefore do two more things.

### Outdated documents

| When | What happens |
|:---|:---|
| Upload | A document that opens with NIST's withdrawal notice is marked as withdrawn. NIST puts one in front of old editions, and another in front of old drafts. For any other document, add `withdrawn=true` to the upload, or mark it later on the dashboard. |
| Search | Current passages go first. In a list of four or more they get at least three of every four places while they last, and outdated ones come at the end. |
| Answer | The model is told which passages are outdated and, if that is known, what replaced them. Search results carry `"withdrawn": true`. |
| CMMC Level 2 | NIST withdrew SP 800-171 Rev. 2, but 32 CFR 170 still assesses Level 2 against it. NIST's own file is recognised, whatever it is called, and gets a note. It then counts as current in a question that mentions Level 2, and as outdated in any other. You can give any document such a note. |

```bash
curl -X POST http://localhost:8090/api/ingest/documents \
  -F "file=@access-policy-2023.pdf" -F "creator=Security Team" -F "withdrawn=true"
```

A mark deletes nothing, stays when the same file is uploaded again, and can be changed at any time. Finding the outdated documents that nobody has marked is the job of the [data clean-up](#data-clean-up).

### Questions that name a control

"What does AC-11 require?" is answered from the text of AC-11, not from passages that are merely about access control:

1. **Read the number.** Controls (`AC-11`), requirements (`3.5.3`), CMMC practices (`IR.L3-3.6.1e`) and FAR or DFARS clauses (`252.204-7009`) are recognised, up to three in a question.
2. **Find its definition.** That is a passage where a line starts with the number and a title and text follow. Mentions and tables of contents do not count. `3.5.3` also finds `03.05.03`, as SP 800-171 Rev. 3 writes it.
3. **Choose the documents.** Up to three for each number, current ones first.
4. **Put them first.** They get up to half of the places, with the text that follows them. The passages that search finds in the usual way keep the rest.

On 30 questions that name a number, 20 of them kept back from tuning, 4 and 5 answers were correct in two runs without this, and 27 and 29 with it. See the [evaluation](docs/EVALUATION.md#questions-that-name-a-number-2026-12-26) and the [exact rules and limits](docs/CURRENT_API_CONTRACT.md#questions-that-name-a-number).

---

## Data Clean-up

A library slowly fills with documents that no longer apply: a withdrawn standard, last year's contract clause, a draft whose final version came later. They read like current ones, so search finds them and chat quotes them.

The data clean-up finds these documents, keeps them out of answers and, after a waiting period, removes them. **Nothing is removed without your approval, and every step can be undone.**

![A run finds the older of two policies. Once a person approves, it is marked as outdated, and search puts the current one first](docs/demo/gifs/04-data-clean-up.gif)

### The three stages

| Stage | What it does | Who decides |
|:---|:---|:---|
| 1. Mark | Records that a document is outdated, what replaced it and what still requires it | You, or a rule with certain evidence if you allow that |
| 2. Find | Looks for outdated documents and puts them on an approval list, each with its evidence | Rules and the chat model suggest, you answer |
| 3. Clean up | Every week: finds, marks, checks that no known answer gets lost, hides, and offers to remove what has been hidden for 30 days | You choose which steps run on their own. Removing always asks you |

One mark needs no permission: a document that opens with NIST's withdrawal notice, for an old edition or for a draft, is marked when it is uploaded, whatever the settings.

A document moves through four states:

```mermaid
stateDiagram-v2
  [*] --> Current: stored
  Current --> Outdated: mark
  Current --> Hidden: a second copy, if you approve
  Outdated --> Hidden: hide
  Hidden --> Removed: remove, 30 days later and only if you approve
  Outdated --> Current: undo
  Hidden --> Current: undo
  Removed --> Current: restore from the backup
```

| State | In search and chat | In the database |
|:---|:---|:---|
| Current | Used normally | Yes |
| Outdated | Gives way to current documents and is labelled, on the dashboard and for the model | Yes |
| Hidden | Not used | Yes |
| Removed | Not used | No, but a backup is kept |

### Using it

Open the dashboard at `http://localhost:8090` and scroll to **Data clean-up**.

1. **Run now** looks through the library. The same run starts by itself every Sunday at 03:00. The first one takes a few minutes, because the chat model compares documents that are close to each other: 140 seconds for 76 documents. Later runs only ask it about new texts, and the next one took 4 seconds. Search and chat go on meanwhile.
2. **Answer the suggestions.** Each one shows the evidence, what replaced the document, which current documents still name it, and what else you should know. A quote comes with the document it is from. If something else replaced it, correct that on the card first. Then accept the suggestion, or keep the document as it is. You are not asked the same thing again until the document's text changes.
3. **Expect one question at a time.** The first run asks whether to mark a document as outdated. The next one asks whether to hide it. When it has been hidden for 30 days, a run asks whether to remove it.
4. **Look at what a run did.** The lines above the suggestions name every document that the last run marked, hid or kept, and what it could not check.
5. **All documents** lists the library with the state of each document. **Change** marks, hides or brings back any of them, and records what replaced it or what still requires it. If somebody else has decided about that document in the meantime, your change is refused, and the page shows what holds now.

The API does the same:

```bash
# Mark a document as outdated and say what replaced it
curl -X PATCH http://localhost:8090/api/documents \
  -H "Content-Type: application/json" \
  -d '{"creator": "Security Team", "source": "access-policy-2023.pdf", "state": "outdated",
       "replaced_by": {"creator": "Security Team", "source": "access-policy-2025.pdf"}}'

# Start a run. It goes on in the background
curl -X POST http://localhost:8090/api/cleanup/run

# Read what it suggests and did, once this says "running": false
curl http://localhost:8090/api/cleanup
```

The routes are described in the [API contract](docs/CURRENT_API_CONTRACT.md#data-clean-up-routes).

### What a run looks for

| Evidence | Example | What follows |
|:---|:---|:---|
| The document says that it was withdrawn | NIST's withdrawal notice on the first page, also the one for drafts | Certain |
| A later edition names the one it replaces | SP 800-61 Rev. 3 says that it "supersedes NIST SP 800-61r2" | Certain if that is NIST's own record and you trust NIST, otherwise a suggestion |
| A newer edition is in the library | SP 800-53 Rev. 4 beside Rev. 5 | A suggestion |
| Another document says that it was replaced | An FAQ says "SP 800-53 Rev. 5 supersedes SP 800-53 Rev. 4" | A suggestion |
| The same contract clause has a later date | Two texts of DFARS 252.204-7021 | A suggestion |
| It is a draft, or about one, and the final version is there | A public draft beside the published standard | A suggestion |
| The file name says so | `policy_v1.pdf` beside `policy_v2.pdf`, or a name such as `plan_legacy.pdf` or `plan_old.pdf` | A suggestion |
| An earlier text of the document was marked | The file was uploaded again with changes | A suggestion |
| Another copy of the text was marked | You marked `policy.pdf`, and `policy copy.pdf` has the same text | A suggestion |
| It is much like an article that was marked, hidden or removed | The same post at a new address, with a few changes | A suggestion |
| The same text is stored under two names | A copy with another file name | A suggestion to hide one |
| An earlier upload left passages behind | A changed file was uploaded without `replace=true` | A suggestion to remove them |
| The chat model says so | It compares each document with the ones closest to it | A suggestion, and only with a quote that is really in the text |

**Certain** means that a run may mark the document by itself, if you allow marking. Only a form that a publisher itself prints is certain, and the clean-up knows two of NIST:

- **The withdrawal notice** in front of the old edition or the draft.
- **The publication history** in the new one, or the cover of a FIPS, that says what it replaced. Both documents also need NIST's title page with the address of the publication, which NIST has printed since about 2013. A document that only quotes that address stays what its name says. You must have uploaded both under the same `creator`, and that name must be in `CLEANUP_TRUSTED`.

A sentence is never certain, whoever wrote it: "Rev. 6 supersedes Rev. 5" can also stand in a plan for a later year. Neither is anything from a website.

### What protects the documents you still need

Some outdated documents are still required: NIST withdrew SP 800-171 Rev. 2, but CMMC Level 2 is assessed against it. So a document with a note under **Still required for** stays outdated: no run hides it or asks you to, and the report names it with what requires it. SP 800-171 Rev. 2 and SP 800-171A of June 2018 get that note by themselves. Their drafts do not, and neither do your own files that are called after them, such as an old self-assessment. For anything else, write the note when you know of a rule or a contract that needs the old edition.

A run hides any other outdated document by itself only if all of this is true. If not, it asks you and says why.

- **Your questions test it, and no known answer gets lost.** The run asks your [question set](#a-question-set-of-your-own) with and without the document, and compares the passages that chat would use. A question tests a document if that document, or the one that replaced it, gives a part of the known answer. If two documents hold the same answer, only one of them is hidden by itself.
- **What replaced it is in the library,** and is current itself.
- **No other current document names this edition more than 20 times.** One that does probably still relies on it. What replaced the document is not counted. This works only for publications with a number. The list says so where it could not be checked.
- **You did not mark it by hand.** Perhaps you want it to be found, with its label.
- **Few documents change at once:** at most 10, or a tenth of a larger library.

**When you accept a suggestion to hide a document, your questions are asked once more.** Passages compete for places in an answer, so whatever was marked, hidden, brought back or uploaded since the run can change what depends on this document. If a known answer would now get lost that the card does not name, nothing is hidden. The card names it then, and you can accept it again. With 90 questions this took 6.5 seconds. Hiding a document under **All documents** is not checked.

### Undoing a step

| To undo | Do this | What happens |
|:---|:---|:---|
| A mark, or a hidden document | **Change** in the list of all documents, then choose a state | Its passages are as they were before. Nothing is embedded again |
| A removal | **Bring back** in the same list, then choose a state. If several texts of a document were removed, the list has each of them, and an earlier one comes back as current at once | The passages return from the backup with their ids and vectors. If the embedding model has changed since, the text is embedded again |

Choose **Current** for a document that still applies: it is used like any other again. Choose **Outdated** for one that people only look something up in: it is found again, behind current documents and with its label.

- Before anything is deleted, the backup is written and read back. Backups stay until you delete them.
- A removed document does not come back by accident. Blog scrapes skip a removed article, also when its text has changed since, and at any other address that shows the text you judged. Uploading a removed file again is refused until you add `restore=true`.
- A run does not hide again what you have brought back.
- Every decision is kept in `cleanup/decisions.json` with its evidence, its time, and whether a person or a rule made it. Search only holds a copy, so the decisions survive when the index is built again.

### Settings

Set these in `.env`, then run `docker compose up -d neuralforge`. With the defaults, a run only makes suggestions.

| Setting | Default | Meaning |
|:---|:---|:---|
| `CLEANUP_DAY` | `sun` | Day of the weekly run, at 03:00 server time (UTC in the containers). `off` for no weekly run. If the server is off at that time, the run is skipped |
| `CLEANUP_AUTO` | empty | Steps that a run may take on its own: `mark`, or `mark,hide` |
| `CLEANUP_TRUSTED` | empty | Publishers whose own records count as [certain](#what-a-run-looks-for), as you type them in `creator`, separated by commas: `NIST`. A name that contains a comma cannot be given |
| `CLEANUP_QUESTIONS` | empty | [Question sets](#a-question-set-of-your-own) for the check before hiding, separated by commas. Without one, hiding always asks you |
| `CLEANUP_WAIT_DAYS` | `30` | Days that a document stays hidden before its removal is offered |
| `CLEANUP_MODEL_CHECKS` | `200` | The most pairs of documents that one run gives to the chat model. `0` leaves the model out |

**Trust a publisher only if nothing but its own files is stored under that name.** Never trust `upload`: every file that is uploaded without a `creator` gets that name.

Start with the defaults. After a few runs without a wrong suggestion, allow `mark`, then `mark,hide`. With `hide`, a run also hides documents whose mark you accepted from the list, if nothing above speaks against it.

### A question set of your own

The check before hiding needs questions whose answers you know. They go in a text file, one line for each:

```json
{"id": "badge-loss", "question": "How soon must a lost badge be reported?", "expected_facts": ["24 hours | one day"], "expected_sources": ["access-policy-2025.pdf"]}
```

| Field | What to write |
|:---|:---|
| `id` | A different name for each question |
| `question` | What somebody would ask |
| `expected_facts` | What the passages must contain. `\|`, with a space on each side, separates wordings that are equally good |
| `expected_sources` | The files that answer it, as the dashboard names them. One of them is enough |

Write at least one question for every document that matters. Name the files too: a short fact such as "24 hours" can also stand in some other document, and then nobody would notice that the answer is gone.

With Docker, copy the file into the data folder first, then name it in `.env`:

```bash
docker compose cp questions.jsonl neuralforge:/app/data/questions.jsonl
echo 'CLEANUP_QUESTIONS=data/questions.jsonl' >> .env
docker compose up -d neuralforge
```

If the file is missing or a line in it is wrong, the API does not start, and its log says what is wrong.

### Files it keeps

They are in `cleanup` in the data folder. With Docker that is `/app/data/cleanup` in the container, on the volume `forge-data`.

| File | What it holds |
|:---|:---|
| `decisions.json` | Every decision. Keep a copy of it with your other backups |
| `approval_list.json` | The suggestions and the last ten reports. A run makes the suggestions again |
| `checked.json` | The chat model's answers, so that it is asked only once about two texts |
| `backups/` | One file for each removal. The list of all documents shows its name |

To delete a backup for good:

```bash
docker compose exec neuralforge ls data/cleanup/backups
docker compose exec neuralforge rm data/cleanup/backups/NAME
```

If a report says that the removal of a document was not finished because its backup cannot be read, it also says what became of the document:

- **What is left of it stays hidden:** a part is deleted already, and the rest waits for the backup. Put a good copy of that file back, and the next run finishes the removal. If you have none, delete the file. What is left can then be decided about again, and that holds for the whole document. Only if it was stored before NeuralForge had the clean-up does the whole one still count as removed, until you upload it with `restore=true`.
- **It is hidden now:** nothing waits for the backup. When the document has been hidden for 30 days, a run asks you about removing it again.
- **Neither of the two:** what is left are passages of an earlier upload. They are still there, and the list asks about them again.

Nothing is deleted on an old approval once something else was decided about a document. If you upload it again and say how it counts before such a removal is finished, the list asks about what is left of the old text.

### Limits

- **It does not erase personal data,** because the backup keeps the text. Use [`DELETE /api/ingest/documents`](docs/INGESTION_GUIDE.md#removing-a-document) for that, and [delete the backup](#files-it-keeps) too.
- **A hidden document is really gone from answers,** also for a question that names it. If people still ask about one, bring it back as **Outdated**. It then stays, with its label, until you decide otherwise.
- **An article is one address.** If you mark, hide or remove it, that holds there, also when its text changes. If you keep it, you can be asked again once its text has changed. A marked, hidden or removed article stays so at another address of the same publisher too, if it has the very text you judged and the library does not have it there yet. After that, small changes at that address do not bring it back. Anything else is stored as current, and the next run asks about it if the two texts are at least half the same.
- **An address can show another article by now.** If you answer then, that holds for the address, and what you decided about the earlier article stays as it was, for when it is back. If you mark, hide or remove the new one, it can still be found at its other addresses, and the next run asks about it there.
- **The rules read English,** and the numbers of NIST, FIPS, DoD, FAR and DFARS publications.
- **"You" is anyone with the access key.** There are no user accounts. The MCP server has no tool for answering suggestions, so an AI client that is connected that way cannot approve anything.
- **Only uploads and blog articles take part.** Conversations stay as they are.

The results on a real library are in the [evaluation](docs/EVALUATION.md#data-clean-up-2026-12-26), and the full design is in the [specification](docs/DATA_CLEANUP_SPEC.md).

---

## Discover Relationships

NeuralForge builds a graph of your experts. Uploading content creates the expert node. Relationships come from the discovery job (every 6 hours) or from edges you add through the graph API or MCP.

Discovery compares stored passages of a sample of expert pairs and takes the closest two for each. If they are similar enough to be about the same thing, the model labels the pair as agreeing, disagreeing or extending, and that becomes an edge.

### Contradiction Detection

```bash
python examples/find_contradictions.py --topic "quantization"
```

When Expert A says four-bit quantization is good enough for production and Expert B says it is not, discovery records a `contradicts` edge with the model's one-line summary of the disagreement.

### Expert Communities

```bash
python examples/expert_communities.py
```

Louvain community detection groups the nodes that the graph's edges connect.

### Influence Ranking

```bash
python examples/influence_ranking.py --topic "transformer architectures"
```

Ranks experts who are linked to matching concept nodes, weighted by PageRank. Those links are not created automatically yet, so this returns nothing until you add them.

---

## Graph Algorithms

With RAPIDS cuGraph and a GPU it can use, PageRank and community detection run on the GPU; otherwise on networkx. BFS traversal, shortest path and temporal filtering run in Python over the stored edges, on the CPU. `scripts/gpu_check.py` compares the cuGraph results with networkx; they matched on a DGX Spark.

| Algorithm | What It Does | Use Case |
|:---|:---|:---|
| **PageRank** | Scores node importance by link structure | Expert authority ranking |
| **Louvain** | Detects communities in the graph | Expert clustering by domain |
| **BFS Traversal** | Walks the graph from any node | "Show me everything connected to LoRA" |
| **Shortest Path** | Finds the connection between two nodes | "How is Expert A related to Concept B?" |
| **Temporal Filtering** | Valid-from/to on every edge | "Leave expired relationships out of answers" |

---

## Safety and Governance

Requests to `/v1/chat/completions` pass through NeMo Guardrails:

- **PII masking** of user, assistant and tool messages, tool-call arguments included, before the model sees them (the same patterns as at ingestion).
- **Input check:** the model judges whether the message tries to override its instructions or asks for serious harm. Set `GUARDRAILS_TOPIC` to also refuse off-topic questions.
- **Attribution check:** if the answer credits someone the graph does not contain, in a form such as "According to X" or "X Y argues", a caution is appended.

Retrieved passages below `RETRIEVAL_MIN_SCORE` are not given to the model. A rail that cannot run fails the request with `503`. The other endpoints are not covered by the rails, and the `X-NeuralForge-Bypass` header skips them. See the [Guardrails Guide](docs/GUARDRAILS_GUIDE.md).

Ingested content is scrubbed of the same PII patterns before it is stored.

---

## Benchmarks

`forge/eval/golden.py` scores retrieval and answers against 60 questions with known answers about public compliance documents, and 30 more that were kept back from tuning. The results are in [Evaluation](docs/EVALUATION.md). They come from a few runs on one machine. The times, sizes and memory figures given for the DGX Spark are single observations from that machine, not benchmarks.

---

## Status and Known Limitations

- **NIM tested on one machine:** the default NIM, `llama-3.1-8b-instruct:2.2.0`, has run on a DGX Spark with `NIM_KVCACHE_PERCENT=0.30`. The smoke test passed and questions about ingested documents were answered. Not tried: x86 hosts and discrete GPUs, the default memory setting, other NIM models, a first start that downloads the model during `docker compose up`, and the discovery job. On the same Spark, cuGraph's PageRank and community results matched networkx on an example graph.
- **Off-topic questions:** on the one tried, the default 8B model said the context did not cover it and then answered from general knowledge. `GUARDRAILS_TOPIC` is meant to refuse such questions; it has not been tried with this model.
- **Answer quality needs tuning:** on the 60-question [evaluation set](docs/EVALUATION.md), 37 and 39 answers were fully correct and 9 were wrong in two runs. The simplest setup, the 20 nearest passages and one prompt, got 32 and 33 correct, so the platform's own ranking and layers add only a little. Questions that name a control number were the weak spot. Looking the number up raised the correct answers from 4 and 5 to 27 and 29, on 30 such questions. A superseded document can still win over a current one until it is marked as [outdated](#data-clean-up).
- **Data clean-up is new:** it has been tried on copies of one library, 76 documents that are nearly all public US government publications. The rules read NIST SP, FIPS and DoD numbers, FAR and DFARS clauses, and versions in file names. Other documents depend on the chat model's suggestions and on you. It has not been run on the DGX Spark.
- **Documents can try to steer answers:** retrieved text is marked as quoted and the model is told not to follow it. That stops most planted instructions, [not all](docs/EVALUATION.md#instructions-planted-in-documents).
- **No reranking:** results are ordered by embedding similarity and keyword match, with no reranker model.
- **Topic rankings need links:** ingestion does not create concept nodes or expert-to-concept edges.
- **Sources:** there is no YouTube, arXiv or media transcription ingestion.
- **Guardrails depend on the model:** the input check needs a model that answers with one word. It judges only the latest user message.
- **Single process:** the graph store and scheduler live in memory, so run one API worker.
- **Access control is one shared key,** with no users or roles.

This is working software by a single author. It is not production-ready and not a turnkey product. Issues and PRs welcome.

## Project Structure

```
neuralforge/
  forge/
    api/              # FastAPI application + middleware
    core/             # NIM client, Triton client, Qdrant client, embeddings
    graph/            # cuGraph engine, Parquet store, auto-discovery
    guardrails/       # NeMo Guardrails config + custom actions
    ingest/           # Blog scraper, document loader, chunker, PII scrubber
    cleanup/          # Data clean-up: rules, approval list, decisions, backups
    layers/           # Layered context engine + passage compression
    workers/          # Background jobs (discovery, scraping, weekly clean-up)
    mcp/              # Model Context Protocol integration
  triton/models/      # Triton model repository (embedding)
  examples/           # Example scripts for the running API
  scripts/            # Model download, GPU and smoke checks
    demo/             # Records the demo under docs/demo/
  tests/              # Test suite (pytest)
  docs/               # Architecture, guides, NVIDIA stack docs
```

---

## Documentation

| Guide | Description |
|:---|:---|
| [Architecture](docs/ARCHITECTURE.md) | Deep dive on system design and data flow |
| [Quickstart](docs/QUICKSTART.md) | Deployment on an NVIDIA GPU |
| [Setup Without a GPU](docs/SETUP_WITHOUT_GPU.md) | Development and testing on a laptop |
| [API Contract](docs/CURRENT_API_CONTRACT.md) | Routes, access control, error responses |
| [Evaluation](docs/EVALUATION.md) | The question set, how to run it, and the results so far |
| [Ingestion Guide](docs/INGESTION_GUIDE.md) | How to feed your data into NeuralForge |
| [Data Clean-up](docs/DATA_CLEANUP_SPEC.md) | The three stages in full: rules, guards, files, and how to build it into another platform |
| [NVIDIA Stack](docs/NVIDIA_STACK.md) | Why each NVIDIA technology was chosen |
| [Graph Algorithms](docs/GRAPH_ALGORITHMS.md) | cuGraph operations explained |
| [Guardrails Guide](docs/GUARDRAILS_GUIDE.md) | Configuring NeMo Guardrails |

---

## Requirements

- NVIDIA GPU with 24 GB or more of memory for the default NIM, per NVIDIA's [catalog page](https://catalog.ngc.nvidia.com/orgs/nim/teams/meta/containers/llama-3.1-8b-instruct)
- NVIDIA driver 580 or later (same page)
- Docker with Compose and the NVIDIA Container Toolkit
- About 60 GB of disk for images and models (70 GB free recommended)
- Python 3 with `venv`, for the one-time model download

The GPU run used a DGX Spark with driver 595.84, Docker 29.1.3, Compose 5.0.1 and Container Toolkit 1.18.2.

---

## Built by Nathan Maine

NVIDIA Inception Member. Building tools that put GPU-accelerated AI in the hands of individual researchers and small teams.

- GitHub: [NathanMaine](https://github.com/NathanMaine)
- HuggingFace: [Nathan-Maine](https://huggingface.co/Nathan-Maine)
- LinkedIn: [Nathan Maine](https://www.linkedin.com/in/nathanmaine/)

---

## License

Apache 2.0. See [LICENSE](LICENSE).
