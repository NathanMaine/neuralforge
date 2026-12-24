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

<p align="center">
  <img src="https://img.shields.io/badge/NVIDIA-NIM-76B900?style=for-the-badge&logo=nvidia" alt="NIM">
  <img src="https://img.shields.io/badge/NVIDIA-TensorRT--LLM-76B900?style=for-the-badge&logo=nvidia" alt="TensorRT-LLM">
  <img src="https://img.shields.io/badge/NVIDIA-Triton-76B900?style=for-the-badge&logo=nvidia" alt="Triton">
  <img src="https://img.shields.io/badge/NVIDIA-NeMo_Guardrails-76B900?style=for-the-badge&logo=nvidia" alt="NeMo Guardrails">
  <img src="https://img.shields.io/badge/NVIDIA-RAPIDS_cuGraph-76B900?style=for-the-badge&logo=nvidia" alt="RAPIDS cuGraph">
  <img src="https://img.shields.io/badge/NVIDIA-CUDA-76B900?style=for-the-badge&logo=nvidia" alt="CUDA">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-blue?style=flat-square" alt="Python 3.12">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue?style=flat-square" alt="License">
  <img src="https://img.shields.io/badge/status-active_development-green?style=flat-square" alt="Status">
</p>

---

<p align="center">
  <a href="docs/demo/videos/neuralforge-walkthrough.mp4"><img src="docs/demo/gifs/01-hero-walkthrough.gif" alt="NeuralForge end-to-end demo: upload, search, ask, refusals and graph" width="100%"></a>
</p>

<p align="center"><em>Upload documents, search them, ask a local model, and see what gets refused. Recorded against a throwaway local stack with fictional data.
<a href="docs/demo/videos/neuralforge-walkthrough.mp4">Watch the video (MP4)</a>.</em></p>

> **Status: active development / reference architecture.** Ingestion, retrieval, chat, guardrails and expert discovery have been run end to end on a laptop with a CPU-only Triton and Ollama standing in for NIM ([setup](docs/SETUP_WITHOUT_GPU.md)). Ingestion, retrieval, chat and guardrails have also been run on an NVIDIA DGX Spark, with Triton on the GPU, cuGraph installed, and a model server already on that machine standing in for NIM. The NIM container has **not** been run yet. See [Status and Known Limitations](#status-and-known-limitations).

## What It Does

NeuralForge stores your documents and blogs as passages attributed to the creator you name, finds the right ones for a question, and has a model on your own hardware answer from them.

| Capability | How it works |
|:---|:---|
| Your data stays on your hardware | With `NIM_URL` pointing at your own server, embeddings, search, the graph and the model run on your machines. Usage reporting by NeMo Guardrails and Qdrant is turned off. The app fetches web pages only when it scrapes your blogs, including pages their sitemaps and feeds link to on other hosts. |
| Attribution | Every passage carries its creator, and chat responses list the creators of the passages retrieved for the question. |
| Personal data masked before storage | Email, US phone, dashed SSN, 16-digit card and IPv4 patterns in ingested text are replaced with `[REDACTED]`. |
| Guardrails on the chat endpoint | NeMo Guardrails judges the latest user message, and adds a caution when it spots an unknown person credited in forms such as "According to X" or "X Y argues". |
| Disagreements between experts | A scheduled job samples expert pairs, compares their closest sampled passages and has the model label them. |
| Knowledge that changes over time | Every relationship has `valid_from` and `valid_to`. |

---

## What's New

| Area | Change |
|:---|:---|
| Access | The API listens on `127.0.0.1`. Serving other machines needs an API key. Cross-origin writes and blog URLs that resolve to non-public addresses are refused (DNS rebinding is not covered). Fetched pages are capped at `MAX_FETCH_MB`. |
| Ingestion | PDFs are read in a separate process with a time limit and, on Linux, a memory limit; uploads are size-limited, and failed storage is reported so a retry is safe. |
| Control catalogs | In uploaded catalogs each control such as `AC-11 DEVICE LOCK` starts a new passage (very short ones stay with a neighbour, long ones span several), and the document's name is embedded with each passage to help questions that name it. |
| Retrieval | In chat, weak matches are left out. Among the nearest passages, similarity and keyword ranking take turns, so an exact term can lift a passage that similarity ranked low. |
| Guardrails | With guardrails on, a rail that cannot run fails the request. Only the latest user message is judged, and the `X-NeuralForge-Bypass` header skips the rails. |
| Privacy | Details joined to a file name by underscores are masked too, and Qdrant no longer reports usage statistics. |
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
    jobs["Scheduler: discovery, blog scrape"]
    rails["NeMo Guardrails (chat only)"]
    core["Ingestion and retrieval"]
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
  end

  ui --> gate
  sdk --> gate
  mcp --> gate
  gate --> routes
  gate --> auditlog
  routes --> rails
  routes --> core
  routes --> graph_engine
  jobs --> core
  jobs --> graph_engine
  rails --> llm
  routes --> llm
  jobs --> llm
  core --> triton
  core --> blogs
  core --> qdrant
  core --> graph_engine
  graph_engine --> parquet
```

Every request is logged, and every route except `/health` sits behind the access check. The chat route is the only one behind the guardrails. The scheduler runs inside the API process, so run one worker.

**Four containers, one GPU.**

| Container | Role | NVIDIA Tech | Port |
|:---|:---|:---|:---|
| `neuralforge-api` | Knowledge platform API | RAPIDS cuGraph, NeMo Guardrails | 8090 |
| `neuralforge-nim` | LLM inference (TensorRT-LLM optimized) | NIM, TensorRT-LLM | 8000 |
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
  }
```

Nodes and edges are Parquet files. Passages and their 768-dimension vectors are in Qdrant.

---

## Walkthrough

Each screen below is from the recorded run. The data is fictional and the model is a local 8B model, so its wording will differ from run to run.

### 1. A fresh install

![Dashboard with no documents](docs/demo/screenshots/01-overview-empty.png)

**In:** nothing yet. **Out:** 20 starter concept nodes, no passages, no experts. The status dot stays yellow until the first upload creates the collection.

### 2. Upload

![Three uploads and their responses](docs/demo/screenshots/02-ingest.png)

**In:** a file and the name of who wrote it. **Guarantee:** in document text, titles and file names, email addresses, US-format phone numbers, dashed SSNs, 16-digit card numbers and most IPv4 addresses are masked before anything is embedded or stored. Creator names, source URLs, the audit log, IPv6, other number formats, names and street addresses are not. **Out:** how many passages were cut, stored and failed, and what was masked.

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

---

## Deploy

```bash
# 1. Clone
git clone https://github.com/NathanMaine/neuralforge.git
cd neuralforge

# 2. Configure
cp .env.example .env
# Edit .env and add your NGC_API_KEY

# 3. Preflight check
bash check_env.sh

# 4. Log in to NVIDIA's registry (user name is the literal string $oauthtoken)
docker login nvcr.io -u '$oauthtoken'

# 5. Download the embedding model and tokenizer (about 550 MB)
pip install httpx onnx
python scripts/download_model.py

# 6. Launch
docker compose up -d
```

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
| 2 | Qdrant + Triton | AAAK-compressed vector search chunks |
| 3 | Deep search | Full uncompressed high-relevance passages |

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

- **PII masking** of user, assistant and tool messages, tool-call arguments included, before the model sees them (email, US phone, dashed SSN, 16-digit card and IPv4 patterns).
- **Input check:** the model judges whether the message tries to override its instructions or asks for serious harm. Set `GUARDRAILS_TOPIC` to also refuse off-topic questions.
- **Attribution check:** if the answer credits someone the graph does not contain, in a form such as "According to X" or "X Y argues", a caution is appended.

Retrieved passages below `RETRIEVAL_MIN_SCORE` are not given to the model. A rail that cannot run fails the request with `503`. The other endpoints are not covered by the rails, and the `X-NeuralForge-Bypass` header skips them. See the [Guardrails Guide](docs/GUARDRAILS_GUIDE.md).

Ingested content is scrubbed of the same PII patterns before it is stored.

---

## Benchmarks

No benchmark harness is included yet, and no measured results are published. Speed and memory figures elsewhere in the docs are estimates.

---

## Status and Known Limitations

- **NIM container not yet run:** on a DGX Spark the RAPIDS-based image built, the embedding model ran on the GPU in Triton, and cuGraph's PageRank and community results matched networkx on an example graph. Chat used a model server already on that machine; `nim-llm` in the compose file has not been run.
- **No reranking:** a reranker config is kept in `triton/reranker/` but nothing calls it.
- **Topic rankings need links:** ingestion does not create concept nodes or expert-to-concept edges.
- **Sources:** there is no YouTube, arXiv or media transcription ingestion.
- **Guardrails depend on the model:** the input check needs a model that answers with one word. It judges only the latest user message.
- **Single process:** the graph store and scheduler live in memory, so run one API worker.
- **Access control is one shared key,** with no users or roles.

This is a single-author reference platform, not a turnkey product. Issues and PRs welcome.

## Project Structure

```
neuralforge/
  forge/
    api/              # FastAPI application + middleware
    core/             # NIM client, Triton client, Qdrant client, embeddings
    graph/            # cuGraph engine, Parquet store, auto-discovery
    guardrails/       # NeMo Guardrails config + custom actions
    ingest/           # Blog scraper, document loader, chunker, PII scrubber
    layers/           # Layered context engine + AAAK compression
    workers/          # Background jobs (discovery, scraping)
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
| [Ingestion Guide](docs/INGESTION_GUIDE.md) | How to feed your data into NeuralForge |
| [NVIDIA Stack](docs/NVIDIA_STACK.md) | Why each NVIDIA technology was chosen |
| [Graph Algorithms](docs/GRAPH_ALGORITHMS.md) | cuGraph operations explained |
| [Guardrails Guide](docs/GUARDRAILS_GUIDE.md) | Configuring NeMo Guardrails |

---

## Requirements

- NVIDIA GPU with 16GB+ VRAM (24GB+ recommended)
- NVIDIA Driver 535+, CUDA 12.5+
- Docker with NVIDIA Container Toolkit
- NGC API key ([get one here](https://org.ngc.nvidia.com/setup))
- 50GB+ free disk space (NIM model cache)

---

## Built by Nathan Maine

NVIDIA Inception Member. Building tools that put GPU-accelerated AI in the hands of individual researchers and small teams.

- GitHub: [NathanMaine](https://github.com/NathanMaine)
- HuggingFace: [Nathan-Maine](https://huggingface.co/Nathan-Maine)
- LinkedIn: [Nathan Maine](https://www.linkedin.com/in/nathanmaine/)

---

## License

Apache 2.0. See [LICENSE](LICENSE).
