# NeuralForge Architecture

Deep dive on system design, data flow, and component interactions.

---

## Design Principles

1. **Data sovereignty** -- your knowledge never leaves your hardware
2. **GPU-first** -- inference, embeddings and PageRank are built to run on GPU; graph traversal runs on CPU
3. **Layered context** -- budget-aware retrieval assembles multi-layer context windows
4. **Temporal graphs** -- every edge has valid-from/to timestamps for knowledge evolution tracking
5. **Graceful degradation** -- cuGraph falls back to networkx, guardrails can be turned off

---

## System Overview

```mermaid
flowchart TD
  chat["Chat request"] --> rails_in["Input rails: mask personal data, judge the message"]
  chat -. "X-NeuralForge-Bypass" .-> direct["Model server: no rails, no retrieval"]
  rails_in -- "blocked" --> refused["403"]
  rails_in -- "cannot run" --> unavailable["503"]
  rails_in -- "allowed" --> l0
  subgraph layers["Layered context"]
    l0["Layer 0: identity and rules"]
    l1["Layer 1: graph lines, when the question text matches a node or topic"]
    l2["Layer 2: compressed passages from vector search"]
    l3["Layer 3: uncompressed passages, search only"]
    l0 --> l1 --> l2
    l2 -.-> l3
  end
  l2 --> model["Model server generates the answer"]
  search["GET /api/search: returns the layers, calls no model"] -.-> l0
  model --> rails_out["Output rail: attribution check"]
  rails_out --> answer["Answer, with provenance when something was retrieved"]
```

---

## Component Architecture

### API Layer (`forge/api/`)

FastAPI application with:
- REST endpoints for ingestion, query, graph operations, and system status
- Middleware for access control and audit logging
- Async request handling for concurrent workloads

Every request, refused ones included, is written to the audit log. The access check then decides as follows. Startup fails if `NEURALFORGE_BIND` publishes the port to the network without a key.

```mermaid
flowchart TD
  request["Request"] --> health{"Path is /health?"}
  health -- "yes" --> serve["Route handler"]
  health -- "no" --> origin{"Browser write from another origin?"}
  origin -- "yes" --> cross["403"]
  origin -- "no" --> keyed{"NEURALFORGE_API_KEY set?"}
  keyed -- "yes" --> match{"Request carries the key?"}
  match -- "yes" --> serve
  match -- "no" --> denied["401"]
  keyed -- "no" --> host{"Host name allowed?"}
  host -- "no" --> closed["403"]
  host -- "yes" --> declared{"NEURALFORGE_BIND declared?"}
  declared -- "yes" --> serve
  declared -- "no" --> local{"Caller on this machine?"}
  local -- "yes" --> serve
  local -- "no" --> closed
```

### Core Services (`forge/core/`)

| Module | Responsibility |
|:---|:---|
| `nim_client.py` | OpenAI-compatible chat, JSON classification, streaming via NIM |
| `triton_client.py` | Batch embedding with TTL cache via Triton Inference Server |
| `qdrant_client.py` | Vector search, upsert, scroll operations against Qdrant |
| `embeddings.py` | High-level embedding API with batching and caching |
| `sync.py` | Adds a creator to the graph as an expert once their passages are stored |
| `models.py` | Pydantic v2 data models (SearchResult, IngestJob, etc.) |
| `utils.py` | Shared utilities |

### Knowledge Graph (`forge/graph/`)

| Module | Responsibility |
|:---|:---|
| `engine.py` | PageRank and Louvain through cuGraph or networkx; BFS traversal and shortest path in Python on CPU |
| `store.py` | Parquet-backed graph persistence with full CRUD and temporal filtering |
| `models.py` | Graph data models (Node, Edge, NodeType, EdgeType, Contradiction) |
| `discovery.py` | Auto-discovery of expert relationships via NIM classification |
| `bootstrap.py` | Seeds an empty graph with the creators already in Qdrant and 20 starter concepts |

**Node types:** expert, concept, technique, tool, dataset, model, paper, institution

**Edge types:** 18 relationship types including `agrees_with`, `contradicts`, `supersedes`, `expert_in`, `depends_on`, `incompatible_with`, `cites`, and more.

**Edge sources:** manual and auto-discovered. The conversation miner counts relationships but does not store them.

**Edge lifetime:** an edge is current from creation. One expired with the MCP `expire_edge` tool is kept as history; one deleted through the API is removed.

```mermaid
stateDiagram-v2
  [*] --> Current: created
  Current --> History: expire_edge (MCP)
  Current --> [*]: deleted
  History --> [*]: deleted
```

### Ingestion Pipeline (`forge/ingest/`)

| Module | Responsibility |
|:---|:---|
| `blog_scraper.py` | Multi-strategy blog discovery (RSS, sitemap, link crawling) |
| `document_loader.py` | PDF, DOCX, TXT, HTML, CSV loading (PDF via pypdf) |
| `chunker.py` | Fixed-size chunking with overlap; uploaded documents also restart at control headings |
| `upserter.py` | Batch upsert to Qdrant with deduplication |
| `pii_scrubber.py` | Regex + pattern-based PII removal before storage |
| `conversation_miner.py` | Claude/ChatGPT/Slack export parsing into chunks |
| `url_guard.py` | Refuses blog URLs that resolve to private addresses |

### Retrieval Layers (`forge/layers/`)

| Module | Responsibility |
|:---|:---|
| `engine.py` | 4-layer context assembly with budget allocation |
| `compressor.py` | AAAK (Always Ask, Always Keep) fact-preserving compression |
| `ranker.py` | Token budget allocation across layers, BM25 keyword ranking |

**Budget allocation strategy:**

```
Layer 0 (Identity):    Fixed ~100 tokens
Layer 1 (Graph):       10-15% of remaining budget
Layer 2 (Compressed):  50-60% of remaining budget
Layer 3 (Deep):        Remaining budget
```

### Guardrails (`forge/guardrails/`)

| Module | Responsibility |
|:---|:---|
| `rails.py` | NeMo Guardrails wrapper with graceful fallback |
| `actions.py` | Actions the flows call (PII mask, attribution check) |
| `config/config.yml` | Rails configuration (NIM backend) |
| `config/flows.co` | Colang flow definitions for input and output rails |

### Background Workers (`forge/workers/`)

| Module | Responsibility |
|:---|:---|
| `discovery_worker.py` | Periodic expert relationship discovery (every 6h default) |
| `scrape_worker.py` | Daily blog scraping for monitored sources |
| `scheduler.py` | APScheduler-based job scheduling |

---

## Data Flow: Ingestion

```mermaid
flowchart TD
  source["Documents, blogs, chat exports"] --> load["Load or scrape"]
  load --> pii["Mask personal data"]
  pii --> cut["Cut into passages; document uploads restart at control headings"]
  cut --> embed["Embed with Triton (768 dimensions)"]
  embed --> upsert["Upsert to Qdrant; ids come from the content"]
  upsert --> stored{"Anything stored?"}
  stored -- "no" --> failed["502 for an upload: safe to retry"]
  stored -- "yes" --> expert["Add the creator as an expert node"]
  expert --> event["Publish a dashboard event (uploads and requested scrapes)"]
```

---

## Data Flow: Query

```mermaid
flowchart TD
  guard["Mask the history and judge the last message"] --> graph_ctx["Read graph lines that match the question text"]
  graph_ctx --> embed["Embed the question with Triton"]
  embed --> near["30 nearest candidates from Qdrant"]
  near --> floor["Drop passages below RETRIEVAL_MIN_SCORE"]
  floor --> rank["Take turns between similarity and BM25 order, keep 10"]
  rank --> budget["Compress; passages get about half of a 2000 token budget"]
  budget --> model["Model server answers"]
  model --> attribution["Attribution check and provenance"]
  embed -. "fails" .-> bare["No context; report retrieval_error"]
  near -. "fails" .-> bare
  bare --> model
```

---

## Storage Architecture

### Vector Store (Qdrant)

- **Collection:** `neuralforge` (configurable)
- **Vector size:** 768 dimensions (nomic-embed-text v1.5)
- **Payload fields:** text, creator, title, source, source_type, chunk_index, ingested_at
- **Persistence:** Docker volume (`qdrant-data`)

### Graph Store (Parquet)

- **Format:** Apache Parquet via pandas/pyarrow
- **Files:** `nodes.parquet`, `edges.parquet`
- **Location:** `data/graph/` (Docker volume `forge-data`)
- **In-memory:** cuGraph (GPU) or networkx (CPU fallback)

### NIM Model Cache

- **Location:** `/opt/nim/.cache` (Docker volume `nim-cache`)
- **Volume** is mounted by both the API and NIM containers
- **Size:** 15-50GB depending on model

---

## Concurrency Model

- **API:** one uvicorn worker, because the graph store and scheduler live in process memory
- **Ingestion:** Async httpx for I/O-bound scraping
- **Embedding:** Batched requests to Triton (configurable batch size)
- **Graph:** Periodic reload from Parquet store (default 300s)
- **Workers:** APScheduler with configurable intervals
