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

> **Status: active development / reference architecture (not a turnkey deploy yet).** The architecture, GPU graph algorithms, layered retrieval engine, and a 1,041-test suite are built, but NeuralForge does **not yet run cleanly end-to-end from a fresh clone.** Known gaps in the current quickstart: some examples reference a prior `/api/v1/*` contract being migrated, and Triton cannot serve embeddings yet (no model artifacts, and the shipped model configs expect token IDs while the client sends raw text). Treat this as a serious work-in-progress reference, not a finished product. See [Status and Known Limitations](#status-and-known-limitations) for specifics.

## What Makes This Different

Most knowledge platforms choose between cloud convenience and data control. NeuralForge refuses that trade-off.

| Capability | LangChain + OpenAI | Cloud RAG (Pinecone) | **NeuralForge** |
|:---|:---:|:---:|:---:|
| Data stays on your hardware | | | **Yes** |
| GPU-accelerated graph algorithms | | | **cuGraph (Louvain, PageRank)** |
| Expert contradiction detection | | | **Automatic** |
| Hallucination guardrails | Partial | | **NeMo Guardrails** |
| Temporal knowledge tracking | | | **Valid-from/to on every edge** |
| Multi-source ingestion (blogs, YouTube, arXiv, docs) | Plugin | Plugin | **Built-in** |
| Single-command deployment | | | **`docker compose up`** |
| PII scrubbing before storage | | | **Built-in** |

---

## Architecture

```
                         NeuralForge Stack
    ┌──────────────────────────────────────────────────────┐
    │                                                      │
    │   ┌──────────────┐     ┌──────────────────────────┐  │
    │   │  NeuralForge  │────▶│  NIM (TensorRT-LLM)      │  │
    │   │  API :8090    │     │  Llama 3.1 8B    :8000   │  │
    │   │               │     └──────────────────────────┘  │
    │   │  FastAPI       │                                  │
    │   │  cuGraph       │     ┌──────────────────────────┐  │
    │   │  NeMo Rails    │────▶│  Triton Inference Server  │  │
    │   │  Layered CTX   │     │  Embed + Rerank  :8001   │  │
    │   │               │     └──────────────────────────┘  │
    │   │               │                                  │
    │   │               │     ┌──────────────────────────┐  │
    │   │               │────▶│  Qdrant                   │  │
    │   │               │     │  Vector DB       :6333   │  │
    │   └──────────────┘     └──────────────────────────┘  │
    │                                                      │
    │                     ┌────────────────┐                │
    │                     │  NVIDIA GPU(s)  │                │
    │                     │  CUDA 12.5      │                │
    │                     └────────────────┘                │
    └──────────────────────────────────────────────────────┘
```

**Four containers, one GPU, zero cloud dependencies.**

| Container | Role | NVIDIA Tech | Port |
|:---|:---|:---|:---|
| `neuralforge-api` | Knowledge platform API | RAPIDS cuGraph, NeMo Guardrails | 8090 |
| `neuralforge-nim` | LLM inference (TensorRT-LLM optimized) | NIM, TensorRT-LLM | 8000 |
| `neuralforge-triton` | Embedding + reranking | Triton Inference Server | 8001 |
| `neuralforge-qdrant` | Vector storage | -- | 6333 |

---

## Deploy in One Command

```bash
# 1. Clone
git clone https://github.com/NathanMaine/neuralforge.git
cd neuralforge

# 2. Configure
cp .env.example .env
# Edit .env and add your NGC_API_KEY

# 3. Preflight check
bash check_env.sh

# 4. Launch
docker compose up -d
```

This is the intended deployment. Note: a fresh clone currently has setup gaps (Triton model artifacts and request format, and some examples referencing a prior API contract). See Status and Known Limitations below before expecting a clean first run.

---

## Ingest Your First Expert

```python
import httpx

# Add Tim Dettmers' blog as a knowledge source (current contract: POST /api/ingest/blog)
resp = httpx.post("http://localhost:8090/api/ingest/blog", json={
    "url": "https://timdettmers.com",
    "name": "Tim Dettmers",
    "creator": "Tim Dettmers",
    "strategy": "auto",
    "max_articles": 50,
})
print(resp.json())
```

Or use the CLI examples:

```bash
# YouTube channel
python examples/ingest_youtube.py --channel "3Blue1Brown" --name "Grant Sanderson"

# arXiv papers
python examples/ingest_arxiv.py --author "Yann LeCun" --max-papers 20

# Local documents
python examples/ingest_documents.py --folder ./papers --expert "Research Team"
```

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

Every response flows through 4 context layers:

| Layer | Source | Purpose |
|:---|:---|:---|
| 0 | System identity | Expert persona + attribution rules |
| 1 | cuGraph | PageRank rankings + contradiction warnings |
| 2 | Qdrant + Triton | AAAK-compressed vector search chunks |
| 3 | Deep search | Full uncompressed high-relevance passages |

---

## Discover Relationships

NeuralForge doesn't just store knowledge -- it discovers structure.

### Contradiction Detection

```bash
# Where do your experts disagree?
python examples/find_contradictions.py --topic "quantization"
```

When Expert A says "4-bit quantization preserves 99% of performance" and Expert B says "anything below 8-bit significantly degrades reasoning" -- NeuralForge surfaces that disagreement, with citations to both sources.

### Expert Communities

```bash
# Who clusters together?
python examples/expert_communities.py
```

Louvain community detection (GPU-accelerated via cuGraph) finds natural clusters: researchers who cite each other, authors covering the same topics, institutions with shared methodologies.

### Influence Ranking

```bash
# Who carries the most weight on a topic?
python examples/influence_ranking.py --topic "transformer architectures"
```

PageRank computed across the knowledge graph, weighted by topic-specific edge density. Not popularity -- structural authority.

---

## GPU Graph Algorithms

NeuralForge runs graph algorithms directly on the GPU via RAPIDS cuGraph, with automatic networkx fallback for CPU-only environments.

| Algorithm | What It Does | Use Case |
|:---|:---|:---|
| **PageRank** | Scores node importance by link structure | Expert authority ranking |
| **Louvain** | Detects communities in the graph | Expert clustering by domain |
| **BFS Traversal** | Walks the graph from any node | "Show me everything connected to LoRA" |
| **Shortest Path** | Finds the connection between two nodes | "How is Expert A related to Concept B?" |
| **Temporal Filtering** | Valid-from/to on every edge | "What was the consensus in 2023?" |

---

## Safety and Governance

Every query passes through NeMo Guardrails -- three rail types protecting the pipeline:

### Input Rails
- **PII Scrubbing** -- personal information is stripped before it enters the system
- **Jailbreak Detection** -- prompt injection attempts are caught and blocked
- **Topic Relevance** -- off-topic queries are redirected

### Output Rails
- **Hallucination Check** -- expert citations are verified against the knowledge graph
- **Attribution Verification** -- every named expert must exist as a graph node
- **Provenance Tracking** -- source metadata is appended to every response

### Retrieval Rails
- **Relevance Filtering** -- retrieved chunks are validated for query relevance before reaching the LLM

---

## Benchmarks

A reproducible benchmark harness lives in `benchmarks/` and measures ingestion (blog with 50 articles), search p95 (single query with graph context), and GPU PageRank over a 10K-node graph, writing results to `benchmarks/results/`. Measured numbers are in progress and will be published here rather than estimated; target hardware is the DGX Spark (GB10, 128GB) and RTX 4090 (24GB).

---

## Status and Known Limitations

NeuralForge is in active development. The architecture, GPU graph algorithms, layered retrieval, NeMo Guardrails integration, and a **1,041-test suite (38 modules, all passing locally)** are in place; several operational edges are still being hardened, tracked against [docs/CURRENT_API_CONTRACT.md](docs/CURRENT_API_CONTRACT.md):

- **API contract:** the current API is served under `/api/*` and `/v1/*`. Some example scripts and older snippets reference a prior `/api/v1/*` contract and are being migrated; the contract doc lists current routes and a migration map.
- **Qdrant:** the collection is created on first ingest. Until then `/health` reports Qdrant as `red`.
- **Triton:** embedding and reranking require model artifacts that are not shipped, and the client sends raw text while the model configs declare token-ID inputs. Until this is resolved, ingestion returns `502` on a real deployment.
- **/health:** top-level status can report healthy while a dependency (for example Qdrant) is degraded; health semantics are being tightened.
- **Guardrails:** NeMo Guardrails are optional at runtime; when disabled, `/health` reflects it.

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
  triton/models/      # Triton model configs (embedding, reranker)
  examples/           # 8 standalone quickstart scripts
  tests/              # 1,041 passing tests across 38 modules
  benchmarks/         # Performance measurement harness
  docs/               # Architecture, guides, NVIDIA stack docs
```

---

## Documentation

| Guide | Description |
|:---|:---|
| [Architecture](docs/ARCHITECTURE.md) | Deep dive on system design and data flow |
| [Quickstart](docs/QUICKSTART.md) | 5-minute deployment guide |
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
