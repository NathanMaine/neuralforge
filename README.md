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

> **Status: active development / reference architecture.** Ingestion, retrieval, chat, guardrails and expert discovery have been run end to end on a laptop with a CPU-only Triton and Ollama standing in for NIM ([setup](docs/SETUP_WITHOUT_GPU.md)). Ingestion, retrieval, chat and guardrails have also been run on an NVIDIA DGX Spark, with Triton on the GPU, cuGraph installed, and a model server already on that machine standing in for NIM. The NIM container has **not** been run yet. See [Status and Known Limitations](#status-and-known-limitations).

## What Makes This Different

Most knowledge platforms choose between cloud convenience and data control. NeuralForge refuses that trade-off.

| Capability | LangChain + OpenAI | Cloud RAG (Pinecone) | **NeuralForge** |
|:---|:---:|:---:|:---:|
| Data stays on your hardware | | | **Yes** |
| GPU-accelerated graph algorithms | | | **cuGraph (Louvain, PageRank)** |
| Expert contradiction detection | | | **Automatic** |
| Guardrails on the chat endpoint | Partial | | **NeMo Guardrails** |
| Temporal knowledge tracking | | | **Valid-from/to on every edge** |
| Ingestion of blogs, documents and chat exports | Plugin | Plugin | **Built-in** |
| Deployment | | | **`docker compose up`** (after a one-time model download) |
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
    │   │  Layered CTX   │     │  Embeddings      :8001   │  │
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

**Four containers, one GPU, no cloud calls at run time.**

| Container | Role | NVIDIA Tech | Port |
|:---|:---|:---|:---|
| `neuralforge-api` | Knowledge platform API | RAPIDS cuGraph, NeMo Guardrails | 8090 |
| `neuralforge-nim` | LLM inference (TensorRT-LLM optimized) | NIM, TensorRT-LLM | 8000 |
| `neuralforge-triton` | Embeddings | Triton Inference Server | 8001 |
| `neuralforge-qdrant` | Vector storage | -- | 6333 |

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

Every response flows through 4 context layers:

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

With RAPIDS cuGraph installed, PageRank and community detection run on the GPU; without it, on networkx. BFS traversal, shortest path and temporal filtering run in Python over the stored edges, on the CPU. `scripts/gpu_check.py` compares the cuGraph results with networkx; they matched on a DGX Spark.

| Algorithm | What It Does | Use Case |
|:---|:---|:---|
| **PageRank** | Scores node importance by link structure | Expert authority ranking |
| **Louvain** | Detects communities in the graph | Expert clustering by domain |
| **BFS Traversal** | Walks the graph from any node | "Show me everything connected to LoRA" |
| **Shortest Path** | Finds the connection between two nodes | "How is Expert A related to Concept B?" |
| **Temporal Filtering** | Valid-from/to on every edge | "What was the consensus in 2023?" |

---

## Safety and Governance

Requests to `/v1/chat/completions` pass through NeMo Guardrails:

- **PII masking** of user, assistant and tool messages, tool-call arguments included, before the model sees them (email, US phone, SSN, card and IP address patterns).
- **Input check:** the model judges whether the message tries to override its instructions or asks for serious harm. Set `GUARDRAILS_TOPIC` to also refuse off-topic questions.
- **Attribution check:** if the answer credits a person the graph does not contain, a caution is appended.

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
  scripts/            # Model download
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
