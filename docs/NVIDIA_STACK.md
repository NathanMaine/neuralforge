# NeuralForge NVIDIA Stack

Why each NVIDIA technology was chosen and what role it plays.

---

## Stack Overview

| Technology | Role in NeuralForge | Why This One |
|:---|:---|:---|
| **NIM** | LLM inference (chat, classification, JSON generation) | Production-grade serving with TensorRT-LLM optimization. One container, one API. |
| **TensorRT-LLM** | LLM optimization (inside NIM) | 2-4x throughput over vanilla inference. Automatic quantization, KV cache optimization. |
| **Triton Inference Server** | Embeddings | Dynamic batching, GPU execution, model hot-swap. |
| **NeMo Guardrails** | Input and output safety rails | Programmable guardrails with Colang. PII mask, input check, attribution check. |
| **RAPIDS cuGraph** | GPU-accelerated graph algorithms | PageRank, Louvain, BFS on GPU. 10-100x faster than networkx on large graphs. |
| **CUDA** | Foundation runtime | Everything runs on CUDA 12.5. Unified memory model across all components. |

---

## NIM (NVIDIA Inference Microservice)

### What It Does

NIM packages a production-ready LLM behind an OpenAI-compatible API. NeuralForge uses it for:

- **Chat completion** -- answering user queries with context
- **JSON classification** -- classifying expert relationships during discovery
- **Streaming** -- real-time token streaming for interactive use

### Configuration

```yaml
# docker-compose.yml
nim-llm:
  image: nvcr.io/nim/meta/llama-3.1-8b-instruct:latest
  environment:
    NGC_API_KEY: ${NGC_API_KEY}
```

### Why NIM Over Alternatives

| Alternative | Why NIM Wins |
|:---|:---|
| vLLM | NIM includes TensorRT-LLM optimizations out of the box |
| Ollama | NIM provides production health checks, metrics, multi-GPU support |
| Raw TensorRT-LLM | NIM handles model download, caching, and API serving |

### Swapping Models

Set both values in `.env`, then run `docker compose up -d`:

```
NIM_IMAGE=nvcr.io/nim/meta/llama-3.1-70b-instruct:latest
NIM_MODEL=meta/llama-3.1-70b-instruct
```

`NIM_IMAGE` is the container to run. `NIM_MODEL` is the name the app asks it for,
and must be one that `curl http://localhost:8000/v1/models` lists. If `NIM_MODEL`
in an older `.env` still holds an image, the API refuses to start until you move it.

Available NIM models: [NGC Catalog](https://catalog.ngc.nvidia.com/models?filters=nim)

---

## TensorRT-LLM

### What It Does

TensorRT-LLM runs inside the NIM container and provides:

- **FP16/INT8/INT4 quantization** -- automatically selected based on GPU
- **KV cache optimization** -- paged attention for efficient memory use
- **Continuous batching** -- handles multiple concurrent requests efficiently
- **Speculative decoding** -- reduced latency for supported models

### You Don't Configure It

TensorRT-LLM is abstracted by NIM. The optimizations are automatic based on your GPU architecture (Ampere, Ada Lovelace, Hopper, Blackwell).

---

## Triton Inference Server

### What It Does

Triton serves one model for NeuralForge: **nomic-embed-text v1.5**, which turns text into 768-dimension vectors. The API tokenizes the text and sends token IDs.

### Configuration

```
triton/models/
  embedding/
    config.pbtxt     # Model configuration
    tokenizer.json   # Installed by scripts/download_model.py
    1/
      model.onnx     # Installed by scripts/download_model.py
```

Triton exits at startup if a directory under `triton/models/` has no model. A reranker config is kept in `triton/reranker/`; NeuralForge does not call a reranker yet.

### Key Features Used

| Feature | How NeuralForge Uses It |
|:---|:---|
| Dynamic batching | Batches embedding requests (up to 64) for GPU efficiency |
| TensorRT acceleration | FP16 inference for embeddings (configured, not yet tested on hardware) |
| Model versioning | Hot-swap models without container restart |
| Health/metrics | Prometheus metrics on port 8003 |

### Installing the Model

```bash
pip install httpx onnx
python scripts/download_model.py
```

The script downloads a pinned revision, checks its SHA-256, and adds mean pooling and normalization to the ONNX graph.

---

## NeMo Guardrails

### What It Does

NeMo Guardrails provides programmable safety rails at three points in the pipeline:

```
User Query ──> [Input Rails] ──> Retrieval and generation ──> [Output Rails] ──> Response
```

### Rails Configured

| Rail | Stage | Purpose |
|:---|:---|:---|
| `mask pii input` | Input | Masks personal data in the latest user message |
| `self check input` | Input | The model judges instruction overrides and, optionally, topic |
| `check attribution` | Output | Cautions about credited experts the graph does not contain |

Details, configuration and limits are in the [Guardrails Guide](GUARDRAILS_GUIDE.md).

---

## RAPIDS cuGraph

### What It Does

cuGraph runs graph algorithms directly on the GPU, providing 10-100x speedup over CPU-based alternatives for large graphs.

### Algorithms Used

| Algorithm | NeuralForge Use |
|:---|:---|
| **PageRank** | Expert authority scoring -- who is most influential on a topic |
| **Louvain** | Community detection -- find natural expert clusters |
| **BFS** | Graph traversal -- explore connections from any node |
| **Shortest Path** | Find how two nodes are connected |

### Fallback

When cuGraph is not available (no GPU, testing, development), NeuralForge falls back to networkx. The API is identical; only the execution backend changes.

```python
try:
    import cudf
    import cugraph
    HAS_CUGRAPH = True
except ImportError:
    import networkx as nx
    HAS_CUGRAPH = False
```

### Graph Data Model

- **Storage:** Apache Parquet (portable, compressed, schema-preserving)
- **In-memory:** cudf DataFrames (GPU) or pandas DataFrames (CPU)
- **Reload:** Configurable interval (default 300s) or force-reload on mutation

---

## CUDA

### Version

NeuralForge targets CUDA 12.5 via the RAPIDS base image:

```dockerfile
FROM nvcr.io/nvidia/rapidsai/base:24.12-cuda12.5-py3.12
```

### GPU Memory Management

| Component | Typical VRAM | Notes |
|:---|:---|:---|
| NIM (Llama 3.1 8B) | ~15GB | Varies by quantization |
| Triton (embedding) | ~1GB | nomic-embed-text v1.5 |
| cuGraph | <1GB | Scales with graph size |
| **Total** | **~17GB** | Estimate, not measured |

For GPUs with less VRAM, reduce NIM model size or run the embedding model on CPU.
