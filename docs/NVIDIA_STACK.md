# NeuralForge NVIDIA Stack

Why each NVIDIA technology was chosen and what role it plays.

---

## Stack Overview

| Technology | Role in NeuralForge | Why This One |
|:---|:---|:---|
| **NIM** | LLM inference (chat, classification, JSON generation) | Production-grade serving with TensorRT-LLM optimization. One container, one API. |
| **TensorRT-LLM** | LLM optimization (inside NIM) | Automatic quantization, KV cache optimization. |
| **Triton Inference Server** | Embeddings | Dynamic batching, GPU execution. |
| **NeMo Guardrails** | Input and output safety rails | Programmable guardrails with Colang. PII mask, input check, attribution check. |
| **RAPIDS cuGraph** | GPU-accelerated graph algorithms | PageRank on GPU. |
| **CUDA** | Foundation runtime | The API image is built on the RAPIDS base image with CUDA 12.5. |

---

## NIM (NVIDIA Inference Microservice)

### What It Does

NIM packages a production-ready LLM behind an OpenAI-compatible API. NeuralForge uses it for:

- **Chat completion** -- answering user queries with context
- **JSON classification** -- classifying expert relationships during discovery
- **Streaming** -- token by token when guardrails are off. With guardrails on (the default), the answer is checked first and sent as one chunk

### Configuration

```yaml
# docker-compose.yml
nim-llm:
  image: ${NIM_IMAGE:-nvcr.io/nim/meta/llama-3.1-8b-instruct:latest}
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
| ONNX Runtime CUDA provider | GPU inference for embeddings. TensorRT is left off: it builds an engine for every new input length. The embedding model runs on GPU 0 only and hands its memory back after each request |
| Model versioning | Numbered version directories; restart Triton to load a changed model |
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

```mermaid
flowchart LR
  query["User query"] --> rails_in["Input rails"]
  rails_in --> work["Retrieval and generation"]
  work --> rails_out["Output rails"]
  rails_out --> response["Response"]
```

### Rails Configured

| Rail | Stage | Purpose |
|:---|:---|:---|
| `mask pii input` | Input | Masks personal data in user, assistant and tool messages |
| `self check input` | Input | The model judges instruction overrides and, optionally, topic |
| `check attribution` | Output | Cautions about credited experts the graph does not contain |

Details, configuration and limits are in the [Guardrails Guide](GUARDRAILS_GUIDE.md).

---

## RAPIDS cuGraph

### What It Does

cuGraph runs graph algorithms directly on the GPU.

### Algorithms Used

| Algorithm | NeuralForge Use |
|:---|:---|
| **PageRank** | Expert authority scoring -- who is most influential on a topic |
| **Louvain** | Community detection -- find natural expert clusters |

Graph traversal (BFS, "explore connections from any node") and shortest path do not use
cuGraph: they walk the stored edges in Python, on the CPU. On a DGX Spark, cuGraph's PageRank
and community results matched networkx on an unweighted example graph (`scripts/gpu_check.py`).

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
- **In-memory:** pandas DataFrames. With cuGraph, the edges are also copied into a cuDF DataFrame to build the GPU graph
- **Reload:** Configurable interval (default 300s) or force-reload on mutation

---

## CUDA

### Version

NeuralForge targets CUDA 12.5 via the RAPIDS base image:

```dockerfile
FROM nvcr.io/nvidia/rapidsai/base:24.12-cuda12.5-py3.12
```

### GPU Memory Management

NIM, Triton and cuGraph share the GPU. On a DGX Spark the embedding model in Triton used about
0.9 to 1.5 GB of GPU memory while loading documents; NIM and cuGraph have not been measured.
For GPUs with less VRAM, reduce NIM model size or run the embedding model on CPU.
