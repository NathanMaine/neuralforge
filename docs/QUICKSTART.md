# NeuralForge Quickstart

From zero to a running knowledge platform.

> **Note:** this GPU path has not yet been run on hardware. The same application code has been run end to end with a CPU-only Triton and Ollama ([Setup Without a GPU](SETUP_WITHOUT_GPU.md)).

---

## Prerequisites

- NVIDIA GPU with 16GB+ VRAM
- Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- [NGC API key](https://org.ngc.nvidia.com/setup)
- Python 3 on the host, for the one-time model download

---

## Step 1: Clone and Configure

```bash
git clone https://github.com/NathanMaine/neuralforge.git
cd neuralforge

cp .env.example .env
```

Edit `.env` and set your NGC API key:

```
NGC_API_KEY=nvapi-your-key-here
```

---

## Step 2: Run Preflight Check

```bash
bash check_env.sh
```

This validates:
- NVIDIA GPU and VRAM (16GB+ required)
- Docker and Docker Compose
- NVIDIA Container Toolkit
- NGC API key
- Available disk space (50GB+ for NIM cache)
- Port availability (8090, 8000, 8001, 6333)

Fix any failures before proceeding.

---

## Step 3: Get the Images and Models

Log in to NVIDIA's registry. The user name is the literal string `$oauthtoken` and the password is your NGC API key.

```bash
docker login nvcr.io -u '$oauthtoken'
```

Download the embedding model and tokenizer (about 550 MB) into the Triton repository:

```bash
pip install httpx onnx
python scripts/download_model.py
```

Then launch. `--wait` returns once the containers are up and the API answers:

```bash
docker compose up -d --wait
```

This starts 4 containers:

| Container | Port | Purpose |
|:---|:---|:---|
| `neuralforge-api` | 8090 | NeuralForge REST API |
| `neuralforge-nim` | 8000 | NIM LLM (Llama 3.1 8B via TensorRT-LLM) |
| `neuralforge-triton` | 8001 | Triton Inference Server (embeddings) |
| `neuralforge-qdrant` | 6333 | Qdrant vector database |

All ports listen on `127.0.0.1` only. To open the API to your network, see [Network access](../README.md#network-access).

The NIM container will download the model on first start (~15GB). This takes a few minutes depending on your connection.

Monitor startup:

```bash
docker compose logs -f
```

---

## Step 4: Verify

```bash
# Check API health
curl http://localhost:8090/health

# Check NIM is ready
curl http://localhost:8000/v1/health/ready

# Check Triton has loaded the embedding model
curl -f http://localhost:8001/v2/health/ready

# Check Qdrant
curl http://localhost:6333/healthz

# Check the whole path at once: store, search, chat, guardrail and graph.
# It leaves two short test documents and three graph nodes behind.
docker compose exec neuralforge python scripts/smoke_test.py

# On a GPU host, compare the cuGraph answers with networkx
docker compose exec neuralforge python scripts/gpu_check.py
```

---

## Step 5: Ingest Your First Expert

```bash
# Option A: Blog
python examples/ingest_blog.py --url "https://timdettmers.com" --expert "Tim Dettmers"

# Option B: Local documents
python examples/ingest_documents.py --folder ./my-papers --expert "My Research"
```

---

## Step 6: Query

```bash
python examples/query_experts.py --query "What is LoRA and why does it work?"
```

Or with curl:

```bash
curl -X POST http://localhost:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Explain quantization trade-offs"}]}'
```

---

## Step 7: Explore the Graph

```bash
# Who disagrees?
python examples/find_contradictions.py --topic "quantization"

# Who clusters together?
python examples/expert_communities.py

# Who is the authority?
python examples/influence_ranking.py --topic "transformer architectures"
```

---

## Stopping and Restarting

```bash
# Stop (preserves data)
docker compose down

# Restart
docker compose up -d

# Full reset (deletes all data)
docker compose down -v
```

The compose project is named `neuralforge-platform`. An install made before this
name was set keeps its data in volumes starting `neuralforge_`; to go on using
them, add `-p neuralforge` to each command above. Use `-p neuralforge` only if
`docker compose ls` shows no other stack with that name, because `down -v` would
delete that stack's data.

---

## Troubleshooting

### NIM container won't start
- Check VRAM: `nvidia-smi` -- NIM needs ~15GB for Llama 3.1 8B
- Check NGC key: `echo $NGC_API_KEY`
- Check logs: `docker compose logs nim-llm`

### "Connection refused" on port 8090
- NeuralForge waits for NIM health check before starting
- NIM needs 2-3 minutes on first launch (model download)
- Check: `docker compose ps` for container status

### Triton exits or embeddings fail
- Run `python scripts/download_model.py`, then `docker compose restart triton-embed`
- Every directory in `triton/models/` must contain a model, or Triton exits
- Check logs: `docker compose logs triton-embed`
- The API logs "Run: python scripts/download_model.py" if the tokenizer is missing

### Every chat question returns 403
- The input rail reads an unclear verdict as "block". Check `NIM_MODEL` follows a one-word instruction, or set `GUARDRAILS_ENABLED=false` while testing
- If every question is blocked, the model may be thinking before it answers. Set `NIM_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'` (the name of the switch depends on the model)

### Low VRAM
- Reduce NIM shm_size in `docker-compose.yml`
- Use a smaller NIM model (set both `NIM_IMAGE` and `NIM_MODEL` in `.env`)

### A port is already in use
- Set `NEURALFORGE_PORT`, `NIM_PORT`, `TRITON_HTTP_PORT`, `QDRANT_HTTP_PORT` or their
  neighbours in `.env` (see `.env.example`), and use the new port in the commands above

### A GPU too new for the default images
- Set `RAPIDS_IMAGE` to a newer RAPIDS base image and run `docker compose build neuralforge`
- If the first embedding request is very slow (25 s on the DGX Spark), set
  `TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.10-py3` in `.env`, then
  `docker compose up -d triton-embed`
- If Triton cannot load the embedding model on the GPU, run it on the CPU:
  `python scripts/download_model.py --cpu --repo triton/.local-models`, set
  `TRITON_MODEL_REPO=./triton/.local-models`, then `docker compose up -d triton-embed`

---

## Next Steps

- [Architecture](ARCHITECTURE.md) -- understand the system design
- [Ingestion Guide](INGESTION_GUIDE.md) -- all supported data sources
- [Graph Algorithms](GRAPH_ALGORITHMS.md) -- cuGraph operations in detail
- [Guardrails Guide](GUARDRAILS_GUIDE.md) -- configure safety rails
