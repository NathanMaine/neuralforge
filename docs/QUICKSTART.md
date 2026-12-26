# NeuralForge Quickstart

From zero to a running knowledge platform.

> **Note:** this GPU path has been run on an NVIDIA DGX Spark only. x86 hosts and discrete GPUs have not been tried. To run without a GPU, see [Setup Without a GPU](SETUP_WITHOUT_GPU.md).

---

## Prerequisites

- NVIDIA GPU with 24 GB or more of memory for the default NIM, and driver 580 or later (NVIDIA's [catalog page](https://catalog.ngc.nvidia.com/orgs/nim/teams/meta/containers/llama-3.1-8b-instruct))
- Docker with Compose and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- About 60 GB of disk for images and models (70 GB free recommended)
- Python 3 with `venv` on the host, for the one-time model download

No NVIDIA account or API key is needed for the default model.

---

## What is NIM here?

NIM is NVIDIA's packaged model server: a container that downloads a model, serves it, and answers an OpenAI-style API. NeuralForge uses it for chat answers, for the guardrail's judgement and for labelling expert relationships.

| Item | Default |
|:---|:---|
| Image | `nvcr.io/nim/meta/llama-3.1-8b-instruct:2.2.0`, built for x86 and ARM (DGX Spark) |
| Model name the app asks for | `meta/llama-3.1-8b-instruct` |
| Address | `http://localhost:8000`, reachable from this machine only |
| Model files | Docker volume `nim-cache`, about 8.5 GB |
| Image size | 30.6 GB on disk on a DGX Spark |

Any other OpenAI-compatible server can stand in for it: set `NIM_URL` (an address the API container can reach) and `NIM_MODEL` in `.env`, and start the other services without it (`docker compose up -d --no-deps qdrant triton-embed neuralforge`).

---

## Step 1: Clone and Configure

```bash
git clone https://github.com/NathanMaine/neuralforge.git
cd neuralforge

cp .env.example .env
```

The default model needs no edits to `.env`. A DGX Spark needs the settings below.

### DGX Spark

The Spark has an ARM CPU, a GPU newer than some of the default images, and memory that the CPU and GPU share. Add these to `.env`:

```
RAPIDS_IMAGE=nvcr.io/nvidia/rapidsai/base:25.10-cuda13-py3.12
TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.10-py3
NIM_KVCACHE_PERCENT=0.30
```

- With the default Triton image the first embedding request took 25 s there; with 25.10 it took 1 s. The default RAPIDS image has not been tried on a Spark.
- `NIM_KVCACHE_PERCENT` is the share of memory the NIM may take, from 0 to 1. At 0.30 the default NIM used about 34 GB of the Spark's 121 GB. The default setting was not tried. NVIDIA's [memory troubleshooting](https://docs.nvidia.com/nim/large-language-models/2.1.6/troubleshooting/memory.html) warns that lowering it can make a KV-cache capacity failure worse.
- Check free memory with `free -g` before starting. If another model is loaded, the two may not both fit.

---

## Step 2: Run Preflight Check

```bash
bash check_env.sh
```

This checks:
- NVIDIA GPU and memory: warns below a 24 GB card (some of which report as little as 22 GB) and fails under 8 GB. A DGX Spark reports no figure, which shows as a warning
- Driver version (warns under 580)
- Docker, Docker Compose and the NVIDIA Container Toolkit
- NGC API key (optional, so a missing key passes)
- Free disk space (warns under 70 GB, fails under 20 GB)
- Port availability (8090, 8000, 8001, 6333, or the ports set in `.env`)

Fix any failures before proceeding.

---

## Step 3: Get the Models and Launch

Download the embedding model and tokenizer (about 550 MB) into the Triton repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install httpx onnx
python scripts/download_model.py
```

Keep that shell for the `python` commands below.

Download the language model into the NIM's cache (about 8.5 GB). This also pulls the NIM image:

```bash
docker compose run --rm --no-deps nim-llm download-to-cache --profiles
```

Then launch. The first run pulls the other images and builds the app image. `--wait` returns once the containers are up and the API answers:

```bash
docker compose up -d --wait
```

This starts 4 containers:

| Container | Port | Purpose |
|:---|:---|:---|
| `neuralforge-api` | 8090 | NeuralForge REST API |
| `neuralforge-nim` | 8000 | NIM serving Llama 3.1 8B (with vLLM) |
| `neuralforge-triton` | 8001 | Triton Inference Server (embeddings) |
| `neuralforge-qdrant` | 6333 | Qdrant vector database |

All ports listen on `127.0.0.1` only. To open the API to your network, see [Network access](../README.md#network-access).

Watch the NIM start:

```bash
docker compose logs -f nim-llm
```

On a DGX Spark it was ready 116 s after starting, with the model already downloaded. Its startup log shows tracebacks saying `Mooncake EP was not built`; the NIM became ready all the same.

---

## Step 4: Verify

```bash
# Check API health
curl http://localhost:8090/health

# Check NIM is ready, and which model name it serves
curl http://localhost:8000/v1/health/ready
curl http://localhost:8000/v1/models

# Check Triton has loaded the embedding model
curl -f http://localhost:8001/v2/health/ready

# Check Qdrant
curl http://localhost:6333/healthz

# Check the whole path at once: store, search, chat, guardrail and graph.
# It leaves two short test documents and three graph nodes behind.
# On a DGX Spark with the default NIM it reported 12 passed, 0 failed.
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
- Read its log: `docker compose logs nim-llm`
- Check memory: `nvidia-smi`, or `free -g` on a DGX Spark. The default NIM asks for 24 GB of GPU memory
- On a DGX Spark or a shared GPU, set `NIM_KVCACHE_PERCENT` (see [DGX Spark](#dgx-spark))
- If `docker compose up` says `nim-llm` is unhealthy while the model is still downloading, run `docker compose stop nim-llm`, then the `download-to-cache` command in Step 3, then `up` again
- For a Production Branch model or a NIM released before version 2.0.10, set `NGC_API_KEY` in `.env` and log in with `docker login nvcr.io -u '$oauthtoken'`, using the key as the password

### "Connection refused" on port 8090
- NeuralForge starts only after the NIM health check passes
- On a DGX Spark that took about two minutes with the model already downloaded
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
- Set `NIM_KVCACHE_PERCENT` in `.env`
- Use a smaller NIM model (set both `NIM_IMAGE` and `NIM_MODEL` in `.env`), and check its catalog page for what it needs. Only the default has been run with NeuralForge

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
