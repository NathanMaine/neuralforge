# Setup Without an NVIDIA GPU

Runs NeuralForge on a laptop or workstation for development and testing. Embeddings use the same model on a CPU-only Triton, and any OpenAI-compatible server (Ollama here) stands in for NIM.

This does not exercise NIM, Triton on a GPU, or cuGraph (graph algorithms fall back to networkx). Use the [Quickstart](QUICKSTART.md) on GPU hardware for those.

## What you need

- Python 3.12
- Docker, with about 20 GB free for the Triton and Qdrant images
- [Ollama](https://ollama.com), or another server with an OpenAI-compatible `/v1/chat/completions`
- About 6 GB free for the two models (embedding 550 MB, LLM 4.9 GB)

## 1. Install

```bash
git clone https://github.com/NathanMaine/neuralforge.git
cd neuralforge
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt onnx
```

## 2. Prepare the embedding model

```bash
python scripts/download_model.py --cpu --repo triton/.local-models
```

This downloads a pinned revision of `nomic-embed-text-v1.5`, checks its SHA-256, adds pooling and normalization to the graph, and writes a CPU-only Triton config.

## 3. Start Qdrant and Triton

```bash
docker compose -f docker-compose.local.yml up -d
```

Triton listens on `127.0.0.1:18001` and Qdrant on `127.0.0.1:16333`. Set `LOCAL_TRITON_PORT` or `LOCAL_QDRANT_PORT` if those are taken. Triton takes about half a minute to load the model:

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:18001/v2/health/ready   # 200 when ready
```

## 4. Start the API

```bash
ollama pull llama3.1:8b-instruct-q4_K_M

export NIM_URL=http://localhost:11434
export NIM_MODEL=llama3.1:8b-instruct-q4_K_M
export TRITON_URL=http://localhost:18001
export QDRANT_URL=http://localhost:16333
export TOKENIZER_PATH=triton/.local-models/embedding/tokenizer.json

uvicorn forge.api.main:app --host 127.0.0.1 --port 8090
```

The app reads these from the environment; it does not load `.env` by itself.

Chat sends the model up to 20 passages before its own answer: about 2,400 tokens of ordinary text, and over 4,000 where the passages are dense with tables and citations. On a small machine Ollama's context window is 4,096 tokens by default. That is too little, and Ollama cuts off the start of a prompt that is too long without returning an error. Start it with `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`, or set `CHAT_CONTEXT_TOKENS=1500` for the app.

## 5. Check it end to end

In a second terminal, from the repository root:

```bash
source .venv/bin/activate
mkdir -p /tmp/nf-docs
echo "Gradient checkpointing trades extra compute for lower memory use during training." > /tmp/nf-docs/notes.txt
python examples/ingest_documents.py --folder /tmp/nf-docs --expert "Ada Example"
python examples/query_experts.py --query "What does gradient checkpointing trade off?"
```

`curl http://localhost:8090/health` shows Qdrant as `yellow` until the first document creates the collection, then `green`.

## Choosing the LLM

Guardrails ask the model to answer the input check with one word. A model that replies in full sentences is read as "block", so every question gets a 403. A small domain fine-tune did exactly that in testing; `llama3.1:8b-instruct` answered correctly. To test without rails, set `GUARDRAILS_ENABLED=false`.

## Stop

```bash
docker compose -f docker-compose.local.yml down      # keeps stored vectors
docker compose -f docker-compose.local.yml down -v   # deletes them
```
