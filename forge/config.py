"""Central configuration for NeuralForge."""
import json
import os


def _json_object(name: str) -> dict:
    """An optional setting holding a JSON object."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        value = None
    if not isinstance(value, dict):
        raise RuntimeError(
            f'{name} must be a JSON object, for example {{"enable_thinking": false}}.')
    return value


def _names(name: str, default: str = "") -> set[str]:
    """A setting holding names with commas between them."""
    return {part.strip() for part in os.environ.get(name, default).split(",") if part.strip()}


def _whole_number(name: str, default: int, minimum: int) -> int:
    """An optional setting holding a whole number of at least *minimum*."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = None
    if value is None or value < minimum:
        raise RuntimeError(
            f"{name} must be a whole number of at least {minimum}, for example {default}.")
    return value


# NIM (LLM server)
NIM_URL = os.environ.get("NIM_URL", "http://nim-llm:8000")
NIM_MODEL = os.environ.get("NIM_MODEL", "meta/llama-3.1-8b-instruct")
# Seconds to wait for the model to answer (or, when streaming, between chunks).
NIM_TIMEOUT = float(os.environ.get("NIM_TIMEOUT", "120"))
# Passed to the model's chat template with every request. A model that thinks
# before answering needs {"enable_thinking": false}, or the guardrail blocks all.
NIM_CHAT_TEMPLATE_KWARGS = _json_object("NIM_CHAT_TEMPLATE_KWARGS")

# Triton (embedding)
TRITON_URL = os.environ.get("TRITON_URL", "http://triton-embed:8000")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "embedding")
EMBED_CACHE_TTL = int(os.environ.get("EMBED_CACHE_TTL", "300"))
EMBED_CACHE_MAX = int(os.environ.get("EMBED_CACHE_MAX", "500"))
EMBED_BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", "32"))
EMBED_MAX_TOKENS = int(os.environ.get("EMBED_MAX_TOKENS", "8192"))
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", "triton/models/embedding/tokenizer.json")

# Qdrant
QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "neuralforge")

# cuGraph
GRAPH_DATA_DIR = os.environ.get("GRAPH_DATA_DIR", "data/graph")

# NeMo Guardrails
GUARDRAILS_CONFIG_DIR = os.environ.get("GUARDRAILS_CONFIG_DIR", "forge/guardrails/config")
GUARDRAILS_ENABLED = os.environ.get("GUARDRAILS_ENABLED", "true").lower() == "true"

# Set to restrict questions to one subject, e.g. "cybersecurity compliance".
GUARDRAILS_TOPIC = os.environ.get("GUARDRAILS_TOPIC", "").strip()
# Passages scoring below this cosine similarity are not given to the model.
RETRIEVAL_MIN_SCORE = float(os.environ.get("RETRIEVAL_MIN_SCORE", "0.45"))

# Largest file the upload route accepts, and largest part a DOCX may unpack to.
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "100"))
# A PDF is read in its own process, which is stopped past these limits.
PDF_TIMEOUT_SECONDS = int(os.environ.get("PDF_TIMEOUT_SECONDS", "120"))
PDF_MAX_MEMORY_MB = int(os.environ.get("PDF_MAX_MEMORY_MB", "4096"))
# Largest web page, feed or sitemap the blog scraper reads, after unpacking.
MAX_FETCH_MB = int(os.environ.get("MAX_FETCH_MB", "20"))

# Data
DATA_DIR = os.environ.get("DATA_DIR", "data")
LOG_DIR = os.environ.get("LOG_DIR", "data/logs")

# Access control
API_KEY = os.environ.get("NEURALFORGE_API_KEY", "").strip()
# Where the API port is published; anything but loopback requires API_KEY.
BIND = os.environ.get("NEURALFORGE_BIND", "127.0.0.1")
# Set by a deployment that controls where the port is published, as compose does.
BIND_DECLARED = "NEURALFORGE_BIND" in os.environ
ALLOWED_HOSTS = _names("NEURALFORGE_ALLOWED_HOSTS", "localhost,127.0.0.1,::1")

# Search
SEARCH_DEFAULT_LIMIT = 10
LEVEL_2 = "CMMC Level 2"  # what still requires SP 800-171 Rev. 2, as stored with its passages
SEARCH_CANDIDATE_MULTIPLIER = 3
# Passages chat adds to a question, and the token budget they must fit in. The
# model's window must hold that budget, the conversation and the answer.
CHAT_PASSAGES = 20
CHAT_CONTEXT_TOKENS = _whole_number("CHAT_CONTEXT_TOKENS", 4000, minimum=200)
BM25_MAX_KEYWORDS = 256  # distinct words; a whole question, preamble and all
BM25_MIN_KEYWORD_LEN = 3  # keeps CUI, MFA, SSP

# Ingestion
SCRAPE_REQUEST_DELAY = float(os.environ.get("SCRAPE_REQUEST_DELAY", "1.5"))
SCRAPE_REQUEST_TIMEOUT = int(os.environ.get("SCRAPE_REQUEST_TIMEOUT", "15"))

# Discovery
DISCOVERY_INTERVAL_HOURS = int(os.environ.get("DISCOVERY_INTERVAL_HOURS", "6"))
DISCOVERY_PAIRS_PER_RUN = int(os.environ.get("DISCOVERY_PAIRS_PER_RUN", "20"))
DISCOVERY_CONFIDENCE_FLOOR = float(os.environ.get("DISCOVERY_CONFIDENCE_FLOOR", "0.6"))
# Two experts share a topic when two of their passages are at least this similar.
DISCOVERY_MIN_SIMILARITY = float(os.environ.get("DISCOVERY_MIN_SIMILARITY", "0.65"))

# Data clean-up
# The day of the weekly run, at 03:00.
CLEANUP_DAY = os.environ.get("CLEANUP_DAY", "sun").strip().lower() or "sun"
if CLEANUP_DAY not in ("mon", "tue", "wed", "thu", "fri", "sat", "sun", "off"):
    raise RuntimeError("CLEANUP_DAY must be mon, tue, wed, thu, fri, sat, sun or off.")
# Steps of a run that need no approval: none, "mark" or "mark,hide".
CLEANUP_AUTO = _names("CLEANUP_AUTO")
if "remove" in CLEANUP_AUTO:
    raise RuntimeError(
        "CLEANUP_AUTO cannot hold remove: a document is only removed after a person approves it. "
        "Use mark, or mark,hide.")
if CLEANUP_AUTO not in (set(), {"mark"}, {"mark", "hide"}):
    raise RuntimeError("CLEANUP_AUTO must be empty, mark, or mark,hide.")
# Days that a document stays hidden before a run offers to remove it.
CLEANUP_WAIT_DAYS = _whole_number("CLEANUP_WAIT_DAYS", 30, minimum=1)
# Question sets, see forge/eval/golden.py: a document is hidden only if no answer is lost.
CLEANUP_QUESTIONS = sorted(_names("CLEANUP_QUESTIONS"))
# Publishers whose own records count as certain evidence that a document was replaced.
CLEANUP_TRUSTED = _names("CLEANUP_TRUSTED")
# The most pairs of documents that one run gives to the model. 0 leaves the model out.
CLEANUP_MODEL_CHECKS = _whole_number("CLEANUP_MODEL_CHECKS", 200, minimum=0)
