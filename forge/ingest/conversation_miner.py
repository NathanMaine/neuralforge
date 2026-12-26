"""Conversation miner -- extract knowledge from chat transcripts.

Supports Claude, ChatGPT and Slack, as text or as exported JSON, plus JSONL
and generic markdown.
Detects format automatically, normalizes to a common structure,
classifies chunks, extracts entities and graph edges, and ingests
via the batch upserter with PII scrubbing.
"""
import asyncio
import json
import logging
import re
from collections import Counter
from collections.abc import Iterator
from typing import Optional

from forge.core.utils import content_hash, now_iso
from forge.graph.models import EdgeSource, EdgeType
from forge.ingest.chunker import chunk_text
from forge.ingest.pii_scrubber import scrub_pii
from forge.ingest.upserter import ingest_chunks

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------

# Standard message structure after normalization
# {role: str, content: str, timestamp: Optional[str]}


# Indentation only: "^\\s*" also crosses newlines, which takes quadratic time
# on a run of blank lines and stalls the server.
_SPEAKER = re.compile(r"^[^\S\n]*(Human|User|Assistant|ChatGPT|GPT|System)[^\S\n]*:", re.MULTILINE)
_ROLES = {"human": "user", "user": "user", "system": "system"}  # the rest: the assistant

# "<@U12345> text" or "Alice Smith [10:30 AM] text"
_SLACK_AUTHOR = re.compile(
    r"^(?:<@([A-Z0-9]+)>|([\w.'-]+(?: [\w.'-]+){0,3})[^\S\n]*"
    r"\[(\d{1,2}:\d{2}(?:[^\S\n]*[AaPp][Mm])?)\])",
    re.MULTILINE,
)


def detect_format(text: str) -> str:
    """Detect the conversation format from raw text.

    A format is only chosen when the text really has two sides, because
    ordinary notes can hold a line such as ``System: Debian``.

    Parameters
    ----------
    text:
        Raw conversation text.

    Returns
    -------
    str
        One of ``'claude'``, ``'chatgpt'``, ``'slack'``,
        ``'jsonl'``, ``'json'``, ``'markdown'``.
    """
    if not text or not text.strip():
        return "markdown"

    # JSONL: lines of JSON objects
    first_line = text.lstrip().split("\n", 1)[0].strip()
    if first_line.startswith("{") and isinstance(_load_json(first_line), dict):
        return "jsonl"
    if _load_json(text) is not None:
        return "json"

    speakers = {label.lower() for label in _SPEAKER.findall(text)}
    if speakers & {"human", "user"} and speakers & {"assistant", "chatgpt", "gpt"}:
        return "claude" if speakers & {"human", "assistant"} else "chatgpt"

    first = _SLACK_AUTHOR.search(text)
    if first and (not text[:first.start()].strip() or _SLACK_AUTHOR.search(text, first.end())):
        return "slack"

    return "markdown"


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def _split_at(pattern: re.Pattern, text: str) -> Iterator[tuple[Optional[re.Match], str]]:
    """Cut *text* at each match: what comes before the first, then each with its text."""
    match, start = None, 0
    for following in pattern.finditer(text):
        yield match, text[start:following.start()].strip()
        match, start = following, following.end()
    yield match, text[start:].strip()


def _normalize_labelled(text: str) -> list[dict]:
    """Parse "Human:" / "Assistant:" or "User:" / "ChatGPT:" turns."""
    if not _SPEAKER.search(text):
        return []
    return [
        {
            "role": _ROLES.get(match.group(1).lower(), "assistant") if match else "user",
            "content": content,
            "timestamp": None,
        }
        for match, content in _split_at(_SPEAKER, text) if content
    ]


def _normalize_slack(text: str) -> list[dict]:
    """Parse Slack-style conversation with usernames and timestamps."""
    if not _SLACK_AUTHOR.search(text):
        return []
    return [
        {
            "role": "user",
            "content": content,
            "timestamp": match.group(3) if match else None,
            "username": (match.group(1) or match.group(2)) if match else "",
        }
        for match, content in _split_at(_SLACK_AUTHOR, text) if content
    ]


def _load_json(text: str):
    """The JSON value *text* holds, or None when it is not JSON."""
    if text.lstrip()[:1] not in ("{", "["):
        return None
    try:
        return json.loads(text)
    except RecursionError:
        return []  # JSON, but nested deeper than any conversation
    except ValueError:
        return None


_MAX_NESTING = 20  # exports use about five levels
_SPEAKER_KEYS = ("role", "sender", "author", "user", "username", "bot_id")


def _json_text(content, depth: int = 0) -> str:
    """The text of a message, which exports keep as a string, a list or an object."""
    if isinstance(content, str):
        return content.strip()
    if depth > _MAX_NESTING:
        return ""
    if isinstance(content, list):
        return "\n".join(filter(None, (_json_text(item, depth + 1) for item in content)))
    if isinstance(content, dict):
        for key in ("parts", "text", "content", "elements"):
            if content.get(key):
                return _json_text(content[key], depth + 1)
    return ""


def _message_text(value: dict) -> str:
    """Everything a message says: its text, or Slack's blocks, and what is attached."""
    said = next(filter(None, (
        _json_text(value.get(key)) for key in ("content", "text", "message", "blocks"))), "")
    attached = value.get("attachments")
    texts = [said]
    for item in attached if isinstance(attached, list) else []:
        if isinstance(item, dict):
            texts += [_json_text(item.get("title")),
                      _json_text(item.get("extracted_content") or item.get("text") or item.get("fallback"))]
    return "\n".join(filter(None, texts))


def _messages_in(value, depth: int = 0) -> Iterator[Optional[dict]]:
    """Every message in a decoded export: ChatGPT's, Claude's, Slack's or a plain list.

    None stands for an entry that could not be read as a message.
    """
    if isinstance(value, list) and depth <= _MAX_NESTING:
        for item in value:
            yield from _messages_in(item, depth + 1)
        return
    if not isinstance(value, dict) or depth > _MAX_NESTING:
        yield None
        return
    if isinstance(value.get("mapping"), dict):  # ChatGPT: a tree whose root holds no message
        nodes = [n.get("message") if isinstance(n, dict) else n for n in value["mapping"].values()]
        yield from _messages_in([message for message in nodes if message is not None], depth + 1)
        return
    for wrapper in ("chat_messages", "messages", "message"):
        if isinstance(value.get(wrapper), (list, dict)):
            if isinstance(value.get("system"), str):
                yield from _messages_in({"role": "system", "content": value["system"]}, depth + 1)
            yield from _messages_in(value[wrapper], depth + 1)
            return
    content = _message_text(value)
    if not content:
        yield None
        return
    author = value.get("author")
    role = value.get("role") or value.get("sender") or (
        author.get("role") if isinstance(author, dict) else None) or "user"
    yield {
        "role": "user" if role == "human" else str(role),
        "content": content,
        "timestamp": value.get("timestamp") or value.get("created_at") or value.get("create_time"),
        "speaker": any(value.get(key) for key in _SPEAKER_KEYS),
    }


def _read_json(text: str) -> tuple[list[dict], int]:
    """Parse one JSON value, and count the entries that are not messages.

    Nothing is a message unless someone says something in the file: a record
    that happens to have a ``text`` field would lose its other fields.
    """
    found = list(_messages_in(_load_json(text)))
    messages = [message for message in found if message]
    if not any([message.pop("speaker") for message in messages]):
        return [], len(found)
    return messages, len(found) - len(messages)


def _read_jsonl(text: str) -> tuple[list[dict], int]:
    """Parse JSONL, one JSON value per line, and count the entries that are not messages."""
    messages: list[dict] = []
    unread = 0
    # Not splitlines(): it also cuts at characters that JSON allows inside a string.
    for line in filter(str.strip, text.split("\n")):
        found = list(_messages_in(_load_json(line)))
        for message in filter(None, found):
            message.pop("speaker")
            messages.append(message)
        unread += found.count(None)
    return messages, unread


def _normalize_markdown(text: str) -> list[dict]:
    """Parse generic markdown text as a single-message conversation."""
    if not text or not text.strip():
        return []
    return [{"role": "user", "content": text.strip(), "timestamp": None}]


def _read(text: str, fmt: str) -> tuple[list[dict], int]:
    """The messages in *text*, and how many entries of an export held none."""
    if fmt == "jsonl":
        return _read_jsonl(text)
    if fmt == "json":
        return _read_json(text)
    if fmt in ("claude", "chatgpt"):
        return _normalize_labelled(text), 0
    if fmt == "slack":
        return _normalize_slack(text), 0
    return _normalize_markdown(text), 0


def normalize_conversation(text: str, fmt: Optional[str] = None) -> list[dict]:
    """Normalize raw conversation text into a list of message dicts.

    Parameters
    ----------
    text:
        Raw conversation text.
    fmt:
        Format override. If None, auto-detected via :func:`detect_format`.

    Returns
    -------
    list[dict]
        Each dict has ``role``, ``content``, and optionally ``timestamp``
        keys.
    """
    if not text or not text.strip():
        return []

    return _read(text, fmt or detect_format(text))[0]


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

# Chunk type labels
CHUNK_TYPES = {
    "factual": "Factual information or data",
    "opinion": "Subjective opinion or recommendation",
    "instruction": "How-to, tutorial, or step-by-step guide",
    "question": "Question seeking information",
    "code": "Code snippet or technical implementation",
    "reference": "Citation or reference to external source",
    "meta": "Meta-conversation (greetings, acknowledgements)",
}

_CLASSIFICATION_PATTERNS = {
    "code": re.compile(r"```|def\s+\w+|class\s+\w+|import\s+\w+|function\s+\w+"),
    "question": re.compile(r"\?\s*$", re.MULTILINE),
    "instruction": re.compile(
        r"^\s*\d+[\.\)]\s|^step\s+\d+|^first,?\s|^then,?\s|you\s+should\s+|"
        r"make\s+sure\s+to|here'?s?\s+how",
        re.IGNORECASE | re.MULTILINE,
    ),
    "reference": re.compile(
        r"https?://|according\s+to|per\s+the|as\s+(stated|described)\s+in|"
        r"see\s+(also|the)|cited\s+in|source:",
        re.IGNORECASE,
    ),
    "meta": re.compile(
        r"^(hi|hello|hey|thanks|thank\s+you|bye|goodbye|sure|ok|okay|"
        r"you're\s+welcome|no\s+problem)\s*[.!]?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
}


def classify_chunk(text: str) -> str:
    """Classify a text chunk into one of the known types.

    Parameters
    ----------
    text:
        The text chunk to classify.

    Returns
    -------
    str
        One of the keys from :data:`CHUNK_TYPES`.
    """
    if not text or not text.strip():
        return "meta"

    # Check patterns in priority order
    if _CLASSIFICATION_PATTERNS["code"].search(text):
        return "code"
    if _CLASSIFICATION_PATTERNS["meta"].search(text) and len(text.strip()) < 50:
        return "meta"
    if _CLASSIFICATION_PATTERNS["reference"].search(text):
        return "reference"
    if _CLASSIFICATION_PATTERNS["instruction"].search(text):
        return "instruction"
    if _CLASSIFICATION_PATTERNS["question"].search(text):
        return "question"

    return "factual"


# ---------------------------------------------------------------------------
# Entity and edge extraction
# ---------------------------------------------------------------------------

# Common entity patterns
_ENTITY_PATTERNS = {
    "tool": re.compile(
        r"\b(?:Python|JavaScript|TypeScript|Rust|Go|Docker|Kubernetes|"
        r"PyTorch|TensorFlow|React|Vue|FastAPI|Django|Flask|Git|"
        r"PostgreSQL|Redis|MongoDB|Kafka|Spark|Airflow|MLflow|"
        r"CUDA|Triton|Qdrant|NVIDIA|LangChain|LlamaIndex|"
        r"GPT|Claude|Gemini|Llama|Mistral|Qwen)\b",
        re.IGNORECASE,
    ),
    "concept": re.compile(
        r"\b(?:machine learning|deep learning|neural network|"
        r"natural language processing|NLP|computer vision|"
        r"reinforcement learning|transformer|attention mechanism|"
        r"fine[- ]tuning|embedding|vector database|RAG|"
        r"retrieval[- ]augmented generation|knowledge graph|"
        r"large language model|LLM|prompt engineering|"
        r"transfer learning|few[- ]shot|zero[- ]shot|"
        r"supervised learning|unsupervised learning|"
        r"gradient descent|backpropagation|convolution|"
        r"recurrent neural network|RNN|LSTM|GAN|VAE|"
        r"diffusion model|RLHF|DPO|LoRA|QLoRA)\b",
        re.IGNORECASE,
    ),
    "person": re.compile(
        r"\b(?:(?:Dr\.|Prof\.)\s+)?(?:[A-Z][a-z]+\s+){1,2}[A-Z][a-z]+\b"
    ),
}


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract named entities from text.

    Parameters
    ----------
    text:
        Input text to scan.

    Returns
    -------
    dict[str, list[str]]
        Maps entity type to deduplicated list of entity names found.
    """
    entities: dict[str, list[str]] = {}

    for entity_type, pattern in _ENTITY_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            # Deduplicate, preserving case of first occurrence
            seen: dict[str, str] = {}
            for m in matches:
                key = m.lower()
                if key not in seen:
                    seen[key] = m
            entities[entity_type] = list(seen.values())

    return entities


def extract_edges(
    messages: list[dict],
    creator: str = "conversation",
) -> list[dict]:
    """Extract potential graph edges from conversation messages.

    Looks for relationships between entities mentioned across messages,
    such as tools used with concepts, expert opinions, etc.

    Parameters
    ----------
    messages:
        Normalized conversation messages.
    creator:
        Creator/source label for edge attribution.

    Returns
    -------
    list[dict]
        Each dict has ``source``, ``target``, ``edge_type``,
        ``confidence``, ``evidence``, and ``source_label`` keys.
    """
    edges: list[dict] = []
    all_entities: dict[str, set[str]] = {}

    for msg in messages:
        msg_entities = extract_entities(msg.get("content", ""))
        for etype, names in msg_entities.items():
            if etype not in all_entities:
                all_entities[etype] = set()
            all_entities[etype].update(n.lower() for n in names)

    # Create edges between tools and concepts co-occurring
    tools = list(all_entities.get("tool", set()))
    concepts = list(all_entities.get("concept", set()))

    for tool in tools:
        for concept in concepts:
            edges.append({
                "source": tool,
                "target": concept,
                "edge_type": EdgeType.related_to.value,
                "confidence": 0.6,
                "evidence": f"Co-occurrence in conversation by {creator}",
                "source_label": EdgeSource.mined.value,
            })

    # Create edges between co-occurring tools
    for i, tool_a in enumerate(tools):
        for tool_b in tools[i + 1:]:
            edges.append({
                "source": tool_a,
                "target": tool_b,
                "edge_type": EdgeType.related_to.value,
                "confidence": 0.5,
                "evidence": f"Co-mentioned in conversation by {creator}",
                "source_label": EdgeSource.mined.value,
            })

    return edges


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


async def mine_conversation(
    text: str,
    creator: str = "conversation",
    title: str = "",
    source: str = "",
    fmt: Optional[str] = None,
) -> dict:
    """Full mining pipeline: normalize, classify, extract, scrub, ingest.

    Parameters
    ----------
    text:
        Raw conversation text.
    creator:
        Expert/creator name for the ingested chunks.
    title:
        Conversation title.
    source:
        Source file path or URL.
    fmt:
        Format override (auto-detected if None).

    Returns
    -------
    dict
        Summary with ``format``, ``messages``, ``unread`` (entries of an
        export that held no message), ``chunks``, ``ingested``, ``entities``, ``edges``,
        and ``classifications`` keys.
    """
    if not text or not text.strip():
        return {
            "format": "unknown",
            "messages": 0,
            "unread": 0,
            "chunks": 0,
            "ingested": 0,
            "entities": {},
            "edges": 0,
            "classifications": {},
        }

    # Reading a large export takes seconds, so not on the event loop.
    mined, chunks = await asyncio.to_thread(_mine, text, creator, fmt)

    # Ingest
    ingested = 0
    if chunks:
        ingested = await ingest_chunks(
            chunks=chunks,
            creator=creator,
            title=title or f"Conversation ({mined['format']})",
            source=source,
            source_type="conversation",
        )

    return {**mined, "ingested": ingested}


def _mine(text: str, creator: str, fmt: Optional[str]) -> tuple[dict, list[str]]:
    """Read, mask and analyse a conversation; return the summary and the chunks to store."""
    detected_format = fmt or detect_format(text)
    messages, unread = _read(text, detected_format)

    scrubbed_text, pii_counts = scrub_pii("\n\n".join(msg["content"] for msg in messages))
    if pii_counts:
        logger.info("Scrubbed PII from conversation: %s", pii_counts)

    chunks = chunk_text(scrubbed_text) if messages else []
    return {
        "format": detected_format,
        "messages": len(messages),
        "unread": unread,
        "chunks": len(chunks),
        "entities": extract_entities(scrubbed_text),
        "edges": len(extract_edges(messages, creator=creator)),
        "classifications": dict(Counter(map(classify_chunk, chunks))),
    }, chunks
