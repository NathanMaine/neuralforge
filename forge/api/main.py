"""NeuralForge FastAPI application with lifespan management.

Initializes graph store, graph engine, bootstraps knowledge, and starts
the background scheduler on startup.  Cleans up on shutdown.
"""
import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from forge import __version__, config
from forge.api.middleware.access import AccessMiddleware
from forge.api.middleware.audit import AuditMiddleware, add_request_id
from forge.core.utils import redact_url_secrets
from forge.api.routes import cleanup, dashboard, events, graph, ingest, proxy, search
from forge.cleanup import run as cleanup_run
from forge.cleanup import trial
from forge.graph.store import GraphStore
from forge.graph.engine import GraphEngine
from forge.graph.bootstrap import bootstrap_graph
from forge.guardrails.rails import GuardrailsEngine
from forge.workers.scheduler import start_scheduler, stop_scheduler
from forge.mcp.transport import router as mcp_router

logger = logging.getLogger(__name__)

# Module-level singletons set during lifespan
graph_store: GraphStore | None = None
graph_engine: GraphEngine | None = None
guardrails_engine: GuardrailsEngine | None = None


def get_graph_engine() -> GraphEngine | None:
    """Return the global GraphEngine (set during lifespan)."""
    return graph_engine


def get_guardrails_engine() -> GuardrailsEngine | None:
    """Return the global GuardrailsEngine (set during lifespan)."""
    return guardrails_engine


_URL_START = re.compile(r"\s*https?://", re.IGNORECASE)
_QUERY_TO_END = re.compile(r"\?[^#]+")
# Everything that can end or erase a line, except the newline and the tab.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029]")


def _escape(match: re.Match) -> str:
    return match.group().encode("unicode_escape").decode()


def _without_query(value):
    """Redact a URL logged on its own, where spaces do not mark its end."""
    if isinstance(value, str) and _URL_START.match(value):
        return _QUERY_TO_END.sub("?<redacted>", value)
    return value


class _SafeFormatter(logging.Formatter):
    """Keeps secrets out of the log and stops outside text forging lines.

    Names, titles, URLs and error messages can all come from outside. A message
    stays on one line, and traceback lines are indented so none can pass for a
    log entry.
    """

    def formatMessage(self, record: logging.LogRecord) -> str:
        record.message = _CONTROL.sub(_escape, record.message.replace("\n", "\\n"))
        return super().formatMessage(record)

    def formatException(self, exc_info) -> str:
        text = _CONTROL.sub(_escape, super().formatException(exc_info))
        return "    " + text.replace("\n", "\n    ")

    def format(self, record: logging.LogRecord) -> str:
        args = record.args
        if isinstance(args, tuple):
            record = logging.makeLogRecord(record.__dict__)
            record.args = tuple(_without_query(value) for value in args)
        return redact_url_secrets(super().format(record))


def _show_own_log_messages() -> None:
    """Print this package's progress messages.

    uvicorn sets up only its own loggers, so without this every INFO line here
    is dropped. A host that set up logging itself is left alone.
    """
    package = logging.getLogger("forge")
    if package.handlers or logging.getLogger().handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(_SafeFormatter(
        "%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"))
    handler.addFilter(add_request_id)
    package.addHandler(handler)
    package.setLevel(logging.INFO)
    # A handler added to the root later would print every record uncleaned.
    package.propagate = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle for the NeuralForge application."""
    global graph_store, graph_engine, guardrails_engine

    # --- Startup ---
    _show_own_log_messages()
    if config.BIND not in ("127.0.0.1", "::1", "localhost") and not config.API_KEY:
        raise RuntimeError(
            f"NEURALFORGE_BIND={config.BIND} opens the API to the network. "
            "Set NEURALFORGE_API_KEY, or leave NEURALFORGE_BIND unset."
        )
    # "/nim/" also catches a copy of the image in a private registry.
    if config.NIM_MODEL.startswith("nvcr.io/") or "/nim/" in config.NIM_MODEL:
        raise RuntimeError(
            f"NIM_MODEL={config.NIM_MODEL} is a container image, not a model name. "
            "Move it to NIM_IMAGE and set NIM_MODEL to the model that image serves, "
            "for example meta/llama-3.1-8b-instruct."
        )
    if config.MAX_FETCH_MB < 1:
        raise RuntimeError("MAX_FETCH_MB must be at least 1.")
    if config.PDF_TIMEOUT_SECONDS < 1:
        raise RuntimeError("PDF_TIMEOUT_SECONDS must be at least 1.")
    if config.PDF_MAX_MEMORY_MB < 512:
        raise RuntimeError(
            "PDF_MAX_MEMORY_MB must be at least 512: below that no PDF can be read.")
    trial.load_questions()  # raises, naming the setting, the file and the line
    logger.info("NeuralForge starting up...")

    # 1. Init graph store + engine
    graph_store = GraphStore()
    graph_engine = GraphEngine(graph_store)
    graph_engine.load()
    logger.info("Graph engine loaded: %d nodes, %d edges",
                graph_engine.node_count(), graph_engine.edge_count())

    # 2. Bootstrap graph (only runs if empty)
    try:
        bootstrap_result = bootstrap_graph(graph_engine)
        if not bootstrap_result.get("skipped"):
            graph_store.save()
            logger.info("Graph bootstrapped: %s", bootstrap_result)
    except Exception as exc:
        logger.warning("Bootstrap failed (non-fatal): %s", exc)

    # 3. Init guardrails
    guardrails_engine = GuardrailsEngine()

    # 4. Start background scheduler
    try:
        start_scheduler()
    except Exception as exc:
        logger.warning("Scheduler start failed (non-fatal): %s", exc)

    logger.info("NeuralForge ready")
    yield

    # --- Shutdown ---
    logger.info("NeuralForge shutting down...")
    stop_scheduler()
    await cleanup_run.stop()  # the process ends right after this function
    if graph_store is not None:
        graph_store.save()
    logger.info("NeuralForge stopped")


app = FastAPI(
    title="NeuralForge",
    version=__version__,
    description="GPU-accelerated expert knowledge graph with layered RAG",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def _refuse(request: Request, exc: RequestValidationError) -> Response:
    """FastAPI's usual reply. It repeats the bad value, which JSON may not be able to carry."""
    detail = json.loads(json.dumps(jsonable_encoder(exc.errors())), parse_constant=str)
    return Response(json.dumps({"detail": detail}), status_code=422, media_type="application/json")


# --- Middleware ---
# The last one added runs first, so refused requests are still audited.
app.add_middleware(AccessMiddleware)
app.add_middleware(AuditMiddleware)

# --- Static files ---
_web_dir = os.path.join(os.path.dirname(__file__), "..", "..", "web")
if os.path.isdir(_web_dir):
    app.mount("/static", StaticFiles(directory=_web_dir), name="static")

# --- Routers ---
app.include_router(dashboard.router)
app.include_router(search.router)
app.include_router(events.router)
app.include_router(graph.router)
app.include_router(ingest.router)
app.include_router(cleanup.router)
app.include_router(proxy.router)
app.include_router(mcp_router)


# --- Root routes ---

@app.get("/", include_in_schema=False)
async def serve_index():
    """Serve the dashboard index.html."""
    index_path = os.path.join(_web_dir, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "NeuralForge API is running. No web UI found."})


async def _answers(url: str) -> bool:
    """True if *url* gives a success status within two seconds."""
    try:
        # The client's own timeout restarts with every piece that arrives.
        async with asyncio.timeout(2), httpx.AsyncClient(timeout=2.0) as client:
            return (await client.get(url)).is_success
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError):
        return False


@app.get("/health")
async def health_check():
    """Health endpoint with service status checks."""
    from forge.core import qdrant_client
    from forge.workers.scheduler import is_running as scheduler_running

    async def _qdrant() -> str:
        try:
            return await asyncio.to_thread(qdrant_client.get_status)
        except Exception:
            return "red"

    qdrant_status, embeddings_up, model_up = await asyncio.gather(
        _qdrant(),
        _answers(f"{config.TRITON_URL}/v2/health/ready"),
        _answers(f"{config.NIM_URL}/v1/models"),
    )
    working = qdrant_status != "red" and embeddings_up and model_up

    engine = get_graph_engine()
    graph_nodes = engine.node_count() if engine else 0
    graph_edges = engine.edge_count() if engine else 0

    return {
        "status": "healthy" if working else "degraded",
        "version": __version__,
        "services": {
            "qdrant": qdrant_status,
            "embeddings": "up" if embeddings_up else "down",
            "model": "up" if model_up else "down",
            "graph": {
                "nodes": graph_nodes,
                "edges": graph_edges,
            },
            "guardrails": {
                "enabled": guardrails_engine.enabled if guardrails_engine else False,
            },
            "scheduler": {
                "running": scheduler_running(),
            },
        },
    }
