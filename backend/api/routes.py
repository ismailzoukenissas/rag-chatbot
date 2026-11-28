import json
import time
import uuid
from typing import List, Literal, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.config import settings
from backend.indexing import graph_index, vector_index
from backend.ingestion.pipeline import run_ingestion
from backend.rag.pipeline import answer_question, prepare, stream_answer
from backend.rag.reranker import rerank
from backend.rag.retrieval import retrieve
from backend.storage import document_store

router = APIRouter()

Mode = Literal["vector", "graph", "hybrid"]


# ----------------------------------------------------------------- schémas --
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: Optional[str] = None
    mode: Optional[Mode] = None  # défaut : settings.RETRIEVAL_MODE


class SourceItem(BaseModel):
    source: str
    page: Optional[int] = None
    chunk_id: str
    snippet: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    mode: str
    sources: List[SourceItem]
    entities: List[str] = []
    facts: List[str] = []
    latency_ms: int


class IngestRequest(BaseModel):
    reset: bool = True
    vectors: bool = True
    graph: bool = False
    data_dir: Optional[str] = None


# ------------------------------------------------------------------ routes --
@router.get("/health", tags=["system"])
def health():
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse, tags=["rag"])
def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    t0 = time.time()

    try:
        result = answer_question(req.message, session_id=session_id, mode=req.mode)
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = int((time.time() - t0) * 1000)
    print(f"[CHAT] session={session_id} mode={result['mode']} latency_ms={latency_ms} q={req.message[:60]}")

    return {"session_id": session_id, "latency_ms": latency_ms, **result}


@router.post("/chat/stream", tags=["rag"])
def chat_stream(req: ChatRequest):
    """Comme /chat, mais la réponse arrive au fur et à mesure (NDJSON, une ligne JSON par événement) :
    {"type": "meta", ...sources}  puis  {"type": "token", "text": "..."}*  puis  {"type": "done", "latency_ms": ...}
    """
    session_id = req.session_id or str(uuid.uuid4())
    t0 = time.time()

    try:
        prepared = prepare(req.message, session_id=session_id, mode=req.mode)
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    def events():
        yield json.dumps({"type": "meta", "session_id": session_id, **prepared.metadata()}, ensure_ascii=False) + "\n"
        try:
            for token in stream_answer(prepared):
                yield json.dumps({"type": "token", "text": token}, ensure_ascii=False) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "detail": str(e)}, ensure_ascii=False) + "\n"
            return
        latency_ms = int((time.time() - t0) * 1000)
        print(f"[CHAT/STREAM] session={session_id} mode={prepared.found.mode} latency_ms={latency_ms}")
        yield json.dumps({"type": "done", "latency_ms": latency_ms}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@router.post("/ingest", tags=["ingestion"])
def ingest(req: IngestRequest):
    try:
        return run_ingestion(req.data_dir, reset=req.reset, vectors=req.vectors, graph=req.graph)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/index/status", tags=["ingestion"])
def index_status():
    return {
        "storage": document_store.stats(),
        "vector": vector_index.stats(),
        "graph": graph_index.stats(),
        "default_mode": settings.RETRIEVAL_MODE,
    }


@router.get("/graph/query", tags=["graph"])
def graph_query(q: str):
    """Entités reconnues dans la question, relations autour d'elles et chunks liés."""
    try:
        return graph_index.query_graph(q)
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.get("/debug/retrieve", tags=["debug"])
def debug_retrieve(q: str, mode: Optional[Mode] = None, k: int = 12, final_k: int = 4):
    """Montre ce que la recherche renvoie, avant et après reranking, sans appeler le LLM final."""
    try:
        found = retrieve(q, mode, k)
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=str(e))
    top = rerank(q, found.docs, final_k) if settings.RERANK_ENABLED else found.docs[:final_k]

    def show(docs):
        return [{"metadata": d.metadata, "text": d.page_content[:600]} for d in docs]

    return {
        "query": q,
        "mode": found.mode,
        "entities": found.entities,
        "facts": found.facts,
        "candidates": show(found.docs),
        "top": show(top),
    }
