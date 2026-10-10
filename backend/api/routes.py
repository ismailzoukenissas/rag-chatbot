from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
import time
import uuid
from backend.ingestion.index import load_index
from backend.rag.generate import answer_question
from backend.rag.retriever import retrieve
from backend.rag.reranker import rerank
from backend.app.config import settings
router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: Optional[str] = None


class SourceItem(BaseModel):
    source: str
    page: int
    chunk_id: str
    snippet: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: List[SourceItem]
    latency_ms: int


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    t0 = time.time()

    try:
        result = answer_question(req.message, session_id=session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = int((time.time() - t0) * 1000)
    print(f"[CHAT] session={session_id} latency_ms={latency_ms} q={req.message[:60]}")

    return {
        "session_id": session_id,
        "answer": result["answer"],
        "sources": result["sources"],
        "latency_ms": latency_ms,
    }

@router.get("/index/status")
def index_status():
    db = load_index()
    col = db._collection
    return {"collection": col.name, "count": col.count()}

@router.get("/debug/retrieve")
def debug_retrieve(q: str, k: int = 5):
    from backend.rag.retriever import retrieve
    docs = retrieve(q, k)
    return [
        {"metadata": d.metadata, "text": d.page_content[:400]}
        for d in docs
    ]

class DebugRetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = 12
    final_k: int = 4

@router.post("/debug/retrieve")
def debug_retrieve(req: DebugRetrieveRequest):
    cand = retrieve(req.query, req.k)
    top = rerank(req.query, cand, req.final_k) if settings.RERANK_ENABLED else cand[:req.final_k]

    return {
        "query": req.query,
        "candidates": [
            {"metadata": d.metadata, "text": d.page_content[:600]} for d in cand
        ],
        "top": [
            {"metadata": d.metadata, "text": d.page_content[:600]} for d in top
        ],
    }
