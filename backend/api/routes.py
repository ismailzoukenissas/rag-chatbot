import json
import time
import uuid
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.access import allowed_doc_roles
from backend.api.auth import get_role, require_staff
from backend.config import settings
from backend.indexing import graph_index, vector_index
from backend.ingestion.pipeline import run_ingestion
from backend.rag.citations import label
from backend.rag.pipeline import answer_question, prepare, select, stream_answer
from backend.rag.retrieval import retrieve
from backend.storage import document_store

router = APIRouter()

Mode = Literal["vector", "graph", "hybrid", "auto"]


# ----------------------------------------------------------------- schémas --
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: Optional[str] = None
    mode: Optional[Mode] = None  # défaut : settings.RETRIEVAL_MODE ; auto = routeur (étape 6)


class SourceItem(BaseModel):
    source: str
    page: Optional[int] = None  # à partir de 1, comme dans un lecteur PDF
    chunk_id: str
    citation: str = ""          # [fichier p.X]
    snippet: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    mode: str
    sources: List[SourceItem]
    entities: List[str] = []
    facts: List[str] = []
    best_score: float = 0.0     # meilleure similarité cosinus question/chunk
    floor: float = 0.0          # seuil d'abstention (FR-04)
    abstained: bool = False
    llm_called: bool = True     # False quand l'abstention a été décidée par FLOOR, sans LLM
    route: dict = {}            # décision du routeur en mode auto
    latency_ms: int
    role: str = "guest"  # rôle déduit de la clé (jamais d'un champ de la requête)


class IngestRequest(BaseModel):
    reset: bool = True
    vectors: bool = True
    graph: bool = False
    data_dir: Optional[str] = None


def _memory_key(session_id: str, role: str) -> str:
    """Mémoire séparée par rôle : un guest qui réutilise le session_id d'un staff (ex. déconnexion
    dans Streamlit) ne récupère jamais un historique contenant des réponses issues de documents staff."""
    return f"{session_id}:{role}"


# ------------------------------------------------------------------ routes --
@router.get("/health", tags=["system"])
def health():
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse, tags=["rag"])
def chat(req: ChatRequest, role: str = Depends(get_role)):
    session_id = req.session_id or str(uuid.uuid4())
    t0 = time.time()

    try:
        result = answer_question(req.message, session_id=_memory_key(session_id, role), mode=req.mode, role=role)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = int((time.time() - t0) * 1000)
    print(f"[CHAT] session={session_id} role={role} mode={result['mode']} latency_ms={latency_ms} q={req.message[:60]}")

    return {"session_id": session_id, "latency_ms": latency_ms, "role": role, **result}


@router.post("/chat/stream", tags=["rag"])
def chat_stream(req: ChatRequest, role: str = Depends(get_role)):
    """Comme /chat, mais la réponse arrive au fur et à mesure (NDJSON, une ligne JSON par événement) :
    {"type": "meta", ...sources}  puis  {"type": "token", "text": "..."}*  puis  {"type": "done", "latency_ms": ...}
    """
    session_id = req.session_id or str(uuid.uuid4())
    t0 = time.time()

    try:
        prepared = prepare(req.message, session_id=_memory_key(session_id, role), mode=req.mode, role=role)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    def events():
        yield json.dumps({"type": "meta", "session_id": session_id, "role": role, **prepared.metadata()}, ensure_ascii=False) + "\n"
        try:
            for token in stream_answer(prepared):
                yield json.dumps({"type": "token", "text": token}, ensure_ascii=False) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "detail": str(e)}, ensure_ascii=False) + "\n"
            return
        latency_ms = int((time.time() - t0) * 1000)
        print(f"[CHAT/STREAM] session={session_id} mode={prepared.found.mode} latency_ms={latency_ms}")
        yield json.dumps({"type": "done", "latency_ms": latency_ms, "abstained": prepared.abstain}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@router.post("/ingest", tags=["ingestion"])
def ingest(req: IngestRequest, role: str = Depends(require_staff)):
    """Réservé au staff : un guest ne doit ni réindexer ni ajouter de documents."""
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
def graph_query(q: str, role: str = Depends(get_role)):
    """Entités reconnues dans la question, relations autour d'elles et chunks liés (filtrés par rôle)."""
    try:
        allowed = document_store.chunk_ids_for_roles(allowed_doc_roles(role))
        return graph_index.query_graph(q, allowed_chunk_ids=allowed)
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.get("/debug/retrieve", tags=["debug"])
def debug_retrieve(q: str, mode: Optional[Mode] = None, k: int = 12, role: str = Depends(get_role)):
    """Montre la recherche (scores vecteur, BM25, graphe, RRF, cosinus) et la décision FLOOR,
    sans appeler le LLM final."""
    route = {}
    try:
        if (mode or settings.RETRIEVAL_MODE) == "auto":
            from backend.rag.router import answer_route
            found, top, best, route = answer_route(q, role)
        else:
            found = retrieve(q, mode, k, role=role)
            top, best = select(q, found)
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))

    def show(docs):
        return [{"citation": label(d), "chunk_id": d.metadata.get("chunk_id"),
                 "scores": found.scores.get(d.metadata.get("chunk_id"), {}),
                 "text": d.page_content[:600]} for d in docs]

    return {
        "query": q,
        "role": role,
        "mode": found.mode,
        "route": route,
        "decision": {"best_score": round(best, 3), "floor": settings.FLOOR, "abstain": best < settings.FLOOR},
        "entities": found.entities,
        "facts": found.facts,
        "candidates": show(found.docs),
        "top": show(top),
    }
