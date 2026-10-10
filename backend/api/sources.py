from fastapi import APIRouter, HTTPException
from backend.ingestion.index import load_index

router = APIRouter(prefix="/sources", tags=["sources"])

@router.get("/{chunk_id}")
def get_source(chunk_id: str):
    db = load_index()
    # on récupère le chunk via metadata chunk_id
    # (simple: on balaye les docs -> OK pour petit projet)
    data = db.get(include=["documents", "metadatas"])
    docs = data["documents"]
    metas = data["metadatas"]

    for text, meta in zip(docs, metas):
        if meta.get("chunk_id") == chunk_id:
            return {"metadata": meta, "text": text}

    raise HTTPException(status_code=404, detail="chunk_id not found")
