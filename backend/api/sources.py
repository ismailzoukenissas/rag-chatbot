from fastapi import APIRouter, Depends, HTTPException

from backend.access import can_read
from backend.api.auth import get_role
from backend.indexing import vector_index
from backend.storage import document_store

router = APIRouter(prefix="/sources", tags=["sources"])


@router.get("/{chunk_id}")
def get_source(chunk_id: str, role: str = Depends(get_role)):
    """Texte complet d'un chunk cité dans une réponse.
    Un chunk interdit au rôle renvoie 404, comme un chunk inexistant : on ne révèle pas qu'il existe."""
    doc = document_store.get_chunk(chunk_id)
    if doc is None:  # index créé avant l'ajout du stockage : on cherche dans Chroma
        try:
            doc = vector_index.get_by_chunk_id(chunk_id)
        except FileNotFoundError:
            doc = None
    if doc is None or not can_read(role, doc.metadata.get("role")):
        raise HTTPException(status_code=404, detail="chunk_id not found")
    return {"metadata": doc.metadata, "text": doc.page_content}
