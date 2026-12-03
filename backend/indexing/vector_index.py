"""Représentation vectorielle : embeddings des chunks dans ChromaDB."""
import os
from typing import Dict, List, Optional, Sequence

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from backend.config import settings
from backend.llm.client import get_embeddings

BATCH_SIZE = 64


# Aucune télémétrie : ChromaDB ne doit contacter aucun service externe (contrôle réseau, étape 7)
CHROMA_SETTINGS = ChromaSettings(anonymized_telemetry=False)


def _open() -> Chroma:
    return Chroma(
        persist_directory=settings.CHROMA_DIR,
        embedding_function=get_embeddings(),
        collection_name=settings.CHROMA_COLLECTION,
        client_settings=CHROMA_SETTINGS,
    )


def load_index() -> Chroma:
    if not os.path.exists(settings.CHROMA_DIR):
        raise FileNotFoundError(
            f"Index vectoriel introuvable: {settings.CHROMA_DIR}. "
            "Lance d'abord : python -m backend.ingestion.pipeline --reset"
        )
    return _open()


def build_index(chunks: List[Document], reset: bool = False) -> int:
    db = _open()
    if reset:
        db.reset_collection()
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        db.add_documents(batch, ids=[d.metadata["chunk_id"] for d in batch])
        print(f"🧮 Embeddings : {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")
    return len(chunks)


def similarity_search(query: str, k: int, doc_roles: Optional[Sequence[str]] = None) -> List[Document]:
    """doc_roles : rôles de documents autorisés. Le filtre est appliqué DANS la requête Chroma,
    donc un chunk interdit n'est jamais renvoyé. None = pas de filtre (usage interne, ex. évaluation)."""
    where = {"role": {"$in": list(doc_roles)}} if doc_roles is not None else None
    return load_index().similarity_search(query, k=k, filter=where)


def update_metadata(updates: Dict[str, dict]) -> int:
    """Fusionne des métadonnées dans les chunks déjà indexés, SANS recalculer les embeddings."""
    col = load_index()._collection
    ids = list(updates)
    current = col.get(ids=ids, include=["metadatas"])
    merged = [{**(meta or {}), **updates[cid]} for cid, meta in zip(current["ids"], current["metadatas"])]
    if current["ids"]:
        col.update(ids=current["ids"], metadatas=merged)
    return len(current["ids"])


def delete(chunk_ids: Sequence[str]) -> int:
    """Supprime des chunks de l'index (FR-02 : purge des documents périmés ou remplacés)."""
    ids = list(chunk_ids)
    if ids and os.path.exists(settings.CHROMA_DIR):
        load_index()._collection.delete(ids=ids)
    return len(ids)


def embeddings_for(chunk_ids: Sequence[str]) -> Dict[str, list]:
    """Vecteurs déjà stockés dans Chroma pour ces chunks (évite de les recalculer)."""
    if not chunk_ids or not os.path.exists(settings.CHROMA_DIR):
        return {}
    data = load_index()._collection.get(ids=list(chunk_ids), include=["embeddings"])
    return {cid: list(vec) for cid, vec in zip(data["ids"], data["embeddings"])}


def get_by_chunk_id(chunk_id: str) -> Document | None:
    data = load_index().get(where={"chunk_id": chunk_id}, include=["documents", "metadatas"])
    if not data["documents"]:
        return None
    return Document(page_content=data["documents"][0], metadata=data["metadatas"][0])


def stats() -> dict:
    if not os.path.exists(settings.CHROMA_DIR):
        return {"collection": settings.CHROMA_COLLECTION, "count": 0}
    return {"collection": settings.CHROMA_COLLECTION, "count": _open()._collection.count()}
