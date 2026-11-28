"""Représentation vectorielle : embeddings des chunks dans ChromaDB."""
import os
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document

from backend.config import settings
from backend.llm.client import get_embeddings

BATCH_SIZE = 64


def _open() -> Chroma:
    return Chroma(
        persist_directory=settings.CHROMA_DIR,
        embedding_function=get_embeddings(),
        collection_name=settings.CHROMA_COLLECTION,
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


def similarity_search(query: str, k: int) -> List[Document]:
    return load_index().similarity_search(query, k=k)


def get_by_chunk_id(chunk_id: str) -> Document | None:
    data = load_index().get(where={"chunk_id": chunk_id}, include=["documents", "metadatas"])
    if not data["documents"]:
        return None
    return Document(page_content=data["documents"][0], metadata=data["metadatas"][0])


def stats() -> dict:
    if not os.path.exists(settings.CHROMA_DIR):
        return {"collection": settings.CHROMA_COLLECTION, "count": 0}
    return {"collection": settings.CHROMA_COLLECTION, "count": _open()._collection.count()}
